"""The checks of ``movie-maker selftest``: what must be true of the finished render of the generated project.

Each check reads artefacts the worker processes left in the scratch folder and returns a ``Check`` (name, ok, detail).
A check that crashes is a FAIL with the exception as its detail, never a skipped check. Every check names the past
bug or the property it guards in its docstring.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, List

from src.core.manifest import ProjectManifest
from src.core.selftest import (EXPECTED_QA_CHECKS, REUSABLE_STAGES, Check, _ffprobe, _frame, _read_json, _sha)
from src.core.selftest_project import PROJECT_ID, Project

# a rendered frame counts as upright when its sky-above-ground score is at least this and beats the frame turned a
# quarter either way by MARGIN (the generated scenes score 0.4 to 1.3 upright and about 0.1 turned, see render.orientation)
UPRIGHT_MIN = 0.25
UPRIGHT_MARGIN = 0.20

# every check, in report order; evaluate() returns exactly these (tests/test_e2e.py runs one test per name)
CHECK_NAMES = ["render command", "render.json", "curation keeps and analyses all ten, two chapters", "storyboard serialises without warnings", "film QA gate", "film QA: sideways frames", "film QA: every check ran",
               "portrait sources are in the film", "portrait video is upright", "portrait photo is upright",
               "narration: say fallback is recorded", "narration: no false stale warning",
               "narration: timed, mixed, no warnings in the render result", "chapters are embedded", "captions build",
               "master duration matches the layout", "ProRes join groups", "delivery stage with no presets",
               "resume reuses every stage", "no network, no ACE-Step", "nothing outside the scratch folder"]


def _tail(log: Path, n: int = 6) -> str:
    try:
        lines = [ln.strip() for ln in log.read_text(errors="replace").splitlines() if ln.strip()]
    except OSError:
        return "no log"
    bad = [ln for ln in lines if re.search(r"FAIL|Error|error|Traceback", ln)]
    return " | ".join((bad or lines)[-n:])[:600]


def evaluate(project: Project, root: Path, first, resume, post_proc, master_before: str) -> List[Check]:
    out: List[Check] = []

    def check(name: str, fn: Callable[[], tuple]) -> None:
        try:
            ok, detail = fn()
        except Exception as e:  # noqa: BLE001  a check that cannot run is a failure, not a pass
            ok, detail = False, f"the check itself failed: {type(e).__name__}: {e}"
        out.append(Check(name, bool(ok), detail))

    rj = _read_json(root / "render.first.json") or _read_json(project.out_dir / f"{PROJECT_ID}.render.json")
    qa = _read_json(project.out_dir / f"{PROJECT_ID}.qa.json")
    sb_raw = _read_json(project.out_dir / f"{PROJECT_ID}.storyboard.json")
    post = _read_json(root / "post.json")
    master = project.master

    from src.core.models import NarrativeStoryboard
    from src.director import layout as L
    from src.qa.timeline import build_timeline
    sb = timeline = None
    layout_total = 0.0
    sb_error = "no storyboard was written"
    if sb_raw:
        try:   # a storyboard this code cannot read fails the checks that need it, one by one, instead of ending the report
            sb = NarrativeStoryboard.model_validate(sb_raw)
            timeline = build_timeline(sb)
            layout_total = L.layout(sb)[3]
            sb_error = ""
        except Exception as e:  # noqa: BLE001
            sb = None
            sb_error = f"the storyboard does not load: {type(e).__name__}: {str(e)[:160]}"

    # ---------------------------------------------------------------- the render
    def c_render():
        ok = first.returncode == 0 and master.exists() and master.stat().st_size > 100_000
        return ok, (f"exit 0, {master.name} {master.stat().st_size / 1e6:.1f} MB" if ok else f"exit {first.returncode}: {_tail(root / 'render.log')}")
    check("render command", c_render)

    def c_json():
        need = ["output", "duration_sec", "shots", "master", "audio", "qa", "run_id", "chapters", "fallbacks", "provenance", "resumed_stages"]
        missing = [k for k in need if k not in rj]
        if missing or sb is None:
            return False, (f"render.json lacks {missing}" if missing else sb_error)
        ok = rj["master"].get("meets_target") is True and rj["shots"] >= 6 and rj.get("resumed_stages") == []
        return ok, f"{rj.get('shots')} shots, {rj.get('duration_sec')} s, master {rj['master'].get('output_I')} LUFS, run {rj.get('run_id')}"
    check("render.json", c_json)

    def c_curation():
        """Past bug: the first Vision calls of a cold start ran in parallel threads and failed on pyobjc's lazy binding,
        so assets were left 'unanalyzable' (no junk or duplicate check) without the render noticing."""
        log = re.sub(r"\s+", " ", (root / "render.log").read_text(errors="replace"))
        m = re.search(r"curation: (\d+) assets -> (\d+) kept: .*?(\d+) unanalyzable", log)
        c = re.search(r"chapters: ((?:cluster_\d+=\d+(?:, )?)+)", log)
        counts = dict(kv.split("=") for kv in c.group(1).split(", ")) if c else {}
        ok = bool(m) and m.group(1) == m.group(2) == str(len(project.assets)) and m.group(3) == "0" and counts == {"cluster_1": "4", "cluster_2": "6"}
        return ok, (f"{m.group(1)} assets, {m.group(2)} kept, {m.group(3)} unanalyzable; chapters {counts}" if m else "no curation line in the render log")
    check("curation keeps and analyses all ten, two chapters", c_curation)

    def c_serialise():
        """Past bug: a manifest card with a duration made the storyboard model warn on every save (Dict[str, str])."""
        bad = [ln.strip() for ln in (root / "render.log").read_text(errors="replace").splitlines() if "Pydantic" in ln or "UserWarning" in ln]
        return not bad, ("the storyboard serialises without warnings" if not bad else f"{len(bad)} warning lines: {bad[0][:120]}")
    check("storyboard serialises without warnings", c_serialise)

    # ---------------------------------------------------------------- film QA
    def c_gate():
        q = rj.get("qa") or {}
        counts = qa.get("counts") or {}
        ok = q.get("status") in ("PASS", "WARN") and not q.get("blocked") and not counts.get("FAIL") and not q.get("failed")
        return ok, f"QA {q.get('status')}, {counts.get('PASS', 0)} pass, {counts.get('WARN', 0)} warn, {counts.get('FAIL', 0)} fail in {qa.get('seconds')} s"
    check("film QA gate", c_gate)

    def c_sideways():
        """Past bug: a portrait iPhone clip came out sideways (the display matrix was not applied)."""
        row = next((c for c in qa.get("checks", []) if c["name"] == "sideways frames"), None)
        return bool(row) and row["status"] == "PASS", (row["detail"] if row else "no 'sideways frames' row in the QA report")
    check("film QA: sideways frames", c_sideways)

    def c_all_ran():
        names = [c["name"] for c in qa.get("checks", [])]
        missing = [n for n in EXPECTED_QA_CHECKS if n not in names]
        validator = [n for n in names if n.startswith("validator")]
        ok = not missing and len(validator) >= 12
        return ok, (f"{len(names)} rows: all {len(EXPECTED_QA_CHECKS)} film checks and {len(validator)} validator rows" if ok else f"missing {missing}, {len(validator)} validator rows")
    check("film QA: every check ran", c_all_ran)

    # ------------------------------------------------- orientation of the portrait sources
    portrait = [a for a in project.assets if a.portrait]

    def shots_of(name: str):
        return [s for s in (timeline.shots if timeline else []) if s.asset_id == name]

    def c_premise():
        used = [a.name for a in portrait if shots_of(a.name)]
        vid = next(a for a in portrait if a.kind == "video")
        probe = _ffprobe(project.media / vid.name, "-select_streams", "v:0", "-show_entries", "stream=width,height:stream_side_data=rotation")
        st = (probe.get("streams") or [{}])[0]
        rot = next((sd.get("rotation") for sd in st.get("side_data_list", []) if "rotation" in sd), None)
        ok = sorted(used) == sorted(a.name for a in portrait) and st.get("width") == 1920 and rot in (-90, 90, 270)
        return ok, f"the film uses {used}; {vid.name} is stored {st.get('width')}x{st.get('height')} with rotation {rot}"
    check("portrait sources are in the film", c_premise)

    def upright(asset_name: str, crop: bool):
        import numpy as np
        from src.render.orientation import uprightness
        scores = []
        for s in shots_of(asset_name):
            f = _frame(master, s.mid)
            if f is None:
                return None
            c = f[:, int(f.shape[1] * 0.36):int(f.shape[1] * 0.64)] if crop else f   # the pillarbox picture is the centre third
            scores.append((uprightness(c), uprightness(np.rot90(c, 1)), uprightness(np.rot90(c, 3))))
        if not scores:
            return None
        return tuple(float(np.mean(col)) for col in zip(*scores))

    def verdict(asset_name: str, crop: bool):
        u = upright(asset_name, crop)
        if u is None:
            return False, f"{asset_name}: no frame to measure"
        up, left, right = u
        ok = up >= UPRIGHT_MIN and up - max(left, right) >= UPRIGHT_MARGIN
        return ok, f"{asset_name}: sky above ground {up:.2f} as rendered, {left:.2f} turned a quarter one way, {right:.2f} the other"

    def c_video():
        """Past bug: a portrait iPhone video (stored landscape, display matrix -90) was shown sideways. The film QA's
        pillarbox test takes its idea of the source from the same resolver as the renderer, so this reads the picture itself."""
        vid = next(a for a in portrait if a.kind == "video")
        return verdict(vid.name, crop=True)
    check("portrait video is upright", c_video)

    def c_photo():
        """A portrait photo stored sideways with EXIF orientation 6 must be shown upright. The film QA does not
        check stills without faces."""
        ph = next(a for a in portrait if a.kind == "photo")
        return verdict(ph.name, crop=False)
    check("portrait photo is upright", c_photo)

    # ---------------------------------------------------------------- narration
    def c_fallback():
        ev = rj.get("fallbacks") or []
        chapters = {re.sub(r"^narration segment vo_", "", e.get("where", "")) for e in ev}
        want = {c.id for c in ProjectManifest.load(project.project_dir).chapters}
        ok = bool(ev) and all(e.get("kind") == "say_voice" for e in ev) and want <= chapters
        return ok, f"{len(ev)} fallback event(s), kinds {sorted({e.get('kind') for e in ev})}, chapters {sorted(chapters)}; first reason: {(ev[0].get('reason') if ev else '')[:70]}"
    check("narration: say fallback is recorded", c_fallback)

    def c_stale():
        """Past bug (cf44f33): the page build compared the narration file's hash with a key that ignored the lexicon,
        number words and voice settings, and warned that fresh narration was stale."""
        ed = post.get("editorial") or {}
        stale = [w for w in ed.get("warnings", []) if "stale" in w or "different text" in w]
        keys = ed.get("keys", [])
        bad = [k["chapter"] for k in keys if k["key"] not in k["audio"]]
        ok = bool(keys) and not stale and not bad
        return ok, (f"{len(keys)} chapters: audio names carry the synthesizer's key, no stale warning" if ok else f"stale warnings {stale}; chapters whose audio name lacks the key {bad}")
    check("narration: no false stale warning", c_stale)

    def c_narration_clean():
        text = " ".join(str(x) for x in (rj.get("youtube_warnings") or []) + [rj.get("metadata_mux_error") or ""])
        sentences = [s for ch in (sb.chapters if sb else []) for s in (ch.voiceover.sentences if ch.voiceover else [])]
        spans_ok = all(s.end_sec > s.start_sec >= 0 for s in sentences)
        ordered = all(b.start_sec >= a.end_sec - 1e-6 for ch in (sb.chapters if sb else []) if ch.voiceover for a, b in zip(ch.voiceover.sentences, ch.voiceover.sentences[1:]))
        vo = {e["chapter"]: e for e in (rj.get("audio") or {}).get("vo", [])}
        mixed = all(ch.chapter_id in vo and vo[ch.chapter_id]["dur"] > 0 for ch in (sb.chapters if sb else []) if ch.voiceover)
        ok = "narration" not in text.lower() and spans_ok and ordered and mixed and len(sentences) >= 4 and not rj.get("metadata_mux_error")
        return ok, f"{len(sentences)} sentences timed and mixed, no narration text in the render warnings ({len(rj.get('youtube_warnings') or [])} youtube notes)"
    check("narration: timed, mixed, no warnings in the render result", c_narration_clean)

    # ------------------------------------------------------- the master's structure
    def c_chapters():
        probe = _ffprobe(master, "-show_chapters")
        got = [(c["tags"].get("title"), float(c["start_time"])) for c in probe.get("chapters", [])]
        want = [(t, s) for t, s, _ in rj.get("chapters", [])]
        ok = len(got) >= 2 and len(got) == len(want) and all(g[0] == w[0] and abs(g[1] - w[1]) < 0.05 for g, w in zip(got, want))
        return ok, f"{len(got)} chapters in the file: " + ", ".join(f"{t} {s:.1f}" for t, s in got)
    check("chapters are embedded", c_chapters)

    def c_captions():
        cap = post.get("captions") or {}
        narrated = [s.text for ch in (sb.chapters if sb else []) if ch.voiceover for s in ch.voiceover.sentences]
        norm = lambda t: re.sub(r"\W+", " ", t).strip().lower()
        said = norm(" ".join(narrated))
        shown = norm(" ".join(cap.get("texts", [])))
        ok = cap.get("cues", 0) >= len(narrated) and shown == said and not cap.get("problems") and cap.get("srt_bytes", 0) > 0 and cap.get("vtt_bytes", 0) > 0
        return ok, (f"{cap.get('cues')} cues carry the {len(narrated)} narrated sentences word for word, {len(cap.get('problems') or [])} rule problems, "
                    f"SRT {cap.get('srt_bytes')} B, VTT {cap.get('vtt_bytes')} B")
    check("captions build", c_captions)

    def c_duration():
        v = _ffprobe(master, "-select_streams", "v:0", "-show_entries", "stream=duration")
        f = _ffprobe(master, "-show_entries", "format=duration")
        vd, fd = float(v["streams"][0]["duration"]), float(f["format"]["duration"])
        ok = abs(vd - layout_total) < 0.1 and abs(fd - layout_total) < 0.15 and abs(rj.get("duration_sec", 0) - layout_total) < 0.01
        return ok, f"layout {layout_total:.2f} s, video {vd:.2f} s, file {fd:.2f} s, render.json {rj.get('duration_sec')} s"
    check("master duration matches the layout", c_duration)

    def c_groups():
        files = sorted((project.cache_dir / "groups").glob("group_*.mov"))
        codecs = [(_ffprobe(f, "-select_streams", "v:0", "-show_entries", "stream=codec_name").get("streams") or [{}])[0].get("codec_name") for f in files]
        ok = len(files) >= 2 and all(c == "prores" for c in codecs)
        return ok, f"{len(files)} join groups, codecs {sorted(set(map(str, codecs)))}"
    check("ProRes join groups", c_groups)

    def c_delivery():
        ok = "delivery" not in rj and not list(project.out_dir.glob("*.family-preview*"))
        return ok, "no presets asked for, none encoded"
    check("delivery stage with no presets", c_delivery)

    # ---------------------------------------------------------------- resume
    def c_resume():
        if resume is None:
            return False, "the resume run did not start (the first render failed)"
        after = _read_json(project.out_dir / f"{PROJECT_ID}.render.json")
        reused = after.get("resumed_stages")
        same = master.exists() and _sha(master) == master_before
        ok = resume.returncode == 0 and reused == REUSABLE_STAGES and same
        return ok, (f"exit {resume.returncode}, reused {reused}, master unchanged: {same}" + (f"; {_tail(root / 'resume.log')}" if resume.returncode else ""))
    check("resume reuses every stage", c_resume)

    # ---------------------------------------------------------------- isolation
    def c_offline():
        guards = [_read_json(p) for p in sorted(root.glob("guards_*.json"))]
        net = [h for g in guards for h in g.get("network", [])]
        ace = [h for g in guards for h in g.get("ace", [])]
        f5 = sum(len(g.get("f5", [])) for g in guards)
        asr = sum(len(g.get("asr", [])) for g in guards)
        ok = bool(guards) and not net and not ace
        return ok, f"{len(net)} network attempts, {len(ace)} ACE-Step attempts ({f5} F5 and {asr} Whisper attempts refused, which the fallback and estimates cover)"
    check("no network, no ACE-Step", c_offline)

    def c_scratch():
        g = _read_json(root / "guards_render.json").get("config", {})
        want = project.env()
        bad = {k: v for k, v in {"MEDIA_DIR": g.get("MEDIA_DIR"), "VOICE_SAMPLE_DIR": g.get("VOICE_SAMPLE_DIR"), "MUSIC_DIR": g.get("MUSIC_DIR"),
                                 "OUTPUT_DIR": g.get("OUTPUT_DIR"), "CACHE_DIR": g.get("CACHE_DIR"), "MOVIE_MAKER_RUNS_DIR": g.get("RUNS_DIR"),
                                 "MOVIE_MAKER_LOCK_DIR": g.get("LOCK_DIR")}.items() if v != want[k]}
        outside = [p for p in (rj.get("output"),) if p and not str(p).startswith(str(root))]
        return not bad and not outside and bool(g), ("every folder the render used is in the scratch directory" if not bad and not outside else f"outside the scratch folder: {bad} {outside}")
    check("nothing outside the scratch folder", c_scratch)
    assert [c.name for c in out] == CHECK_NAMES, "CHECK_NAMES and the checks above differ"
    return out
