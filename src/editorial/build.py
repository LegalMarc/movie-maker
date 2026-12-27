"""Populate the edit database from a rendered cut (storyboard JSON + render JSON), without re-planning.

    movie-maker review build --project projects/sample_trip

What it records for a run (one run per render; building the same render again replaces its rows and
keeps every human decision):

* assets: the media pool with camera, capture time, GPS, focus and face metrics from the curation
  cache, the agent's star rating (re-derived with the deterministic v5 scorer), file ratings read from
  the originals' metadata, and the effective human rating
* chapters, shots (source slice, timeline slice, motion, transition, reasons, scores, alternatives)
* narration sentences timed on the film timeline by transcribing the actual narration audio, with what
  the voice really said next to what the script says
* clip dialogue: local ASR with word timestamps for every video used in the cut, and per shot which
  speech the cut plays and whether the slice cuts a sentence in half
* the pronunciation lexicon mirror, detected foreign-word candidates and where the narration uses them
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union

from src.core import safety
from src.core.config import CACHE_DIR, OUTPUT_DIR, WORKSPACE_ROOT
from src.core.manifest import ProjectManifest
from src.core.models import MediaAsset, MediaType
from src.editorial import alignment as AL
from src.editorial import ratings as RT
from src.editorial import versions as VN
from src.editorial.db import connect, db_path, jdump, jload, now_iso

logger = logging.getLogger(__name__)

GROUP_TITLES = {"cold_open": "Cold open", "reprise": "Reprise"}
USED_MIN_OVERLAP = 0.3  # seconds of a speech segment the cut must play for it to count as used


@dataclass
class BuildReport:
    run_id: str = ""
    shots: int = 0
    assets: int = 0
    sentences: int = 0
    videos_transcribed: int = 0
    dialogue_segments: int = 0
    lexicon_entries: int = 0
    candidates: int = 0
    file_ratings: Dict[str, int] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> str:
        return (f"run {self.run_id}: {self.shots} shots, {self.assets} assets, {self.sentences} narration sentences, "
                f"{self.videos_transcribed} videos transcribed ({self.dialogue_segments} dialogue segments), "
                f"{self.lexicon_entries} lexicon entries + {self.candidates} candidates, file ratings {self.file_ratings or 'none'}"
                + (f", {len(self.warnings)} warnings" if self.warnings else ""))


def apply_plan_layout(sb: dict) -> List[str]:
    """Plan-only builds have no render to say when things happen: compute every shot's and narration's position
    from the planner's own layout (``src.director.layout``). Mutates the storyboard dict, returns warnings."""
    warns: List[str] = []
    try:
        from src.core.models import NarrativeStoryboard
        from src.director import layout as L

        model = NarrativeStoryboard.model_validate(sb)
        before = {c["clip_id"]: c["timeline_start_sec"] for _, c in _iter_clips(sb)}
        L.apply_layout(model)
        pos = {c.clip_id: c.timeline_start_sec for c in L.all_clips(model)}
        moved = 0
        for _, c in _iter_clips(sb):
            if c["clip_id"] in pos:
                moved += abs(pos[c["clip_id"]] - before.get(c["clip_id"], 0.0)) > 0.05
                c["timeline_start_sec"] = pos[c["clip_id"]]
        for chap, cm in zip(sb.get("chapters", []), model.chapters):
            if chap.get("voiceover") and cm.voiceover:
                chap["voiceover"]["timeline_start_sec"] = cm.voiceover.timeline_start_sec
        sb["actual_duration_sec"] = model.actual_duration_sec
        if moved:
            warns.append(f"layout moved {moved} shot(s) from the storyboard's stored positions (the plan was edited after layout)")
        # map cards sit before each chapter's first shot
        segs, _, starts, _ = L.layout(model)
        at = {sg.path: t for sg, t in zip(segs, starts)}
        for chap in sb.get("chapters", []):
            if chap.get("map_scene") and f"map:{chap['chapter_id']}" in at:
                chap["map_scene"]["timeline_start_sec"] = at[f"map:{chap['chapter_id']}"]
    except Exception as e:
        warns.append(f"could not compute the layout ({e}); using the storyboard's stored positions")
    return warns


# ----------------------------------------------------------------- input discovery

def resolve_inputs(manifest: ProjectManifest, storyboard: Optional[Path] = None, render: Optional[Path] = None) -> Tuple[Path, Optional[Path]]:
    """Storyboard and render JSON: explicit, else the ones named after the manifest's output file."""
    if storyboard is None:
        stem = Path(manifest.output_filename).stem
        storyboard = Path(OUTPUT_DIR) / f"{stem}.storyboard.json"
    storyboard = Path(storyboard)
    if not storyboard.exists():
        raise FileNotFoundError(f"storyboard not found: {storyboard} (render the project first, or pass --storyboard)")
    if render is None:
        cand = storyboard.with_name(storyboard.name.replace(".storyboard.json", ".render.json"))
        render = cand if cand.exists() else None
    return storyboard, (Path(render) if render else None)


def find_notes(storyboard: Path) -> Optional[dict]:
    """The planner's notes file written next to a dry-run storyboard (``<name>.notes.json``), if any."""
    p = storyboard.with_name(storyboard.name.replace(".storyboard.json", ".notes.json"))
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except (OSError, ValueError):
        return None


def _iter_clips(sb: dict) -> Iterable[Tuple[str, dict]]:
    """(group id, clip dict) in timeline order."""
    for c in sb.get("cold_open", []):
        yield "cold_open", c
    for ch in sb.get("chapters", []):
        for c in ch.get("clips", []):
            yield ch["chapter_id"], c
    for c in sb.get("reprise", []):
        yield "reprise", c


# --------------------------------------------------------------------- assets

def _load_pool(manifest: ProjectManifest, clips: List[dict], scan_manifest: Optional[Path], say, media_dir: Optional[Path] = None) -> Dict[str, MediaAsset]:
    pool: Dict[str, MediaAsset] = {}
    sm = Path(scan_manifest) if scan_manifest else Path(CACHE_DIR) / "scan_manifest.json"
    if sm.exists():
        try:
            for d in json.loads(sm.read_text()):
                a = MediaAsset.model_validate(d)
                pool[a.id] = a
        except Exception as e:
            say(f"  scan manifest unreadable ({e}); using the cut's own clips")
    if media_dir is not None and Path(media_dir).is_dir():
        from src.core.config import PHOTO_EXTENSIONS, VIDEO_EXTENSIONS
        known = {p.name for p in Path(media_dir).rglob("*") if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in PHOTO_EXTENSIONS | VIDEO_EXTENSIONS}
        stems = {Path(i).stem.lower() for i in pool if Path(i).suffix.lower() in PHOTO_EXTENSIONS}
        missing = [n for n in known if n not in pool and not (Path(n).suffix.lower() in VIDEO_EXTENSIONS and Path(n).stem.lower() in stems)]
        if missing:  # the scan cache predates these files (or a newly supported type): the scanner probes only the new ones
            say(f"  {len(missing)} media file(s) are not in the scan cache: scanning them")
            try:
                from src.ingest.scanner import MediaScanner
                for a in MediaScanner(Path(media_dir), cache_dir=sm.parent).scan():
                    pool.setdefault(a.id, a)
            except Exception as e:
                say(f"  scan failed ({e})")
    for c in clips:  # anything the cut uses must exist, even if the scan cache is stale
        if c["asset_id"] not in pool:
            pool[c["asset_id"]] = MediaAsset(id=c["asset_id"], file_path=c["source_path"], media_type=MediaType(c["media_type"]),
                                             camera_model=c.get("camera_model"), duration_sec=max(c.get("source_out_sec", 0.0), 0.0))
    try:  # same preparation as the planner saw: clock offsets, then the deterministic scorer
        from src.curate.scorer import MediaScorer
        from src.geo.gps import apply_camera_offsets
        if manifest.camera_offsets:
            apply_camera_offsets(list(pool.values()), manifest.camera_offsets)
        MediaScorer().score_assets(list(pool.values()))
    except Exception as e:
        logger.warning("scoring pool failed: %s", e)
    return pool


SIDECAR_EXTENSIONS = {".aae", ".xmp", ".thm", ".lrv", ".xml"}


def extra_files(media_dir: Optional[Path], pool: Dict[str, MediaAsset]) -> List[dict]:
    """Every non-hidden file in the media folder that is not an asset: sidecars, Live Photo videos, unsupported types.
    The library lists them so that its count equals the number of files in the folder."""
    if media_dir is None or not Path(media_dir).is_dir():
        return []
    from src.core.config import PHOTO_EXTENSIONS, VIDEO_EXTENSIONS
    by_stem = {Path(i).stem.lower(): i for i in pool}
    paths = {Path(a.file_path).resolve() for a in pool.values()}
    out: List[dict] = []
    for p in sorted(Path(media_dir).rglob("*")):
        if not p.is_file() or p.name.startswith(".") or p.resolve() in paths or p.name in pool:
            continue
        stem = p.stem.lower()
        ext, mate = p.suffix.lower(), by_stem.get(stem) or by_stem.get(re.sub(r"^(img_)o(\d)", r"\1\2", stem))  # Photos names edit data IMG_O1234.AAE for IMG_1234
        if ext in VIDEO_EXTENSIONS and mate:
            kind, why = "companion", f"the video half of the Live Photo {mate}; it is not a separate clip"
        elif ext in SIDECAR_EXTENSIONS:
            kind, why = "sidecar", f"sidecar{f' of {mate}' if mate else ''} ({ext} edit or metadata data written by the phone or an editor), not media"
        elif ext in PHOTO_EXTENSIONS | VIDEO_EXTENSIONS:
            kind, why = "unsupported", "a media type, but the scanner could not read it"
        else:
            kind, why = "unsupported", f"not a media type ({ext or 'no extension'})"
        out.append({"id": p.name, "path": str(p), "kind": kind, "reason": why})
    return out


def _frame_info(asset: MediaAsset):
    """Cached focus and face metrics (read only; never triggers analysis)."""
    try:
        from src.curate import dedupe
        return dedupe._load_cached(dedupe._cache_key(asset), asset.id)
    except Exception:
        return None


def _probe_fps(path: str) -> Optional[float]:
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate,r_frame_rate",
                            "-of", "json", path], capture_output=True, text=True, timeout=30)
        s = (json.loads(r.stdout or "{}").get("streams") or [{}])[0]
        for k in ("avg_frame_rate", "r_frame_rate"):
            n, _, d = (s.get(k) or "0/1").partition("/")
            if float(d or 1) and float(n) / float(d or 1) > 0:
                return round(float(n) / float(d or 1), 3)
    except Exception:
        pass
    return None


def _write_assets(conn, pool: Dict[str, MediaAsset], say, extras: Optional[List[dict]] = None) -> None:
    videos = [a for a in pool.values() if a.media_type == MediaType.VIDEO and Path(a.file_path).exists()]
    with ThreadPoolExecutor(8) as ex:
        fps = dict(zip([a.id for a in videos], ex.map(lambda a: _probe_fps(a.file_path), videos)))
    t = now_iso()
    conn.execute("BEGIN")
    try:
        for a in pool.values():
            fi = _frame_info(a)
            f = fps.get(a.id)
            conn.execute(
                """INSERT INTO assets(asset_id, path, media_type, camera, captured_at, gps_lat, gps_lon, gps_inferred, altitude_m, width, height,
                       duration_sec, fps, is_hdr, slowmo, timelapse, sharpness, sharp_peak, faces, face_area, humans, agent_stars, agent_reasons, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(asset_id) DO UPDATE SET path=excluded.path, media_type=excluded.media_type, camera=excluded.camera,
                       captured_at=excluded.captured_at, gps_lat=excluded.gps_lat, gps_lon=excluded.gps_lon, gps_inferred=excluded.gps_inferred,
                       altitude_m=excluded.altitude_m, width=excluded.width, height=excluded.height, duration_sec=excluded.duration_sec,
                       fps=COALESCE(excluded.fps, fps), is_hdr=excluded.is_hdr, slowmo=COALESCE(excluded.slowmo, slowmo),
                       sharpness=COALESCE(excluded.sharpness, sharpness), sharp_peak=COALESCE(excluded.sharp_peak, sharp_peak),
                       faces=COALESCE(excluded.faces, faces), face_area=COALESCE(excluded.face_area, face_area),
                       humans=COALESCE(excluded.humans, humans), agent_stars=excluded.agent_stars, agent_reasons=excluded.agent_reasons,
                       updated_at=excluded.updated_at""",
                (a.id, a.file_path, a.media_type.value, a.camera_model, a.created_at.isoformat() if a.created_at else None, a.gps_lat, a.gps_lon,
                 int(a.gps_inferred), a.altitude_m, a.width, a.height, a.duration_sec, f, int(a.is_hdr),
                 (1 if f and f >= 100 else (0 if f else None)), None,
                 fi.sharpness if fi else None, (fi.sharp_peak if fi and fi.sharp_peak >= 0 else None), fi.faces if fi else None,
                 fi.face_area if fi else None, fi.humans if fi else None, a.star_rating, jdump(a.rating_reasons), t))
        known = {x["id"] for x in extras or []}
        conn.execute("DELETE FROM assets WHERE media_type='other'" + (" AND asset_id NOT IN (%s)" % ",".join("?" * len(known)) if known else ""), list(known))
        for x in extras or []:
            conn.execute("INSERT INTO assets(asset_id, path, media_type, agent_reasons, updated_at) VALUES (?,?,?,?,?) "
                         "ON CONFLICT(asset_id) DO UPDATE SET path=excluded.path, media_type=excluded.media_type, agent_reasons=excluded.agent_reasons, updated_at=excluded.updated_at",
                         (x["id"], x["path"], "other", jdump([x["kind"], x["reason"]]), t))
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


# ------------------------------------------------------------------ narration

def _vo_start(chap: dict, render: Optional[dict]) -> float:
    if render:
        for v in (render.get("audio") or {}).get("vo", []):
            if v.get("chapter") == chap["chapter_id"]:
                return float(v["start"])
    return float((chap.get("voiceover") or {}).get("timeline_start_sec", 0.0))


@dataclass
class _Heard:
    start: float
    end: float
    text: str


def _estimated_words(script: str, dur: float) -> List[_Heard]:
    toks = AL.tokenize(script)
    step = dur / max(1, len(toks))
    return [_Heard(i * step, (i + 1) * step, t) for i, t in enumerate(toks)]


def _project_synth(manifest: ProjectManifest):
    """The project's synthesizer as the render builds it (no model is loaded until synthesis)."""
    from src.core.config import CACHE_DIR
    from src.voice.settings import VoiceSettings
    from src.voice.synthesizer import VoiceSynthesizer
    project_dir = Path(manifest.root) if manifest.root else None
    settings = VoiceSettings.for_project(project_dir) if project_dir else VoiceSettings()
    return VoiceSynthesizer(CACHE_DIR, pronunciations=manifest.pronunciations, settings=settings, project_dir=project_dir)


def _narration_key(script_text: str, manifest: ProjectManifest) -> Tuple[str, str]:
    """(spoken text, 8-char cache key) exactly as the synthesizer computes them for this project.

    Reuses VoiceSynthesizer.spoken_text (lexicon, number normalisation, manifest map) and the voice
    settings signature, so this check cannot drift from what the render actually voiced."""
    synth = _project_synth(manifest)
    spoken = synth.spoken_text(script_text)
    sig = synth.settings.signature()
    return spoken, hashlib.md5((spoken + (f"|{sig}" if sig else "")).encode("utf-8")).hexdigest()[:8]


def _narration(chap: dict, render: Optional[dict], manifest: ProjectManifest, transcribe_fn, language: str, say):
    """(sentence timings, heard transcript text, spoken script, hash ok, warnings) for one chapter's narration."""
    vo = chap.get("voiceover") or {}
    script = vo.get("script_text") or ""
    try:  # delivery markup ([pause 0.6], *emphasis*, [warm]) is not spoken text: align and compare without it
        from src.voice.markup import strip_markup
        script = strip_markup(script)
    except Exception:
        pass
    if not script.strip():
        return [], "", "", None, []
    spoken, key = _narration_key(vo.get("script_text") or "", manifest)
    synth = _project_synth(manifest)
    try:  # the key covers the raw script (markup included); display and alignment use the spoken words only
        from src.voice.markup import strip_markup
    except Exception:
        strip_markup = lambda t: t
    spoken = strip_markup(spoken)
    respell = lambda t: strip_markup(synth.spoken_text(t))  # what the render's synthesizer was given, per sentence
    warnings: List[str] = []
    start = _vo_start(chap, render)
    audio = vo.get("audio_file_path")
    hash_ok = None
    if audio:
        m = re.search(r"_([0-9a-f]{8})(?:_say)?\.wav$", audio)   # the `say` fallback is cached under the same key, with a suffix
        if m:
            hash_ok = key == m.group(1)
            if not hash_ok:
                warnings.append(f"{chap['chapter_id']}: narration audio is stale: it was synthesized from different text or voice settings than the current script, lexicon and voice")
    words: List = []
    heard_text = ""
    if audio and Path(audio).exists() and transcribe_fn is not None:
        try:
            tr = transcribe_fn(audio, language=language)
            words = tr.words()
            heard_text = tr.text
        except Exception as e:
            warnings.append(f"{chap['chapter_id']}: transcription of the narration failed: {e}")
    planned = vo.get("sentences") or []
    if not words:
        if planned and "".join(AL.split_sentences(script)) == "".join(p["text"] for p in planned):
            words = []  # the planner's own sentence timing, spread over each sentence's words
            for p in planned:
                toks = AL.tokenize(p["text"])
                step = (p["end_sec"] - p["start_sec"]) / max(1, len(toks))
                words += [_Heard(p["start_sec"] + i * step, p["start_sec"] + (i + 1) * step, t) for i, t in enumerate(toks)]
            warnings.append(f"{chap['chapter_id']}: narration timing taken from the plan's sentence timings (no audio transcript)")
        else:
            words = _estimated_words(script, float(vo.get("duration_sec") or 0.0))
            warnings.append(f"{chap['chapter_id']}: narration timing is estimated from word counts (no narration audio transcript)")
    sents = AL.align_narration(script, words, respell=respell, offset=start)
    return sents, heard_text, spoken, hash_ok, warnings


# ---------------------------------------------------------------------- lexicon

def _lexicon(project_root: Path, manifest: ProjectManifest, texts: List[str], say):
    """Entries from lexicon.yaml plus detected candidates (derived, not saved). Returns [(key, row dict)]."""
    rows: Dict[str, dict] = {}
    try:
        from src.voice.lexicon import Lexicon, detect_candidates
    except Exception as e:  # the voice stream's module is optional here
        say(f"  pronunciation lexicon unavailable ({e}); the Pronunciation tab starts empty")
        return rows, 0, 0
    lex = Lexicon.load(project_root, manifest.pronunciations)
    mtime = datetime.fromtimestamp(lex.path.stat().st_mtime, timezone.utc).astimezone().isoformat(timespec="seconds") if lex.path and lex.path.exists() else None
    for e in lex.entries:
        rows[e.word.lower()] = dict(display_word=e.word, language=e.language, ipa=e.ipa, respelling=e.respelling,
                                    alternatives=e.alternatives, status=e.status, notes=e.notes, source=e.source or "lexicon", updated_at=mtime)
    n_cand = 0
    try:
        cands = detect_candidates(texts, hints=lex.languages, skip=[e.word for e in lex.entries])
    except Exception as e:
        say(f"  foreign-word detection failed: {e}")
        cands = []
    for c in cands:
        try:
            ent = lex.derive(c.word, c.language_guess if c.language_guess != "und" else "")
        except Exception:
            ent = None
        rows[c.word.lower()] = dict(display_word=c.word, language=(ent.language if ent and ent.language != "und" else c.language_guess),
                                    ipa=ent.ipa if ent else "", respelling=ent.respelling if ent else "",
                                    alternatives=ent.alternatives if ent else [], status="needs_review",
                                    notes=c.reason, source="detected", updated_at=None)
        n_cand += 1
    return rows, len(lex.entries), n_cand


def _word_uses(lexrows: Dict[str, dict], chapters: List[dict]) -> List[tuple]:
    """Where narration says each lexicon word: token ranges, what the recogniser heard, and when."""
    if not lexrows:
        return []
    keys = sorted(lexrows, key=lambda k: -len(k))
    alts = "|".join(r"\s+".join(re.escape(p) for p in k.split()) for k in keys)
    pat = re.compile(rf"(?<!\w)(?:{alts})(?!\w)", re.IGNORECASE | re.UNICODE)
    out = []
    for ch in chapters:
        for s in ch["sentences"]:
            spans = []  # char span of each whitespace token, in tokenize() order
            pos = 0
            for t in s.text.split():
                i = s.text.index(t, pos)
                pos = i + len(t)
                if re.search(r"\w", t):
                    spans.append((i, pos))
            for m in pat.finditer(s.text):
                ti = [k for k, (a, b) in enumerate(spans) if a < m.end() and b > m.start()]
                if not ti:
                    continue
                w = [s.words[k] for k in ti]
                heard = " ".join((x.heard if x.heard else x.text) for x in w)
                heard = re.sub(r"[^\w\s'-]", "", heard, flags=re.UNICODE)
                out.append((m.group(0).lower() if m.group(0).lower() in lexrows else " ".join(m.group(0).lower().split()),
                            ch["chapter_id"], s.idx, ti[0], ti[-1], m.group(0), heard.strip(), w[0].start, w[-1].end))
    return out


# ----------------------------------------------------------------------- dialogue

def _dialogue(conn, assets: Dict[str, dict], transcribe_fn, say, workers_note: str = "") -> Dict[str, object]:
    """Transcribe each video once; store transcripts. Returns {asset_id: Transcript}."""
    out = {}
    ids = list(assets)
    for i, aid in enumerate(ids, 1):
        path = assets[aid]["path"]
        if not Path(path).exists():
            continue
        try:
            tr = transcribe_fn(path)
        except Exception as e:
            logger.warning("transcription failed for %s: %s", aid, e)
            continue
        out[aid] = tr
        if i % 10 == 0 or i == len(ids):
            say(f"  transcribed {i}/{len(ids)} videos")
    conn.execute("BEGIN")
    try:
        for aid, tr in out.items():
            conn.execute("DELETE FROM dialogue_segments WHERE asset_id=?", (aid,))
            conn.execute("INSERT OR REPLACE INTO transcribed_assets(asset_id, language, audible, segment_count, model, transcribed_at) VALUES (?,?,?,?,?,?)",
                         (aid, tr.language, int(tr.audible), len(tr.segments), tr.model, now_iso()))
            for i, s in enumerate(tr.segments):
                conn.execute("INSERT INTO dialogue_segments(asset_id, idx, start, end, text, language, avg_logprob, no_speech_prob, confident, words) VALUES (?,?,?,?,?,?,?,?,?,?)",
                             (aid, i, s.start, s.end, s.text, tr.language, s.avg_logprob, s.no_speech_prob, int(s.confident),
                              jdump([[w.start, w.end, w.text, w.prob] for w in s.words])))
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return out


def shot_dialogue_rows(run_id: str, clip: dict, transcript) -> List[tuple]:
    """Speech segments that overlap the shot's source slice."""
    rows = []
    a, b = float(clip["source_in_sec"]), float(clip["source_out_sec"])
    for i, s in enumerate(transcript.segments):
        ov = min(b, s.end) - max(a, s.start)
        if ov <= 0:
            continue
        inside = s.start >= a - 0.05 and s.end <= b + 0.05
        rows.append((run_id, clip["clip_id"], clip["asset_id"], i, round(ov, 3), int(inside), int(ov >= USED_MIN_OVERLAP and s.confident)))
    return rows


def _sentence_meta(chap: dict, idx: int, text: str) -> Optional[dict]:
    """The planner's picture match for one narration sentence (clip ids, best asset, confidence, review flag)."""
    for p in (chap.get("voiceover") or {}).get("sentences") or []:
        if p.get("index") == idx and "".join(p.get("text", "").split()) == "".join(text.split()):
            return {"clip_ids": p.get("clip_ids") or [], "best": p.get("best_asset_id"), "confidence": p.get("confidence"),
                    "needs_review": bool(p.get("needs_review")), "reason": p.get("reason")}
    return None


EXTRA_KEYS = ("speed", "speed_kind", "dialogue_feature", "dialogue_text", "motion_pace", "pair_id", "caption", "lower_third_text")


def shot_extra(c: dict) -> dict:
    """Plan-time fields beyond the v5.1 ones: slow motion, dialogue feature, reaction pair, sync review."""
    d = c.get("decision") or {}
    ex = {k: c[k] for k in EXTRA_KEYS if c.get(k) not in (None, False, "")}
    for k in ("match_confidence", "needs_review", "moment_exempt", "pinned"):
        if d.get(k) not in (None, False):
            ex[k] = d[k]
    if d.get("matched_sentence") is not None:
        ex["matched_sentence"] = d["matched_sentence"]
    return ex


# ------------------------------------------------------------------------ reasons

def derived_reasons(clip: dict, asset: Optional[dict], group: str) -> List[str]:
    """What can be said about a shot from v5.1 data alone (the planner records no reasons yet)."""
    r: List[str] = []
    kind = clip.get("shot_kind") or ""
    if asset and asset.get("agent_reasons"):
        r += [x for x in jload(asset["agent_reasons"], []) if x][:3]
    labels = {"video": "video moment chosen for its motion and stability", "pano": "wide panorama: scenery", "people": "people in frame",
              "detail": "detail shot", "still": "still"}
    if kind in labels:
        r.append(f"shot kind: {labels[kind]}")
    if clip.get("is_breathing"):
        r.append("the chapter's narration-free breathing shot (the voiceover is silent here)")
    r.append("enters with a hard cut" if clip.get("transition_in") == "cut" else "enters with a short dissolve (calm moment)")
    if clip.get("media_type") == "photo" and clip.get("motion_effect") not in (None, "static"):
        r.append("camera move: " + clip["motion_effect"].replace("ken_burns_", "").replace("_", " "))
    if group == "cold_open":
        r.append("cold open: a hook from the best moments of the whole trip")
    elif group == "reprise":
        r.append("reprise: an echo of earlier moments")
    if asset and asset.get("faces"):
        r.append(f"{asset['faces']} face(s), largest covers {100 * (asset.get('face_area') or 0):.0f}% of the frame")
    return r


# ------------------------------------------------------------------------ main

def build_project(project_root: Union[str, Path], storyboard: Optional[Path] = None, render: Optional[Path] = None,
                  run_id: Optional[str] = None, transcribe_fn: Optional[Callable] = None, asr: bool = True,
                  all_videos: bool = False, scan_manifest: Optional[Path] = None, read_ratings: bool = True,
                  narration_language: str = "en", label: Optional[str] = None, say: Callable[[str], None] = print) -> BuildReport:
    root = Path(project_root)
    if root.is_file():
        root = root.parent
    manifest = ProjectManifest.load(root)
    sb_path, rj_path = resolve_inputs(manifest, storyboard, render)
    sb = json.loads(sb_path.read_text())
    rj = json.loads(rj_path.read_text()) if rj_path else None
    run_id = run_id or sb_path.name.replace(".storyboard.json", "")
    rep = BuildReport(run_id=run_id)
    run_kind = "render" if rj is not None else "plan"
    notes = find_notes(sb_path) if run_kind == "plan" else None
    if run_kind == "plan":
        rep.warnings += apply_plan_layout(sb)
    if transcribe_fn is None and asr:
        from src.audio.transcribe import transcribe as transcribe_fn  # type: ignore
    if not asr:
        transcribe_fn = None

    clips = [c for _, c in _iter_clips(sb)]
    say(f"[1/6] media pool ({len(clips)} shots in the cut)")
    media_dir = None
    if manifest.media_dir:
        md = Path(manifest.media_dir)
        media_dir = md if md.is_absolute() else WORKSPACE_ROOT / md
    safety.register_media_root(media_dir)
    pool = _load_pool(manifest, clips, scan_manifest, say, media_dir)
    conn = connect(db_path(root))
    try:
        _write_assets(conn, pool, say, extra_files(media_dir, pool))
        rep.assets = len(pool)
        arows = {r["asset_id"]: dict(r) for r in conn.execute("SELECT * FROM assets")}

        say("[2/6] narration: transcribing the voiceover audio and timing every sentence")
        chapters: List[dict] = []
        total = float((rj or {}).get("duration_sec") or sb.get("actual_duration_sec") or 0.0)
        groups = [("cold_open", None, sb.get("cold_open", []))] + [(c["chapter_id"], c, c.get("clips", [])) for c in sb.get("chapters", [])] + [("reprise", None, sb.get("reprise", []))]
        for ord_, (gid, chap, gclips) in enumerate(groups):
            if not gclips:
                continue
            kind = gid if gid in GROUP_TITLES else "chapter"
            sents, heard, spoken, hash_ok, warns = ([], "", "", None, [])
            if chap is not None:
                sents, heard, spoken, hash_ok, warns = _narration(chap, rj, manifest, transcribe_fn, narration_language, say)
                rep.warnings += warns
            chapters.append(dict(chapter_id=gid, ord=ord_, kind=kind, chap=chap, clips=gclips, sentences=sents, heard=heard, spoken=spoken,
                                 title=(chap or {}).get("title") or GROUP_TITLES.get(gid, gid), hash_ok=hash_ok))
            rep.sentences += len(sents)

        say("[3/6] clip dialogue: transcribing the videos in the cut" + (" and the rest of the pool" if all_videos else ""))
        video_ids = {c["asset_id"] for c in clips if c["media_type"] == "video"}
        if all_videos:
            video_ids |= {aid for aid, a in arows.items() if a["media_type"] == "video"}
        transcripts = _dialogue(conn, {aid: arows[aid] for aid in sorted(video_ids) if aid in arows}, transcribe_fn, say) if transcribe_fn else {}
        rep.videos_transcribed = len(transcripts)
        rep.dialogue_segments = sum(len(t.segments) for t in transcripts.values())

        say("[4/6] pronunciation lexicon and foreign-word uses")
        texts = [(ch["chap"] or {}).get("voiceover", {}).get("script_text", "") for ch in chapters if ch["chap"]]
        lexrows, n_lex, n_cand = _lexicon(root, manifest, texts, say)
        rep.lexicon_entries, rep.candidates = n_lex, n_cand
        uses = _word_uses(lexrows, chapters)

        say("[5/6] writing the database")
        built = now_iso()
        created = datetime.fromtimestamp(sb_path.stat().st_mtime, timezone.utc).astimezone().isoformat(timespec="seconds")
        mh = hashlib.sha1((root / "story.yaml").read_bytes()).hexdigest()[:16] if (root / "story.yaml").exists() else ""
        sh = hashlib.sha1(sb_path.read_bytes()).hexdigest()[:16]
        conn.execute("BEGIN")
        try:
            old = conn.execute("SELECT label FROM runs WHERE run_id=?", (run_id,)).fetchone()
            conn.execute("DELETE FROM runs WHERE run_id=?", (run_id,))  # cascades the run's plan-derived rows
            if not label:    # a clean label: the version and film or plan (src/editorial/versions.py); a rebuild keeps a name somebody chose
                kept = old["label"] if old and not VN.is_auto_label(old["label"], sb.get("title")) else None
                label = kept or VN.default_label(run_id, run_kind, sb.get("title"))
            conn.execute("UPDATE runs SET is_current=0")
            nshots = len(clips)
            conn.execute("INSERT INTO runs(run_id,label,storyboard_path,render_path,output_path,manifest_hash,storyboard_hash,duration_sec,shot_count,master_json,created_at,built_at,is_current,kind,notes_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,1,?,?)",
                         (run_id, label, str(sb_path), str(rj_path) if rj_path else None, (rj or {}).get("output"), mh, sh, total, nshots,
                          jdump((rj or {}).get("master")) if rj else None, created, built, run_kind, jdump(notes) if notes else None))
            ord_ = 0
            for ch in chapters:
                chap = ch["chap"] or {}
                vo = chap.get("voiceover") or {}
                cs = [c["timeline_start_sec"] for c in ch["clips"]]
                ce = [c["timeline_start_sec"] + c["duration_sec"] for c in ch["clips"]]
                conn.execute("INSERT INTO chapters(run_id,chapter_id,ord,kind,title,card_kicker,card_title,card_subtitle,script,spoken_script,tl_start,tl_end,vo_path,vo_start,vo_dur,vo_heard,map_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                             (run_id, ch["chapter_id"], ch["ord"], ch["kind"], ch["title"], chap.get("card_kicker"), chap.get("card_title"), chap.get("card_subtitle"),
                              vo.get("script_text"), ch["spoken"], min(cs), max(ce), vo.get("audio_file_path"),
                              _vo_start(chap, rj) if vo else None, vo.get("duration_sec"), ch["heard"], jdump(chap.get("map_scene")) if chap.get("map_scene") else None))
                for s in ch["sentences"]:
                    conn.execute("INSERT INTO sentences(run_id,chapter_id,idx,text,spoken_text,start,end,heard_text,match_ratio,words,meta) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                                 (run_id, ch["chapter_id"], s.idx, s.text, s.spoken_text, s.start, s.end, s.heard_text, s.match_ratio,
                                  jdump([{"t": w.text, "s": w.start, "e": w.end, "h": w.heard, "ok": w.ok, "sp": w.spoken} for w in s.words]),
                                  jdump(_sentence_meta(chap, s.idx, s.text))))
                for c in ch["clips"]:
                    ord_ += 1
                    a = arows.get(c["asset_id"])
                    dec = c.get("decision") or {}
                    reasons = list(dec.get("reasons") or []) or derived_reasons(c, a, ch["chapter_id"])
                    tr = transcripts.get(c["asset_id"])
                    sd = shot_dialogue_rows(run_id, c, tr) if tr else []
                    conn.execute("INSERT INTO shots(run_id,clip_id,ord,group_id,section,asset_id,media_type,shot_kind,src_in,src_out,tl_in,tl_out,duration,motion,transition_in,is_breathing,reasons,scores,alternatives,matched_sentence,decision_json,speech_in_slice,extra) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                 (run_id, c["clip_id"], ord_, ch["chapter_id"], c.get("section"), c["asset_id"], c["media_type"], c.get("shot_kind"),
                                  c["source_in_sec"], c["source_out_sec"], c["timeline_start_sec"], c["timeline_start_sec"] + c["duration_sec"], c["duration_sec"],
                                  c.get("motion_effect"), c.get("transition_in"), int(bool(c.get("is_breathing"))), jdump(reasons),
                                  jdump(dec.get("scores") or {}), jdump(dec.get("alternatives") or []), jdump(dec.get("matched_sentence")),
                                  jdump(dec) if dec else None, (int(any(r[6] for r in sd)) if tr is not None else None), jdump(shot_extra(c))))
                    for r in sd:
                        conn.execute("INSERT INTO shot_dialogue(run_id,clip_id,asset_id,seg_idx,overlap_sec,inside,used) VALUES (?,?,?,?,?,?,?)", r)
            rep.shots = ord_
            for key, row in lexrows.items():
                conn.execute("INSERT INTO lexicon(word,display_word,language,ipa,respelling,alternatives,status,notes,source,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?) "
                             "ON CONFLICT(word) DO UPDATE SET display_word=excluded.display_word, language=excluded.language, ipa=excluded.ipa, respelling=excluded.respelling, "
                             "alternatives=excluded.alternatives, status=excluded.status, notes=excluded.notes, source=excluded.source, updated_at=excluded.updated_at",
                             (key, row["display_word"], row["language"], row["ipa"], row["respelling"], jdump(row["alternatives"]), row["status"],
                              row["notes"], row["source"], row["updated_at"]))
            conn.execute("DELETE FROM lexicon WHERE word NOT IN (%s)" % ",".join("?" * len(lexrows)), list(lexrows)) if lexrows else None
            for u in uses:
                conn.execute("INSERT OR IGNORE INTO word_uses(run_id,word,chapter_id,sent_idx,tok_start,tok_end,surface,heard,start,end) VALUES (?,?,?,?,?,?,?,?,?,?)", (run_id,) + u)
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

        say("[6/6] ratings from the originals' metadata")
        if read_ratings:
            rep.file_ratings = RT.read_ratings_into_db(conn)
        else:
            RT.refresh_human_stars(conn)
    finally:
        conn.close()
    say(rep.summary())
    return rep
