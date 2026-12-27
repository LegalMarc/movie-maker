"""Film-aware QA of a rendered master: ``run_qa(master, storyboard)`` returns a ``QAReport`` of named checks.

The generic delivery validator (``scripts/validate_master.py``: streams, duration, loudness, black, silence, HDR,
rotation) knows nothing about the film. These checks use the storyboard and the layout to know where every shot, card,
map, narration sentence and dialogue clip sits on the final timeline:

  1  sideways frames        faces by head roll as stored and turned, horizon, and the pillarbox a video source implies
  2  repeated moments       Vision feature prints of mid-shot frames, plus overlapping source ranges
  3  frozen and black       ffmpeg freezedetect and blackdetect, excused where the layout puts a still, a card or a fade
  4  clicks                 isolated high-band spikes in the decoded audio
  5  dialogue over narration  from the sentence timings and the dialogue clips
  6  loudness               per section against the programme, and each narration sentence against the music bed
  7  title-safe areas       card, lower-third and map text against the 90 percent rectangle
  8  validator              the generic delivery checks, one row each
  9  colour                 (``qa/colour.py``) clipped highlights, crushed blacks, skin tones, white-balance outliers and colour jumps
                            at hard cuts, from the same per-shot frames, all WARN level

``qa_gate`` runs it at the end of a render and returns the summary recorded in render.json. The thresholds
are constants in the check modules, calibrated on a finished film.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from src.core.models import NarrativeStoryboard
from src.qa import audio as qa_audio
from src.qa import colour as qc
from src.qa import visual as qv
from src.qa import vision
from src.qa.results import CheckResult, QAReport, failed, passed, warned
from src.qa.timeline import Timeline, build_timeline

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DURATION_TOL_SEC = 0.25          # master picture length against the layout
WORKERS = 8


# ================================================================== generic validator

def _load_validator():
    path = REPO_ROOT / "scripts" / "validate_master.py"
    spec = importlib.util.spec_from_file_location("validate_master_vendored", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# What the generic validator expects of a master of each output, over its SDR defaults (BT.709 H.264 8-bit): an HDR master is
# HEVC Main10 tagged BT.2020 / ARIB STD-B67 / BT.2020nc, so the validator's tag checks hold it to that and its "hdr leak" row, which
# fails an HDR transfer in a master whose spec expects SDR, does not fire for it. The vendored script is unchanged.
OUTPUT_SPECS = {
    "hlg2020": {"video": {"codec": "hevc", "pix_fmt": "yuv420p10le", "color_primaries": "bt2020", "color_transfer": "arib-std-b67",
                          "color_space": "bt2020nc"}},
}


def validator_results(master: Path, spec: Optional[dict], target_sec: Optional[float] = None,
                      frame_size: Optional[tuple] = None, output: str = "sdr709") -> List[CheckResult]:
    """Every check of the generic validator as its own row, named ``validator: <check>``. ``frame_size`` is the film's
    (width, height): the validator's default is 1080p, so a 4K film is held to its own size unless the spec names one. ``output``
    selects the tags and format the master is held to (``OUTPUT_SPECS``); a project's ``validation_spec.json`` still wins."""
    vm = _load_validator()
    merged = vm.merge(vm.merge(vm.DEFAULT_SPEC, OUTPUT_SPECS.get(output, {})), spec or {})
    if frame_size:
        want = (spec or {}).get("video", {})
        merged["video"] = dict(merged["video"], width=want.get("width", frame_size[0]), height=want.get("height", frame_size[1]))
    if target_sec and not merged["duration"].get("target_sec"):
        merged["duration"] = dict(merged["duration"], target_sec=target_sec)
    tmp = Path(tempfile.mkdtemp(prefix="qa_validate_"))
    try:
        dur = float(vm.probe(master)["format"].get("duration", 0)) or 1.0
        rep = vm.validate(master, merged, tmp, dur, [])   # one contact-sheet frame: the sheet is not used here
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out = []
    for c in rep["checks"]:
        name = f"validator: {c['name']}"
        out.append(passed(name, str(c["detail"])) if c["pass"] else failed(name, str(c["detail"])))
    return out


def check_timeline_match(master: Path, tl: Timeline) -> CheckResult:
    """The master's picture is as long as the layout says (a shorter one lost shots, a longer one has a padded tail)."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=duration", "-of", "csv=p=0", str(master)],
                       capture_output=True, text=True)
    try:
        got = float(r.stdout.strip().split("\n")[0].split(",")[0])
    except ValueError:
        return failed("timeline match", f"cannot read the video duration of {master}")
    diff = got - tl.total
    if abs(diff) > DURATION_TOL_SEC:
        return failed("timeline match", f"picture is {got:.2f} s, the layout of the storyboard says {tl.total:.2f} s ({diff:+.2f} s)", [min(got, tl.total)])
    return passed("timeline match", f"picture {got:.2f} s against {tl.total:.2f} s from the layout ({diff:+.2f} s)")


# ================================================================== picture stage

def _sample_orientation(tl: Timeline, manifest) -> Dict[int, qv.Geometry]:
    """What each video shot's source should look like in the frame (pillarbox or full frame), as the renderer decides it."""
    from src.render import orientation

    def one(s):
        try:
            ov = manifest.orientation_overrides.get(Path(s.source_path).name) if manifest is not None else None
            g = orientation.resolve(Path(s.source_path), ov)
            w, h = g.display_size
            return s.index, qv.expected_geometry(w, h)
        except Exception as e:   # an unreadable source is the render's problem, not a QA finding
            logger.info("orientation of %s unreadable: %s", s.source_path, e)
            return s.index, None

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        return {i: g for i, g in ex.map(one, [s for s in tl.shots if s.media_type == "video"]) if g is not None}


def picture_checks(master: Path, tl: Timeline, work: Path, manifest=None) -> List[CheckResult]:
    """Checks 1 and 2 and the five colour checks. One mid-shot frame per shot is decoded once (a JPEG for Vision and a lossless
    PNG in full-range RGB for the colour measurements); two more frames beside each hard cut feed the colour-jump check."""
    have_vision = vision.available()
    frames = qv.grab_frames(master, [s.mid for s in tl.shots], work / "shots", workers=WORKERS, png_too=True)
    geoms = _sample_orientation(tl, manifest)
    fits = {i: g.fit_px for i, g in geoms.items() if g.expect_pillar}

    def analyse(item):
        s, p = item
        if p is None:
            return s.index, None, None, None
        fv = None
        try:
            if have_vision:
                fv = vision.analyze_frame(p)
        except Exception as e:
            logger.warning("Vision failed on %s: %s", s.clip_id, e)
        try:
            cm = qc.measure_frame(qc.load_rgb(p.with_suffix(".png")), fv.faces_up if fv is not None else [], fits.get(s.index))
            return s.index, fv, qv.gray_of(p), cm
        except Exception as e:
            logger.warning("frame of %s unreadable: %s", s.clip_id, e)
            return s.index, fv, None, None

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        analysed = list(ex.map(analyse, zip(tl.shots, frames)))
    vis = {i: fv for i, fv, _, _ in analysed if fv is not None}
    grays = {i: g for i, _, g, _ in analysed}
    cmeas = {i: cm for i, _, _, cm in analysed if cm is not None}
    missing = [tl.shots[i].clip_id for i, _, g, _ in analysed if g is None]
    times = qv.capture_times(tl.shots)
    out: List[CheckResult] = []
    if have_vision:
        geometry = {i: (g, grays.get(i)) for i, g in geoms.items()}
        out += [qv.check_sideways(tl.shots, vis, geometry),
                qv.check_repeats(tl.shots, {i: fv.vec for i, fv in vis.items()}, times)]
    else:
        out += [warned("sideways frames", "Apple Vision is not available on this machine: skipped"),
                warned("repeated moments", "Apple Vision is not available on this machine: skipped")]
    if missing:
        out.append(warned("frame sampling", f"no frame could be read for {len(missing)} shot(s): {', '.join(missing[:6])}"))
    out += colour_stage(master, tl, work, cmeas, {i: fv.vec for i, fv in vis.items()}, times, fits, have_vision)
    return out


def colour_stage(master: Path, tl: Timeline, work: Path, meas: Dict[int, "qc.FrameColour"], vecs: Dict[int, Optional[np.ndarray]],
                 times: Dict[str, Optional[datetime]], fits: Dict[int, Optional[int]], have_faces: bool) -> List[CheckResult]:
    """The five colour checks. ``meas``: colour numbers of each shot's mid-shot frame. ``fits``: fit width of each pillarboxed
    shot (its blurred fill is not measured). The two frames beside each hard cut inside one scene are grabbed here."""
    cuts = tl.cuts
    similarity: Dict[int, Optional[float]] = {}
    gap: Dict[int, Optional[float]] = {}
    for i, c in enumerate(cuts):
        a, b = tl.shots[c.before], tl.shots[c.after]
        d = qv.feature_distance(vecs.get(a.index), vecs.get(b.index))
        similarity[i] = d if np.isfinite(d) else None
        ta, tb = times.get(a.source_path), times.get(b.source_path)
        gap[i] = abs((ta - tb).total_seconds()) if ta and tb else None
    # a cut between two scenes is an intended change: only the cuts inside one scene need their two frames
    judged = [i for i in range(len(cuts)) if qc.same_scene(similarity[i], gap[i])]
    before = qv.grab_frames(master, [cuts[i].t - qc.CUT_OFFSET_SEC for i in judged], work / "cut_before", workers=WORKERS, png=True, prefix="b")
    after = qv.grab_frames(master, [cuts[i].t + qc.CUT_OFFSET_SEC for i in judged], work / "cut_after", workers=WORKERS, png=True, prefix="a")
    cut_meas: Dict[int, tuple] = {}
    for i, pb, pa in zip(judged, before, after):
        if pb is not None and pa is not None:
            try:
                cut_meas[i] = (qc.measure_frame(qc.load_rgb(pb), (), fits.get(cuts[i].before)), qc.measure_frame(qc.load_rgb(pa), (), fits.get(cuts[i].after)))
            except Exception as e:
                logger.warning("cut frames at %.1f s unreadable: %s", cuts[i].t, e)
    skin = qc.check_skin(tl.shots, meas) if have_faces else warned("colour: skin tones", "Apple Vision is not available on this machine: skipped")
    return [qc.check_clipped(tl.shots, meas), qc.check_crushed(tl.shots, meas, qv.expected_black_spans(tl)), skin,
            qc.check_white_balance(tl.shots, meas), qc.check_cuts(tl.shots, cut_meas, cuts, similarity, gap)]


def freeze_black_checks(master: Path, tl: Timeline) -> List[CheckResult]:
    freezes, blacks = qv.scan_freeze_black(master)
    return [qv.check_freeze(tl, freezes), qv.check_black(tl, blacks)]


# ================================================================== title-safe stage

def _coords(lat: float, lon: float) -> str:
    from src.geo.map_anim import MapAnimator
    return MapAnimator.format_coords(lat, lon)


def safe_area_check(master: Path, sb: NarrativeStoryboard, tl: Timeline, work: Path) -> CheckResult:
    """Check 7. Cards and lower-thirds are rendered by the same functions the assembler uses and their glyph box is
    measured; map text is read back from a frame of the master with OCR and matched to the strings the map should carry."""
    from src.render import titles, typography

    area = qv.SafeArea(sb.width, sb.height)
    k = typography.art_scale(sb.height)   # the renderer draws cards and lower-thirds at this scale (4K: 2); tolerances follow
    items, unread = [], []
    tmp = work / "safe"
    tmp.mkdir(parents=True, exist_ok=True)

    def add_png(label: str, png: Path, t: float) -> None:
        box = qv.text_bbox_png(png)
        if box is not None:
            items.append((label, tuple(float(v) for v in box), qv.PNG_TOL_PX * k, t))

    spans = {sp.kind: sp for sp in tl.spans_of("title", "end")}
    if sb.opening_card and "title" in spans:
        c = sb.opening_card
        add_png("title card", titles.render_title_card(c.get("kicker"), c.get("title", ""), c.get("subtitle"), tmp / "title.png", background="black", scale=k),
                spans["title"].start + 2.0)
    if sb.end_card and "end" in spans:
        c = sb.end_card
        sub = [c["subtitle"]] if c.get("subtitle") else []
        add_png("end card", titles.render_end_card(c.get("title", ""), sub, tmp / "end.png", kicker=c.get("kicker"), background="black", scale=k),
                spans["end"].start + 2.0)
    starts = {s.clip_id: s.start for s in tl.shots}
    for chap in sb.chapters:
        if chap.card_title and chap.clips and chap.map_scene is None:
            png = titles.render_lower_third(chap.card_kicker or "", chap.card_title, chap.card_subtitle, tmp / f"lt_{chap.chapter_id}.png", scale=k)
            add_png(f"lower third {chap.chapter_id}", png, starts.get(chap.clips[0].clip_id, 0.0) + 0.6)

    maps = {sp.label: sp for sp in tl.spans_of("map")}
    if vision.available() and maps:
        wanted = [(cid, sp, sp.start + 0.85 * (sp.end - sp.start)) for cid, sp in maps.items()]
        pngs = qv.grab_frames(master, [t for _, _, t in wanted], tmp / "maps", width=0, prefix="map", png=True, workers=4)
        chap_by_id = {c.chapter_id: c for c in sb.chapters}
        for (cid, sp, t), png in zip(wanted, pngs):
            spec = chap_by_id[cid].map_scene
            if png is None or spec is None:
                continue
            expected = [x for x in (spec.title, spec.pin_label, spec.kicker, spec.subtitle,
                                    _coords(spec.to_lat, spec.to_lon)) if x]
            try:
                boxes = vision.recognize_text(png)
            except Exception as e:
                unread.append((f"map text of {cid} ({e})", t))
                continue
            matched = qv.match_expected([b.text for b in boxes], expected)
            for text, idx in matched.items():
                if idx is None:
                    unread.append((text, t))
                else:
                    items.append((f"map {cid}: {text!r}", qv.text_box_px(boxes[idx], sb.width, sb.height), qv.OCR_TOL_PX * k, t))
    return qv.check_safe_text(items, area, unread=unread)


# ==================================================================== audio stage

def audio_checks(master: Path, tl: Timeline) -> List[CheckResult]:
    x = qa_audio.decode_audio(master)
    ls = qa_audio.LoudnessSeries.of(x)
    clicks = qa_audio.detect_clicks(x)
    return [qa_audio.check_clicks(clicks, x.shape[0] / qa_audio.SR, tl=tl),
            qa_audio.check_dialogue_overlap(tl),
            qa_audio.check_section_loudness(tl, ls),
            qa_audio.check_narration_level(tl, ls)]


# ===================================================================== driver

ORDER = ["sideways frames", "repeated moments", "frozen frames", "black frames", "colour: clipped highlights", "colour: crushed blacks",
         "colour: skin tones", "colour: white balance", "colour: jumps at cuts", "clicks", "dialogue over narration",
         "section loudness", "narration level", "title safe areas", "timeline match", "output tags", "hdr: graphics white", "hdr: clipped",
         "hdr: matches SDR"]


def run_qa(master, sb: NarrativeStoryboard, render: Optional[dict] = None, spec: Optional[dict] = None, manifest=None,
           say: Optional[Callable[[str], None]] = None, output: str = "sdr709", sdr_master=None) -> QAReport:
    """Run every check on ``master`` against its storyboard. The picture, audio, ffmpeg-scan and validator stages run
    in parallel; a stage that raises becomes a FAIL row instead of aborting the run.

    ``output`` is the master's output (``working.OUTPUTS``). The luminance-based checks (sideways and repeated shots, the colour
    checks, title-safe areas) and the sound checks are calibrated on and run against the SDR master. An HDR master is held to the
    validator with its own tags, the freeze and black scan, the timeline match and ``qa/hdr.py`` (tags, graphics white, clipped
    highlights, agreement with ``sdr_master``)."""
    t0 = time.time()
    master = Path(master)
    tl = build_timeline(sb)
    work = Path(tempfile.mkdtemp(prefix="qa_work_"))
    say = say or (lambda m: None)
    timings: Dict[str, float] = {}

    def stage(name: str, fn):
        def run():
            s = time.time()
            try:
                res = fn()
            except Exception as e:   # noqa: BLE001  the QA must report, not crash the render
                logger.exception("QA stage %s failed", name)
                res = [failed(f"{name} (could not run)", f"{type(e).__name__}: {e}")]
            timings[name] = time.time() - s
            return res
        return run

    from src.qa import hdr as qhdr
    from src.render import color, working   # color registers the outputs
    if working.OUTPUTS[output].hdr:
        stages = [
            ("freeze and black", lambda: freeze_black_checks(master, tl)),
            ("validator", lambda: validator_results(master, spec, None, (sb.width, sb.height), output)
             + [check_timeline_match(master, tl), qhdr.check_output_tags(master, output)]),
            ("hdr", lambda: qhdr.hdr_checks(master, tl, work, sdr_master)),
        ]
    else:
        stages = [
            ("picture", lambda: picture_checks(master, tl, work, manifest)),
            ("freeze and black", lambda: freeze_black_checks(master, tl)),
            ("audio", lambda: audio_checks(master, tl)),
            ("title safe", lambda: [safe_area_check(master, sb, tl, work)]),
            ("validator", lambda: validator_results(master, spec, None, (sb.width, sb.height))
             + [check_timeline_match(master, tl), qhdr.check_output_tags(master, output)]),
        ]
    results: List[CheckResult] = []
    try:
        with ThreadPoolExecutor(max_workers=len(stages)) as ex:
            futures = [ex.submit(stage(n, f)) for n, f in stages]
            for fut in futures:
                results += fut.result()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    rank = {n: i for i, n in enumerate(ORDER)}
    results.sort(key=lambda r: (rank.get(r.name, len(ORDER) + (0 if r.name.startswith("validator") else -1)), ))
    report = QAReport(str(master), results, time.time() - t0, timings)
    say(f"film QA: {report.status.value} ({report.counts['PASS']} pass, {report.counts['WARN']} warn, {report.counts['FAIL']} fail) in {report.seconds:.0f}s")
    return report


# ================================================================ files and the gate

def sibling(master: Path, suffix: str) -> Path:
    return master.with_suffix("").with_name(master.stem + suffix)


def load_storyboard(master: Path, storyboard: Optional[Path] = None) -> NarrativeStoryboard:
    p = Path(storyboard) if storyboard else sibling(master, ".storyboard.json")
    if not p.exists():
        raise FileNotFoundError(f"storyboard not found: {p} (the render writes it next to the master)")
    return NarrativeStoryboard.model_validate_json(p.read_text())


def load_render(master: Path) -> Optional[dict]:
    p = sibling(master, ".render.json")
    return json.loads(p.read_text()) if p.exists() else None


def load_spec(manifest) -> Optional[dict]:
    root = getattr(manifest, "root", None)
    if root and (Path(root) / "validation_spec.json").exists():
        return json.loads((Path(root) / "validation_spec.json").read_text())
    return None


def write_report(report: QAReport, master: Path, json_out: Optional[Path] = None) -> Path:
    p = Path(json_out) if json_out else sibling(Path(master), ".qa.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report.as_dict(), indent=1, default=str))
    return p


def qa_gate(master, sb: NarrativeStoryboard, render: Optional[dict], manifest, allow_fail: bool = False,
            say: Optional[Callable[[str], None]] = None, output: str = "sdr709") -> dict:
    """Run the QA at the end of a render and return the summary for render.json (see ``QAReport.summary``).
    ``blocked`` is true when a check FAILed and ``allow_fail`` is not set; the caller turns that into a non-zero exit.
    A QA that cannot run counts as a FAIL: an unchecked master is not a passed one."""
    say = say or (lambda m: None)
    try:
        sdr = Path(render["output"]) if output != "sdr709" and render and render.get("output") else None   # the SDR master the HDR one is compared with
        report = run_qa(master, sb, render=render, spec=load_spec(manifest), manifest=manifest, say=say, output=output, sdr_master=sdr)
    except (Exception, SystemExit) as e:   # noqa: BLE001  the vendored validator exits on an unreadable file
        logger.exception("film QA crashed")
        msg = f"{type(e).__name__}: {e}"
        say(f"film QA could not run: {msg}")
        return {"status": "FAIL", "counts": {"PASS": 0, "WARN": 0, "FAIL": 1}, "seconds": 0.0,
                "failed": [{"name": "film QA", "detail": f"could not run: {msg}", "timestamps": []}], "warnings": [],
                "blocked": not allow_fail, "allowed_fail": allow_fail}
    path = write_report(report, Path(master))
    summary = report.summary(str(path), allow_fail)
    for r in report.failed:
        say(f"QA FAIL {r.name}: {r.detail[:300]}")
    if summary["blocked"]:
        say("QA blocked this render: the master was written but failed QA. Fix the failures or render with --allow-qa-fail.")
    elif summary["allowed_fail"]:
        say("QA failed but --allow-qa-fail was given: the failure is recorded in render.json.")
    return summary
