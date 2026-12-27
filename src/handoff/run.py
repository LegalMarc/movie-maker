"""`movie-maker handoff`: a timeline and audio stems of a rendered film, for finishing it in Final Cut Pro or DaVinci Resolve.

Reads the storyboard and render report the render wrote beside the master (``<stem>.storyboard.json``,
``<stem>.render.json``), the narration WAVs the render cached, the score and the ambience cache. It renders no picture
and loads no model. Writes ``<out>/<stem>.handoff/``: ``<stem>.fcpxml``, ``<stem>.otio``, ``stems/*.wav``, ``README.txt``
and ``handoff.json``. The originals are referenced by absolute path, never copied.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from src.core import safety
from src.core.models import NarrativeStoryboard
from src.director import layout as L
from src.handoff import fcpxml, otio
from src.handoff import timeline as TLM
from src.handoff.timeline import StemRef, Timeline

logger = logging.getLogger(__name__)

FORMATS = ("fcpxml", "otio", "both")
STEM_ROLES = {"narration": "dialogue.narration", "dialogue": "dialogue.clip-sound", "music_ducked": "music.score",
              "music_raw": "music.score-raw", "ambience": "effects.ambience"}
MASTER_TARGET_LUFS = -16.0


class HandoffError(RuntimeError):
    """The hand-off cannot be built: a message for the user, not a traceback."""


class StoredNarration:
    """The synthesizer ``build_audio`` calls, answering with the narration WAV the render already cached."""

    def synthesize(self, segment, voice_sample_path=None) -> Path:
        p = segment.audio_file_path
        if not p or not Path(p).exists():
            raise HandoffError(f"the narration of {segment.chapter_id} is not in the cache ({p or 'no file recorded'}); "
                               "render the film once so its narration exists, then run the hand-off again")
        return Path(p)


@dataclass
class HandoffResult:
    out_dir: Path
    files: List[Path] = field(default_factory=list)
    timeline: Optional[Timeline] = None
    stems: Optional[dict] = None
    warnings: List[str] = field(default_factory=list)
    summary: dict = field(default_factory=dict)


def load_render(master: Path):
    """The storyboard and (when present) the render report beside a master."""
    master = Path(master)
    sb_path = master.with_suffix(".storyboard.json")
    if not sb_path.exists():
        raise HandoffError(f"{sb_path} not found: the hand-off is built from the storyboard the render wrote beside the master")
    sb = NarrativeStoryboard.model_validate_json(sb_path.read_text())
    rj = master.with_suffix(".render.json")
    return sb, (json.loads(rj.read_text()) if rj.exists() else None)


def find_score(render: Optional[dict], project_id: str, music_dir: Path, total_sec: float, given: Optional[Path] = None):
    """The score WAV of the render: the one given, the file the render report names, or the cue-sheet score of the project.
    Returns (path or None, how it was found)."""
    if given is not None:
        if not Path(given).exists():
            raise HandoffError(f"--score {given} does not exist")
        return Path(given), "given with --score"
    named = (((render or {}).get("provenance") or {}).get("score") or {}).get("file")
    if named and (Path(music_dir) / named).exists():
        return Path(music_dir) / named, "named in the render report"
    cue = Path(music_dir) / f"score_cues_{project_id}.wav"
    if project_id and cue.exists():
        return cue, "the project's cue-sheet score"
    return None, "no score found"


def _loudness(path: Path) -> dict:
    from src.audio.master import measure
    m = measure(path)
    return {"integrated_lufs": m["I"], "true_peak_dbfs": m["TP"], "lra": m["LRA"]}


def _rotation_check(manifest) -> Callable:
    """Whether the render ignores a rotated video's tag (it contradicts the picture, or the manifest pins it)."""
    from src.render import orientation

    def check(src: TLM.Source) -> bool:
        ov = (manifest.orientation_overrides.get(Path(src.path).name) if manifest is not None else None)
        try:
            return not orientation.resolve(src.path, ov).use_matrix
        except Exception as e:  # noqa: BLE001
            logger.debug("orientation of %s unknown: %s", src.path, e)
            return False
    return check


def build_stems(sb: NarrativeStoryboard, score: Optional[Path], stems_dir: Path, cache_dir: Path, say=print) -> dict:
    """Run the audio build with a stems directory (the render's own mixer) and measure what came out.

    Returns the stems report with each stem's loudness, the null test against the pre-master mix and the master gain that
    would bring the sum to -16 LUFS."""
    from src.audio import stems as ST
    from src.audio.build import build_audio

    segs, trans, starts_list, total = L.layout(sb)
    starts = {s.path: t for s, t in zip(segs, starts_list)}
    work = Path(tempfile.mkdtemp(prefix="handoff_", dir=str(_ensure(Path(cache_dir) / "handoff"))))
    try:
        say(f"mixing with stems (narration from the cache, {'score ' + score.name if score else 'no score'}) ...")
        mix_path, report = build_audio(sb, starts, total, StoredNarration(), None, work, score, Path(cache_dir),
                                       stems_dir=stems_dir, with_master=False)
        info = ST.read_stems(stems_dir) or {}
        say("measuring the stems ...")
        for name, entry in info.get("stems", {}).items():
            entry["loudness"] = _loudness(Path(stems_dir) / entry["file"])
        mix_loud = _loudness(mix_path)
        info["mix"] = {"loudness": mix_loud, "gain_to_master_target_db": round(MASTER_TARGET_LUFS - mix_loud["integrated_lufs"], 2),
                       "master_target_lufs": MASTER_TARGET_LUFS}
        info["null_test"] = ST.sum_residual(stems_dir, mix_path)
        info["audio_report"] = {k: report.get(k) for k in ("clip_audio", "dialogue_features")}
        (Path(stems_dir) / ST.STEMS_JSON).write_text(json.dumps(info, indent=1))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return info


def _ensure(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def stem_refs(stems_dir: Path, info: Optional[dict]) -> List[StemRef]:
    refs: List[StemRef] = []
    if not info:
        return refs
    from src.audio.stems import STEM_NAMES
    for name in STEM_NAMES:
        e = info.get("stems", {}).get(name)
        if e and (Path(stems_dir) / e["file"]).exists():
            refs.append(StemRef(name, str((Path(stems_dir) / e["file"]).absolute()), e.get("description", ""),
                                enabled=name != "music_raw", role=STEM_ROLES.get(name, "")))
    return refs


def build_handoff(
    manifest,
    master: Path,
    out_root: Path,
    *,
    fmt: str = "both",
    stems: bool = True,
    score: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    music_dir: Optional[Path] = None,
    say: Callable[[str], None] = print,
    probe: TLM.Probe = TLM.probe_source,
    narration_check: bool = True,
) -> HandoffResult:
    from src.core import config as C

    if fmt not in FORMATS:
        raise HandoffError(f"--format must be one of {', '.join(FORMATS)}")
    cache_dir = Path(cache_dir or C.CACHE_DIR)
    music_dir = Path(music_dir or C.MUSIC_DIR)
    master = Path(master)
    sb, render = load_render(master)
    out_dir = safety.assert_not_in_media(Path(out_root) / f"{master.stem}.handoff")
    out_dir.mkdir(parents=True, exist_ok=True)
    res = HandoffResult(out_dir)
    stem_dir = out_dir / "stems"

    # --- stems
    info: Optional[dict] = None
    score_how = ""
    if stems:
        total = L.layout(sb)[3]
        score_path, score_how = find_score(render, getattr(manifest, "project_id", "") or "", music_dir, total, score)
        if score_path is None:
            res.warnings.append("no score file was found (use --score FILE): the music stems are silent")
        info = build_stems(sb, score_path, stem_dir, cache_dir, say)
        info["score"] = {"file": str(score_path) if score_path else None, "found": score_how}
        (stem_dir / "stems.json").write_text(json.dumps(info, indent=1))
    else:
        from src.audio.stems import read_stems
        info = read_stems(stem_dir)
        if info is None:
            res.warnings.append("--no-stems and no stems folder here: the timelines have no audio lanes")
    refs = stem_refs(stem_dir, info)

    # --- timeline
    from src.render.assembler import VideoAssembler
    asm = VideoAssembler(cache_dir, out_dir, manifest=manifest, width=sb.width, height=sb.height, fps=sb.fps)
    tl = TLM.build_timeline(sb, probe=probe, card_path=lambda kind, card, sec: asm.card_path(kind, card, sec).resolve(),
                            map_path=lambda scene: asm.map_animator.scene_path(scene).resolve(),
                            rotation_check=_rotation_check(manifest) if probe is TLM.probe_source else None)
    tl.stems = refs
    res.timeline = tl
    res.stems = info
    res.warnings.extend(tl.warnings)
    if fmt in ("fcpxml", "both"):
        res.files.append(fcpxml.write(tl, out_dir / f"{master.stem}.fcpxml"))
    if fmt in ("otio", "both"):
        res.files.append(otio.write(tl, out_dir / f"{master.stem}.otio"))
    if refs:
        res.files.extend(Path(r.path) for r in refs)

    res.summary = summarize(tl, info, render, master)
    (out_dir / "handoff.json").write_text(json.dumps({**res.summary, "warnings": res.warnings}, indent=1, default=str))
    (out_dir / "README.txt").write_text(readme(tl, res, info, render, master, fmt), encoding="utf-8")
    res.files.extend([out_dir / "README.txt", out_dir / "handoff.json"])
    return res


# --------------------------------------------------------------------------------------------
# report and README
# --------------------------------------------------------------------------------------------

def media_folder(tl: Timeline) -> str:
    paths = [it.source.path for it in tl.items if it.clip is not None and it.source is not None]
    return os.path.commonpath([os.path.dirname(p) for p in paths]) if paths else ""


def summarize(tl: Timeline, stems: Optional[dict], render: Optional[dict], master: Path) -> dict:
    shots = [it for it in tl.items if it.clip is not None]
    return {
        "film": tl.name, "master": str(master), "frame_rate": tl.fps, "width": tl.width, "height": tl.height,
        "total_frames": tl.total_f, "total_seconds": round(tl.total_f / tl.fps, 3),
        "media_folder": media_folder(tl),
        "items": len(tl.items), "shots": len(shots),
        "video_shots": sum(1 for i in shots if not i.still), "still_shots": sum(1 for i in shots if i.still),
        "retimed_shots": sum(1 for i in shots if i.retimed),
        "ken_burns_with_rectangles": sum(1 for i in shots if i.kb), "ken_burns_without": sum(1 for i in shots if i.still and not i.kb and i.clip.motion_effect.value != "static"),
        "dissolves": sum(1 for j in tl.joins if j.kind == "dissolve"), "dips": sum(1 for j in tl.joins if j.kind == "dip_black"),
        "cards": sum(1 for i in tl.items if i.kind in ("title", "end")), "maps": sum(1 for i in tl.items if i.kind == "map"),
        "gaps": sum(1 for i in tl.items if i.is_gap), "markers": len(tl.markers), "chapters": sum(1 for m in tl.markers if m.kind == "chapter"),
        "rotated_video_shots": sum(1 for i in shots if not i.still and i.source is not None and i.source.rotation),
        "non_16_9_video_shots": sum(1 for i in shots if not i.still and i.source is not None and i.source.width and i.source.height
                                    and abs(i.source.width / i.source.height - 16 / 9) >= 0.02),
        "rotation_ignored": [it.name for it in shots if it.source is not None and it.source.rotation_ignored],
        "hlg_shots": sum(1 for i in shots if i.source is not None and i.source.hlg),
        "missing_originals": sorted({it.source.path for it in tl.items if it.source is not None and not it.source.exists}),
        "stems": stems,
        "master_measured": (render or {}).get("master"),
    }


def _stem_table(info: dict) -> List[str]:
    gain = info.get("gain_db", 0.0)
    rows = [f"    {'file':<18} {'as written':>11} {'at mix level':>13}   peak (as written)"]
    for name, e in info.get("stems", {}).items():
        i = e.get("loudness", {}).get("integrated_lufs")
        ok = i is not None and i > -200
        rows.append(f"    {e['file']:<18} {('%.1f LUFS' % i) if ok else 'silent':>11} {('%.1f LUFS' % (i - gain)) if ok else '':>13}   {e.get('peak_dbfs', 0):>6.1f} dBFS")
    return rows


def readme(tl: Timeline, res: HandoffResult, info: Optional[dict], render: Optional[dict], master: Path, fmt: str) -> str:
    s = res.summary
    stem = master.stem
    L_ = []
    add = L_.append
    add(f"Hand-off of {tl.name!r} ({stem})")
    add("=" * 60)
    add("")
    add(f"Picture: {tl.width}x{tl.height}, {tl.fps} fps, {s['total_frames']} frames ({s['total_seconds']:.3f} s), {s['shots']} shots "
        f"({s['video_shots']} video, {s['still_shots']} stills).")
    add("")
    add("Files")
    if fmt in ("fcpxml", "both"):
        add(f"  {stem}.fcpxml")
        add("      Final Cut Pro and DaVinci Resolve (FCPXML 1.10). Final Cut: File > Import > XML. Resolve: File > Import > Timeline.")
    if fmt in ("otio", "both"):
        add(f"  {stem}.otio")
        add("      OpenTimelineIO JSON, the same timeline. For Resolve (File > Import > Timeline), Premiere or scripts.")
    if info:
        add("  stems/")
        add("      Audio stems: 48 kHz 24-bit WAV, each the full film length and starting at film time zero. Loudness is")
        add("      integrated LUFS (EBU R128), as written to disk and at the level of the mix.")
        add("\n".join(_stem_table(info)))
        add("      stems/stems.json has the same numbers as data.")
    add("  handoff.json")
    add("      Counts, loudness and warnings as data.")
    add("")
    add("Media")
    add(f"  Every shot points at the ORIGINAL file by absolute path: {s['media_folder'] or '(none)'}")
    add("  Nothing was copied. If you move or rename that folder, relink the media in your editing program.")
    add("  The title card, end card and map clips are renders from the movie-maker cache (data/cache); they are")
    add("  referenced the same way. The cache cleaner (`movie-maker clean`) removes old render files, so copy them")
    add("  somewhere safe if you plan to keep the timeline for a long time.")
    add("  The stems are referenced where they sit in stems/. If you move this folder, run `movie-maker handoff --no-stems --out <the folder")
    add("  that now holds it>` with the same --project and --master: it rewrites the timelines in seconds and keeps the stems.")
    add("")
    add("What is in the timeline")
    add(f"  - {s['shots']} shots in film order on the primary storyline, each with its source in point and duration;")
    add("    video shots play their own picture only: the FCPXML switches their camera sound off (it is in the dialogue stem,")
    add("    where the mix used it). If your program still plays it under the picture, mute those clips.")
    add(f"  - {s['retimed_shots']} slow-motion shots as retimes (FCPXML timeMap, OTIO LinearTimeWarp).")
    add(f"  - {s['dissolves']} cross dissolves, and {s['dips']} places where the render dips through black. Those are written as")
    add("    cross dissolves too (a marker names each one); use a dip to color there to match the render.")
    add("    All transitions are centred on the cut; the clips on either side were shortened by half the overlap, so the")
    add("    total is the render's total to the frame.")
    add(f"  - {s['cards']} title/end cards and {s['maps']} map clips as references to the rendered clips" + (f" ({s['gaps']} are gaps, see warnings)." if s["gaps"] else "."))
    add(f"  - {s['chapters']} chapter markers, plus markers for the cold open, reprise, dips, featured dialogue and the final fade.")
    add("  - Still images with their duration. Ken Burns: see 'Things to redo'.")
    add("")
    if info:
        add("Audio stems")
        add("  Sum narration + dialogue + music_ducked + ambience at unity gain and you have the mix before mastering.")
        nt = info.get("null_test", {})
        if nt:
            add(f"  Null test of that sum against the pre-master mix: residual {nt['residual_rms_dbfs']:.1f} dBFS RMS "
                f"(peak {nt['residual_peak_dbfs']:.1f} dBFS), the rounding of the 24-bit files.")
        if info.get("gain_db"):
            add(f"  The stems were all lowered by {abs(info['gain_db']):.2f} dB so none clips; raise them by that to match the mix.")
        mix = info.get("mix")
        if mix:
            add(f"  That sum measures {mix['loudness']['integrated_lufs']:.1f} LUFS. The master adds one linear gain "
                f"(+{mix['gain_to_master_target_db']:.2f} dB) to reach {mix['master_target_lufs']:.0f} LUFS and then limits true peaks to -1 dBTP.")
        add("  music_raw is the score at its mix level with no ducking: use it instead of music_ducked if you duck the music yourself.")
        add("  In the timelines music_raw is on a lane of its own and switched off.")
        add("")
    add("Things to redo (the render did them and a timeline file cannot carry them)")
    add("  - Colour. The film is graded with the manifest look (a LUT) and a finishing pass. The timeline has no grade, and iPhone HLG HDR")
    add(f"    clips ({s['hlg_shots']} of them) are converted to Rec. 709 in the render. In Final Cut use a Rec. 709 project and its HDR tone")
    add("    mapping; in Resolve set the timeline to Rec. 709 and tone-map the HLG clips.")
    add("  - Ken Burns on stills. The render solves a zoom or pan from face and saliency analysis and eases it. The FCPXML carries")
    add(f"    that move as a Final Cut crop 'pan' rectangle pair on {s['ken_burns_with_rectangles']} stills (the exact rectangles are also in the clip note")
    add("    and in the OTIO metadata). Resolve ignores it. Stills with no analysis in the cache"
        + (f" ({s['ken_burns_without']} here)" if s["ken_burns_without"] else "") + " have no rectangles; redo those by eye.")
    add("  - Chapter lower thirds. The map clips carry the chapter titles in this film, so there are none to redo." if not any(m.name.startswith("Lower third") for m in tl.markers)
        else "  - Chapter lower thirds. Markers named 'Lower third' give the text and time; recreate them with your own title.")
    add("  - Portrait and other non-16:9 videos. The render fits them over a blurred copy of themselves. The timeline shows them fitted on black.")
    add("  - Dips to black (above) and the 2 second fade to black at the end of the film.")
    if s["rotation_ignored"]:
        add("  - Clips whose camera rotation tag the render ignores (the picture is upright as coded; an editor honours the tag, so rotate these back):")
        for n in s["rotation_ignored"]:
            add(f"      {n}")
    add("  - Caption files (<stem>.srt / .vtt from `movie-maker captions`) are separate and not part of this folder.")
    add("")
    if res.warnings:
        add("Warnings")
        for w in res.warnings:
            add(f"  - {w}")
        add("")
    add("Regenerate: movie-maker handoff --project <project> --master <master.mp4> [--format fcpxml|otio|both] [--no-stems]")
    return "\n".join(L_) + "\n"
