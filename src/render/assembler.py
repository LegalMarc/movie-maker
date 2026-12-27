"""
Deterministic assembly and rendering of the Director's Cut.

Every derived artifact (shot clips, cards, maps, the picture timeline, ambience beds, the score)
is cached under a content hash that covers its source file (path, size, mtime), its settings and
a fingerprint of the colour look and the framing solver, so a grade or solver change re-renders
exactly what it affects (D13).

Video:     each source file is decoded, rotated and graded once into a ProRes mezzanine of the ranges its shots use
           (``render.mezzanine``, ``data/cache/mezz``); trims, retimes, the 30 fps conversion and the portrait fill are
           cut from it.
Picture:   shots -> graded 30 fps ProRes 422 intermediates at the film's frame size (1920x1080, or 3840x2160 for a 4K film, O3) (10-bit 4:2:2 ``.mov``, see
           ``render.intermediate``) -> join groups, split at hard cuts and cached per group (``render.joins``): each
           group holds its cuts, dissolves and dips (from ``layout``), the finishing look and the chapter
           lower-thirds that land in it -> the groups are stream-copied together into one delivery encode (H.264
           High crf 18, BT.709 tags, +faststart). That encode is the only lossy step after the shots.
Sound:     narration, ambience beds, native clip audio, breathing windows and the score are mixed with
           explicit gain automation (``audio.mix``), mastered to -16 LUFS with a true-peak limiter
           (``audio.master``) and muxed as 48 kHz AAC 320 kbps.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import logging
import math
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from src.core.manifest import ProjectManifest
from src.core import codeid, safety
from src.core.models import Chapter, MediaType, NarrativeStoryboard, TimelineClip
from src.director import layout as L
from src.geo.map_anim import MapAnimator
from src.ingest import raw
from src.render import (cachelease, camera_match, color, correction as corrlib, correction_measure, diskbudget, framing, intermediate, joins,
                        mezzanine, mood as moodlib, titles, typography, working)
from src.render.checkpoint import current_checkpoint
from src.render.transitions import Segment, compute_layout

logger = logging.getLogger(__name__)

RENDER_VERSION = 4  # bump when the assembler's own rendering changes (4: ProRes intermediates)
LOWER_THIRD_DELAY_SEC = 0.6
STILL_MAX_SIDE = 3840       # 1080p film: the Ken Burns renderer never needs more than about 4K of a still
STILL_SIDE_PER_WIDTH = 1.5  # a bigger frame needs more source pixels: a zoom of 1.22 on a full-width crop still has the frame's width


def still_max_side(width: int) -> int:
    """Long side, in pixels, a still is graded at: ``STILL_MAX_SIDE`` for a 1080p film, 1.5 times the frame width above it
    (5760 for a 3840 wide film, so the tightest Ken Burns crop of a landscape still still has 4K of source pixels)."""
    return max(STILL_MAX_SIDE, int(round(STILL_SIDE_PER_WIDTH * width)))
FINAL_CRF = 18
HDR_CRF = 19                      # libx265 10-bit: about the look of the SDR master's x264 CRF 18 at a lower rate
HDR_PRESET = "medium"
HDR_MAXRATE_1080_KBPS = 22000     # the HDR master's ceiling at 1080p (HEVC at the SDR master's quality); scaled by pixel count above it
FINAL_MAXRATE_1080_KBPS = 14000   # the delivery encode's ceiling at 1080p; a bigger frame gets it scaled by its pixel count
COLD_OPEN_POP_DB = 5.0      # native sound of cold-open clips sits a little above the chapter level


def hdr_master_args(width: int, height: int, fps: int) -> List[str]:
    """Video encoder arguments of an HDR master (picture only): HEVC Main10 by libx265, 10-bit 4:2:0, tagged BT.2020 / HLG / BT.2020nc
    limited range in the stream (VUI) and the container (``hvc1``), with the alternative-transfer-characteristics SEI that BT.2100
    asks of an HLG stream (a decoder that does not know HLG still sees ARIB STD-B67 there). HLG has no static metadata (no MaxCLL or
    mastering display: those are PQ's)."""
    from src.render import hdr

    rate = int(round(HDR_MAXRATE_1080_KBPS * max(1.0, width * height / (1920 * 1080))))
    return hdr.hevc_args(HDR_CRF, HDR_PRESET, rate, fps)


def final_maxrate_kbps(width: int, height: int) -> int:
    """VBV ceiling of the delivery encode: 14 Mbps at 1080p (unchanged), the same bits per pixel above it (56 Mbps at 2160p,
    which keeps the master's CRF 18 look; the CRF decides the rate, the ceiling only catches the busiest shots)."""
    return int(round(FINAL_MAXRATE_1080_KBPS * max(1.0, width * height / (1920 * 1080))))


def _stat_key(path: Path) -> str:
    st = Path(path).stat()
    return f"{Path(path).resolve()}|{st.st_size}|{int(st.st_mtime)}"


def _hash(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode())
        h.update(b"\x1f")
    return h.hexdigest()[:16]


def _run(cmd: List[str]) -> None:
    r = safety.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd[:8])} ...\n{r.stderr[-1500:]}")


@lru_cache(maxsize=512)
def _geometry_cached(path: str, size: int, mtime: int, override: Optional[str]):
    from src.render import orientation

    return orientation.resolve(path, override)


def geometry(path: Path, override: Optional[str] = None):
    """``orientation.resolve`` once per file, mtime and override (it decodes frames when the file has a rotation, and the key,
    the mezzanine and the shot all ask)."""
    p = Path(path)
    st = p.stat()
    return _geometry_cached(str(p.resolve()), st.st_size, int(st.st_mtime), override)


def hdr_map_name(src: Path, width: int, height: int, fps: int, codec: intermediate.Codec) -> str:
    """File name of the HDR intermediate of the SDR map clip ``src`` (in the shots folder): the clip's own name, which is content
    addressed, the frame size and the codec. ``core.cleanup`` names the ones the newest storyboard uses with it."""
    return f"maphdr_{Path(src).stem}_{_hash(RENDER_VERSION, Path(src).name, width, height, fps, codec.id)}{codec.suffix}"


def _mezz_grade_signature(hlg: bool, size: Tuple[int, int], look: str, mood=None, correction=None,
                          output: str = color.DEFAULT_OUTPUT) -> str:
    """The grade a mezzanine of this frame size gets (the shot's correction, C1, then the look and the chapter mood, C4), as
    text without the LUT folders (``color.grade_signature``). The input table, the lattice (which carries a mood and the output)
    and the shot's shaper are named by their fingerprints, so mooded, corrected and plain mezzanines, and the mezzanines of two
    outputs, are separate families."""
    grade = color.video_grade_filter(hlg, size=size, look=look, pix_fmt=mezzanine.codec(0, output).pix_fmt, mood=mood, correction=correction,
                                     build_files=False, output=output)
    return color.grade_signature(grade)


def probe_video(path: Path, override: Optional[str] = None) -> Dict:
    """Display (orientation-resolved) width and height and HLG flag of a video; see render.orientation."""
    g = geometry(path, override)
    w, h = g.display_size
    return {"width": w, "height": h, "hlg": color.is_hlg(path), "rotation": g.effective_rotation, "geometry": g}


class VideoAssembler:
    """Renders a storyboard to the final MP4."""

    def __init__(self, cache_dir: Path, output_dir: Path, manifest: Optional[ProjectManifest] = None,
                 width: int = 1920, height: int = 1080, fps: int = 30, policy: L.LayoutPolicy = L.DEFAULT_POLICY,
                 jobs: int = 3, fallbacks=None, map_reference: Optional[Tuple[int, int]] = None, output: str = color.DEFAULT_OUTPUT,
                 cache_mode: str = "full", disk_guard: Optional[diskbudget.Guard] = None):
        """``map_reference``: draw the animated maps at this size and scale them to ``width`` x ``height`` (the chapter preview
        renders at 540p; the map type, pin and route are laid out for 1080p and read wrong when drawn on a smaller canvas).
        ``output``: the master this assembler renders for (``working.OUTPUTS``): ``sdr709``, or an HDR output such as ``hlg2020``,
        whose shots, mezzanines, cards, maps, lower-thirds and groups are separate cached files with separate keys.
        ``cache_mode`` (``full``, ``lean`` or ``auto``, see ``render.diskbudget``): ``lean`` renders the picture a window of groups at a
        time and removes the shots and mezzanines of a finished window, so only the join groups stay on disk. ``disk_guard`` makes
        ``render_picture`` check the free space before it renders anything (the film render sets it, the preview does not)."""
        self.cache_dir = safety.assert_not_in_media(Path(cache_dir))
        self.output_dir = safety.assert_not_in_media(Path(output_dir))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.manifest = manifest
        self.width, self.height, self.fps = width, height, fps
        self.policy = policy
        self.jobs = jobs
        self.look = manifest.look if manifest else color.DEFAULT_LOOK
        self.clip_dir = self.cache_dir / "shots"
        self.correction_cache = self.cache_dir      # shot measurements live in <this>/correction/
        self.clip_dir.mkdir(parents=True, exist_ok=True)
        self.mezz_dir = self.cache_dir / mezzanine.SUBDIR     # P6: graded copies of the used source ranges, made on first use
        self._mezz_lock = threading.Lock()
        self._mezz_file_locks: Dict[str, threading.Lock] = {}
        self.map_reference = tuple(map_reference) if map_reference and tuple(map_reference) != (width, height) else None
        mw, mh = self.map_reference or (width, height)
        self.map_animator = MapAnimator(self.cache_dir, mw, mh, fps, settings=manifest.map if manifest else None,
                                        fallbacks=fallbacks)
        if output not in working.OUTPUTS:
            raise ValueError(f"unknown output {output!r}; available: {', '.join(working.OUTPUTS)}")
        self.output = output
        self.cache_mode = diskbudget.resolve_mode(cache_mode, height)
        self.lean = self.cache_mode == "lean"
        self.disk_guard = disk_guard
        self._written: Set[Path] = set()          # the shot and mezzanine files THIS assembler wrote in this run: the only ones a lean render may remove
        self._written_lock = threading.Lock()
        self.hdr = working.OUTPUTS[output].hdr
        self._look_fp = color.output_fingerprint(self.look, output)    # the SDR output's is the look fingerprint, as before
        self.metadata_mux_error: Optional[str] = None   # set by final_encode when chapters and tags could not be muxed
        self._frame_fp = framing.solver_fingerprint()
        self._clip_moods: Dict[str, moodlib.MoodParams] = {}   # clip id -> its chapter's mood; see bind_moods
        self._clip_corrections: Dict[str, corrlib.Correction] = {}   # clip id -> its correction (C1 with the camera match, C2); see bind_corrections
        self.match_report: Optional[camera_match.Report] = None       # what the camera match decided (None when it did not run)

    # ------------------------------------------------------------------ output (O2)
    @property
    def _fill_format(self) -> str:
        """Pixel format the portrait blurred fill works in: 8-bit for the SDR master (as always), 10-bit for an HDR one (an HLG
        picture at 8 bits bands)."""
        return "yuv420p10le" if self.hdr else "yuv420p"

    def _portrait_fill(self, w: int, h: int, in_label: str, out_label: str) -> str:
        fill = framing.portrait_video_fill_filter_10bit if self.hdr else framing.portrait_video_fill_filter
        return fill(w, h, in_label, out_label)

    # ------------------------------------------------------------------ shots
    def bind_moods(self, sb: NarrativeStoryboard) -> None:
        """Tell the assembler which shots belong to a chapter with a mood (C4), from the manifest's chapter moods. Called
        by ``render_segments``; call it before ``clip_key`` or ``render_clip`` when using those directly. Without a mood
        nothing changes: the key and the grade are the ones from before moods existed."""
        self._clip_moods = moodlib.clip_moods(sb, self.manifest)

    def mood_for(self, clip: TimelineClip) -> Optional[moodlib.MoodParams]:
        return self._clip_moods.get(clip.clip_id)

    def manual_grades(self) -> Dict[str, corrlib.Grade]:
        """The shots' manual grades from the review decisions (``assets.<id>.grade``), by asset id. Empty without a project."""
        root = getattr(self.manifest, "root", None)
        if root is None:
            return {}
        try:
            from src.editorial.overrides import load_overrides
            return {aid: corrlib.Grade.model_validate(g) for aid, g in load_overrides(root).grades().items()}
        except Exception as e:  # noqa: BLE001  unreadable decisions never block a render
            logger.warning("manual grades not read: %s", e)
            return {}

    def bind_corrections(self, sb: NarrativeStoryboard, measure: bool = True, only: Optional[Set[str]] = None) -> Set[str]:
        """Work out each shot's correction (C1): measure it (cached per source and range under ``<cache>/correction/``), then
        combine it with the project's ``correction:`` setting, the chapter's mood and the shot's manual grade. Call after
        ``bind_moods`` and before ``clip_key`` or ``render_clip``. With automatic correction off and no manual grade nothing
        is measured and every key is the one from before corrections existed. Returns the ids of shots whose measurement
        is missing (only when ``measure`` is false). ``only``: clip ids to bind (a preview renders a few shots of a storyboard).
        The camera match (C2, ``camera_match.py``) is multiplied into the shots of the other phone on top of C1; it needs the
        other shots of the film as partners, so it looks at the whole storyboard whatever ``only`` says."""
        spec = corrlib.settings(self.manifest)
        grades = self.manual_grades()
        clips = [c for c in L.all_clips(sb) if only is None or c.clip_id in only]
        self.match_report = None
        if not clips or not ((spec.enabled and spec.strength > 0.0) or grades):
            self._clip_corrections = {}
            return set()
        self._clip_corrections, missing, self.match_report = camera_match.resolve_storyboard(
            sb, self.manifest, getattr(self.manifest, "root", None), spec, grades, set(self._clip_moods), self.look, Path(self.correction_cache),
            self._probe_for_correction, self._load_still, jobs=self.jobs, measure=measure, only=only)
        if self._clip_corrections:
            logger.info("correction: %d of %d shots corrected", len(self._clip_corrections), len(clips))
        return missing

    def _probe_for_correction(self, src: Path) -> Dict:
        override = self.manifest.orientation_overrides.get(Path(src).name) if self.manifest else None
        return probe_video(Path(src), override)

    def correction_for(self, clip: TimelineClip) -> Optional[corrlib.Correction]:
        return self._clip_corrections.get(clip.clip_id)

    def clip_key(self, clip: TimelineClip) -> str:
        src = Path(clip.source_path)
        if clip.media_type == MediaType.VIDEO:
            if mezzanine.enabled():
                # P6: the shot is cut from a cached graded copy of the source. The key names how that copy is graded, never
                # which mezzanine file (or range) it was cut from, so extending a range leaves the shots alone; the "video-mezz"
                # tag keeps these files apart from direct-path shots.
                out = getattr(self, "output", color.DEFAULT_OUTPUT)   # (a stand-in ``self``, see core.cleanup, may lack it)
                parts = ("video-mezz", mezzanine.VERSION, mezzanine.codec_id(self.height, out), _stat_key(src), f"{clip.source_in_sec:.3f}",
                         f"{clip.duration_sec:.4f}")
                try:
                    parts += (_mezz_grade_signature(mezzanine.facts(src).hlg, (self.width, self.height), self.look,
                                                    getattr(self, "_clip_moods", {}).get(clip.clip_id),
                                                    getattr(self, "_clip_corrections", {}).get(clip.clip_id), out),)
                except Exception:  # unreadable source: the render itself will report it
                    pass
            else:
                parts = ("video", _stat_key(src), f"{clip.source_in_sec:.3f}", f"{clip.duration_sec:.4f}")
            if abs(clip.speed - 1.0) > 1e-6:
                parts += ("speed", f"{clip.speed:.4f}")
            from src.render import orientation
            ov = self.manifest.orientation_overrides.get(src.name) if self.manifest else None
            try:
                if ov is not None or orientation.probe(src)[2]:
                    g = geometry(src, ov)
                    parts += ("rot", g.effective_rotation, g.use_matrix)
            except Exception:  # unreadable source: the render itself will report it
                pass
        else:
            parts = ("still", _stat_key(src), f"{clip.duration_sec:.4f}", clip.motion_effect.value, clip.motion_pace, self._frame_fp)
            if raw.is_raw(src):  # the developer, its settings and the OS RAW decoder shape the pixels
                parts += ("raw", raw.cache_signature(src))
        # the intermediate codec (encoder, profile, pixel format) is in the key: H.264 and ProRes files, or two ProRes
        # encoders, never mix. It is a module function so ``core.cleanup`` can compute keys with a stand-in ``self``.
        mood = getattr(self, "_clip_moods", {}).get(clip.clip_id)   # (a stand-in ``self``, see core.cleanup, may lack the method)
        if mood is not None:   # only a shot of a chapter with a mood carries it, so only that chapter's keys move
            parts += ("mood", moodlib.fingerprint(mood))
        # only a shot with a correction carries it, so with corrections off every key is what it was before they existed
        # (the output's view of the correction: an HDR master's key carries the gains but not the SDR master's tone curve, C6)
        parts += corrlib.key_part(getattr(self, "_clip_corrections", {}).get(clip.clip_id), getattr(self, "output", color.DEFAULT_OUTPUT))
        return _hash(RENDER_VERSION, *parts, self.width, self.height, self.fps, self._look_fp,
                     intermediate.codec_id(self.height, getattr(self, "output", color.DEFAULT_OUTPUT)))

    def _shot_cached(self, clip: TimelineClip, missing_is_cached: bool = False) -> bool:
        """Is the shot file in the cache. ``missing_is_cached`` answers True when the key cannot be computed (unreadable source),
        so the caller leaves that shot to its own render, which reports the real error."""
        try:
            out = self.clip_dir / f"{clip.clip_id}_{self.clip_key(clip)}{intermediate.SUFFIX}"
        except OSError:
            return missing_is_cached
        return out.exists() and out.stat().st_size > 1000

    def _note_written(self, path: Path) -> None:
        with self._written_lock:
            self._written.add(Path(path))

    def shot_path(self, clip: TimelineClip) -> Path:
        """Where the shot's intermediate is (or will be) in the cache: named by the clip and its key, so it can be known without rendering it."""
        return self.clip_dir / f"{clip.clip_id}_{self.clip_key(clip)}{intermediate.SUFFIX}"

    def render_clip(self, clip: TimelineClip) -> Path:
        out = self.shot_path(clip)
        if out.exists() and out.stat().st_size > 1000:
            return out
        tmp = out.with_suffix(".part" + intermediate.SUFFIX)
        if clip.media_type == MediaType.VIDEO:
            self._render_video(clip, tmp)
        else:
            self._render_still(clip, tmp)
        tmp.replace(out)
        self._note_written(out)
        return out

    # --------------------------------------------------------------- mezzanines (P6)
    def mezz_plan(self, clip: TimelineClip) -> Tuple[str, Tuple[int, int], mezzanine.Range, Dict]:
        """(family key, mezzanine frame size, source range the shot reads, probe info) of a video shot. Works on a stand-in
        ``self`` that has ``manifest``, ``width``, ``height`` and ``look`` (``core.cleanup`` uses it)."""
        src = Path(clip.source_path)
        override = self.manifest.orientation_overrides.get(src.name) if self.manifest else None
        info = probe_video(src, override)
        W, H = self.width, self.height
        fit16x9 = abs(info["width"] / info["height"] - W / H) < 0.02
        size = (W, H) if fit16x9 else framing.portrait_fit_size(info["width"], info["height"], W, H)
        facts = mezzanine.facts(src)
        mood = getattr(self, "_clip_moods", {}).get(clip.clip_id)   # C4: the mood is graded into the mezzanine too
        corr = getattr(self, "_clip_corrections", {}).get(clip.clip_id)   # C1: so is the shot's correction, ahead of the look
        out = getattr(self, "output", color.DEFAULT_OUTPUT)
        sig = _mezz_grade_signature(info["hlg"], size, self.look, mood, corr, out)
        info = {**info, "mood": mood, "correction": corr}
        rot = info["geometry"]
        family = mezzanine.family_key(stat_key=_stat_key(src), rotation=rot.effective_rotation, use_matrix=rot.use_matrix, size=size,
                                      hlg=info["hlg"], grade_sig=sig,
                                      codec_id_=None if out == color.DEFAULT_OUTPUT else mezzanine.codec_id(self.height, out))
        need = mezzanine.clip_need(clip.source_in_sec, clip.duration_sec, clip.speed, facts.duration)
        if need[0] >= int(facts.duration * 1000):
            raise ValueError(f"shot {clip.clip_id} starts at {clip.source_in_sec:.2f}s, after the end of {src.name} ({facts.duration:.2f}s)")
        return family, size, need, info

    def _file_lock(self, name: str) -> threading.Lock:
        with self._mezz_lock:
            return self._mezz_file_locks.setdefault(name, threading.Lock())

    def ensure_mezzanines(self, clips: List[TimelineClip]) -> List[Path]:
        """Make every mezzanine the shots of ``clips`` need and do not have yet, in one pass over the storyboard.

        The needs of one source are padded and merged first (``mezzanine.pad_merge``), so neighbouring shots of a source share
        one file, and a need an existing file already covers costs nothing. Returns the files it rendered."""
        by_family: Dict[str, Dict] = {}
        for c in clips:
            if c.media_type != MediaType.VIDEO or not mezzanine.enabled():
                continue
            try:
                family, size, need, info = self.mezz_plan(c)
            except Exception as e:  # noqa: BLE001  the shot render reports (or falls back from) an unreadable source
                logger.warning("no mezzanine plan for %s: %s", c.clip_id, e)
                continue
            by_family.setdefault(family, {"src": Path(c.source_path), "size": size, "info": info, "needs": []})["needs"].append(need)
        jobs: List[tuple] = []
        for family, f in by_family.items():
            todo = mezzanine.uncovered(mezzanine.list_files(self.mezz_dir, family), f["needs"])
            for a, b in mezzanine.pad_merge(todo, mezzanine.facts(f["src"]).duration):
                jobs.append((f["src"], family, f["size"], f["info"], a, b))
        if not jobs:
            return []
        ckpt = current_checkpoint()
        done, lock = [0], threading.Lock()

        def one(j) -> Optional[Path]:
            try:
                p = self._render_mezzanine(*j)
            except Exception as e:  # noqa: BLE001  the shots of this source fall back to the direct path, one by one
                logger.warning("mezzanine of %s failed (%s); its shots are rendered from the source", Path(j[0]).name, e)
                p = None
            with lock:
                done[0] += 1
                ckpt.progress(done[0], len(jobs), "mezzanines")
            return p

        ckpt.progress(0, len(jobs), "mezzanines")
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=self.jobs) as ex:
            out = [p for p in ex.map(one, jobs) if p is not None]
        logger.info("rendered %d mezzanine file(s) in %.0fs", len(out), time.time() - t0)
        return out

    def mezzanine_for(self, clip: TimelineClip) -> Tuple[mezzanine.MezzFile, Dict]:
        """The mezzanine file that serves a shot (the smallest covering one), made now if no file covers its range."""
        family, size, need, info = self.mezz_plan(clip)
        src = Path(clip.source_path)
        f = mezzanine.find_covering(mezzanine.list_files(self.mezz_dir, family), need)
        if f is None:
            a, b = mezzanine.pad_merge([need], mezzanine.facts(src).duration)[0]
            self._render_mezzanine(src, family, size, info, a, b)
            f = mezzanine.find_covering(mezzanine.list_files(self.mezz_dir, family), need)
            if f is None:
                raise RuntimeError(f"mezzanine for {clip.clip_id} {need} was rendered but is not found")
        return f, info

    def _render_mezzanine(self, src: Path, family: str, size: Tuple[int, int], info: Dict, a_ms: int, b_ms: int) -> Path:
        """Decode ``src`` seconds ``a_ms``..``b_ms`` once: rotate, scale to ``size``, grade (the HLG transform lives here and
        nowhere else), encode ProRes at the source's frame rate and time stamps."""
        from src.render import orientation

        self.mezz_dir.mkdir(parents=True, exist_ok=True)
        out = self.mezz_dir / mezzanine.file_name(family, a_ms, b_ms)
        with self._file_lock(out.name):
            if out.exists() and out.stat().st_size > 1000:
                return out
            facts = mezzanine.facts(src)
            codec = mezzanine.codec(self.height, self.output)
            grade = color.video_grade_filter(info["hlg"], size=size, look=self.look, pix_fmt=codec.pix_fmt, mood=info.get("mood"),
                                            correction=info.get("correction"), output=self.output)
            # an HDR (HLG) source must never be graded without the HLG input transform, and it is graded only here
            assert not info["hlg"] or color.IN_HLG_LUT in grade, f"HLG source {src.name} would skip the HLG transform"
            rot = orientation.display_filter(info["rotation"])
            tmp = out.with_suffix(".part" + mezzanine.SUFFIX)
            cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *mezzanine.decode_args(), "-noautorotate",
                   "-ss", f"{a_ms / 1000:.3f}", "-t", f"{(b_ms - a_ms) / 1000:.3f}", "-i", str(src), "-vf", f"{rot}{grade}", "-map", "0:v:0", "-an", "-sn", "-dn",
                   "-fps_mode", "passthrough", "-enc_time_base:v", "demux", "-video_track_timescale", str(facts.timescale),
                   *codec.encode_args(), str(tmp)]
            _run(cmd)
            # the first frames must be the source's first frames from a_ms on, at the source's stamps; if not, this file
            # would shift the shots cut from it, so it is not kept
            src_times = mezzanine.packet_times(src, Fraction(a_ms, 1000), mezzanine.ALIGN_FRAMES)
            if not mezzanine.aligned(src_times, *mezzanine.mezzanine_times(tmp)):
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"mezzanine of {src.name} {a_ms / 1000:.3f}s-{b_ms / 1000:.3f}s does not keep the source time stamps")
            tmp.replace(out)
            self._note_written(out)
            logger.info("mezzanine %s (%.1f s of %s, %.0f MB)", out.name, (b_ms - a_ms) / 1000, src.name, out.stat().st_size / 1e6)
            return out

    def _render_video(self, clip: TimelineClip, out: Path) -> None:
        """A video shot: cut from its mezzanine (P6), or straight from the source when mezzanines are off (``MOVIE_MAKER_MEZZANINE=0``)
        or this source cannot be copied frame-accurately (logged; the direct path gives the same picture, only slower). The mezzanine
        family is leased (``render.cachelease``) while the shot is cut from it, so a lean render in another process cannot remove it."""
        if mezzanine.enabled():
            try:
                family = self.mezz_plan(clip)[0]
            except Exception as e:  # noqa: BLE001
                logger.warning("shot %s: no usable mezzanine (%s); rendering it from the source", clip.clip_id, e)
                family = None
            if family:
                with cachelease.read("mezz", family):
                    try:
                        mezz, info = self.mezzanine_for(clip)
                    except Exception as e:  # noqa: BLE001
                        logger.warning("shot %s: no usable mezzanine (%s); rendering it from the source", clip.clip_id, e)
                    else:
                        return self._render_video_from_mezzanine(clip, out, mezz, info)
        self._render_video_direct(clip, out)

    def _render_video_from_mezzanine(self, clip: TimelineClip, out: Path, mezz: mezzanine.MezzFile, info: Dict) -> None:
        """Trim, retime, ``fps`` conversion and the portrait fill, from the already graded mezzanine. No rotation and no
        grade here: both are in the file."""
        W, H = self.width, self.height
        codec = intermediate.select(self.height, self.output)
        n = int(round(clip.duration_sec * self.fps))
        retime = f"setpts=PTS/{clip.speed:.5f}," if abs(clip.speed - 1.0) > 1e-6 else ""
        src_len = clip.duration_sec * clip.speed
        # the mezzanine's frame 0 is the source's first frame at or after its start; seek to where the shot starts relative to it
        first = mezzanine.source_first_frame(clip.source_path, mezz.a_ms)
        rel = Fraction(clip.source_in_sec).limit_denominator(1000) - first
        seek, shift = [], ""
        if rel > 0:
            # ffmpeg's own -ss does the cut: it keeps the frame that is on screen at the cut, so the shot starts on the frame
            # a viewer of the source sees at source_in. Floor to the microsecond so a frame exactly on the cut is kept.
            seek = ["-ss", f"{math.floor(float(rel) * 1e6) / 1e6:.6f}"]
        elif rel < 0:   # the shot starts before the mezzanine's first frame (a clip at the very start of the file): same stamps as direct
            shift = f"setpts=PTS+{float(-rel):.6f}/TB,"
        fit16x9 = abs(info["width"] / info["height"] - W / H) < 0.02
        if fit16x9:
            vf = f"{shift}{retime}fps={self.fps}:start_time=0,{codec.format_filter()}"
            graph = None
            used = vf
        else:
            graph = (f"[0:v]{shift}{retime}fps={self.fps}:start_time=0,format={self._fill_format}[g];"
                     + self._portrait_fill(W, H, "g", "pf")   # the fill works in 8-bit yuv420p (10-bit for an HDR master)
                     + f";[pf]{codec.format_filter()}[v]")
            vf = None
            used = graph
        # the file was graded once when it was made; grading again would apply the HLG (or sRGB) transform twice
        assert "lut3d" not in used, "a mezzanine is already graded"
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-noautorotate", *seek, "-t", f"{src_len + mezzanine.TAIL_SEC:.3f}",
               "-i", str(mezz.path)]
        cmd += ["-filter_complex", graph, "-map", "[v]"] if graph else ["-vf", vf]
        cmd += ["-an", "-frames:v", str(n), "-r", str(self.fps), *codec.encode_args(), str(out)]
        _run(cmd)

    def _render_video_direct(self, clip: TimelineClip, out: Path) -> None:
        src = Path(clip.source_path)
        from src.render import orientation

        override = (self.manifest.orientation_overrides.get(src.name) if self.manifest else None)
        info = probe_video(src, override)
        rot = orientation.display_filter(info["rotation"])
        W, H = self.width, self.height
        hlg = info["hlg"]
        mood = self.mood_for(clip)
        corr = self.correction_for(clip)
        codec = intermediate.select(self.height, self.output)
        n = int(round(clip.duration_sec * self.fps))
        # slow motion (V7): a 120 fps source retimed by 1/speed, so source_in..source_in + duration * speed fills `duration`
        retime = f"setpts=PTS/{clip.speed:.5f}," if abs(clip.speed - 1.0) > 1e-6 else ""
        src_len = clip.duration_sec * clip.speed
        fit16x9 = abs(info["width"] / info["height"] - W / H) < 0.02
        if fit16x9:
            vf = (f"{rot}{retime}fps={self.fps},"
                  f"{color.video_grade_filter(hlg, size=(W, H), look=self.look, pix_fmt=codec.pix_fmt, mood=mood, correction=corr, output=self.output)}")
            graph = None
            grade_used = vf
        else:
            # portrait or odd aspect: graded fit-inside frame over a blurred, darkened fill of itself (D14)
            size = framing.portrait_fit_size(info["width"], info["height"], W, H)
            graph = (f"[0:v]{rot}{retime}fps={self.fps},"
                     f"{color.video_grade_filter(hlg, size=size, look=self.look, pix_fmt=self._fill_format, mood=mood, correction=corr, output=self.output)}[g];"
                     + self._portrait_fill(W, H, "g", "pf")   # the fill works in 8-bit yuv420p (10-bit for an HDR master)
                     + f";[pf]{codec.format_filter()}[v]")
            vf = None
            grade_used = graph
        # an HDR (HLG) source must never be rendered without the HLG input transform
        assert not hlg or color.IN_HLG_LUT in grade_used, f"HLG source {src.name} would skip the HLG transform"
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-noautorotate", "-ss", f"{clip.source_in_sec:.3f}",
               "-t", f"{src_len + 0.2:.3f}", "-i", str(src)]
        cmd += ["-filter_complex", graph, "-map", "[v]"] if graph else ["-vf", vf]
        cmd += ["-an", "-frames:v", str(n), "-r", str(self.fps), *codec.encode_args(), str(out)]
        _run(cmd)

    def _load_still(self, src: Path):
        from PIL import Image
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except Exception:
            pass
        if raw.is_raw(src):
            # developed by Core Image (as-shot white balance, Apple tone curve), 16-bit sRGB, upright; cached under data/cache/raw
            return raw.develop_raw_array(src, max_side=still_max_side(self.width))
        img = Image.open(src)
        img.load()
        return img

    def _render_still(self, clip: TimelineClip, out: Path) -> None:
        src = Path(clip.source_path)
        codec = intermediate.select(self.height, self.output)
        if self.hdr:
            graded = color.grade_image_hdr(self._load_still(src), max_side=still_max_side(self.width), look=self.look, mood=self.mood_for(clip),
                                           correction=self.correction_for(clip), output=self.output)
            gw, gh = graded.shape[1], graded.shape[0]
        else:
            graded = color.grade_image(self._load_still(src), max_side=still_max_side(self.width), look=self.look, mood=self.mood_for(clip),
                                       correction=self.correction_for(clip))
            gw, gh = graded.width, graded.height
        focal = framing.analyze(src)
        s, e = framing.solve_ken_burns(gw, gh, self.width, self.height,
                                       clip.motion_effect, focal, clip.duration_sec, pace=clip.motion_pace)
        if self.hdr:
            framing.render_ken_burns_hdr(graded, s, e, clip.duration_sec, self.fps, self.width, self.height, out, tags=codec.tags,
                                         codec_args=codec.encode_args(), pix_fmt=codec.pix_fmt)
            return
        framing.render_ken_burns(graded, s, e, clip.duration_sec, self.fps, self.width, self.height, out,
                                 codec_args=codec.encode_args(), pix_fmt=codec.pix_fmt)

    # ------------------------------------------------------------------ cards
    @property
    def art_scale(self) -> float:
        """Scale of the cards, lower-thirds and map type for this frame size (1 up to 1080p, 2 for 2160p): they are drawn
        natively at ``1920 * art_scale`` by ``1080 * art_scale`` pixels (``typography.art_scale``)."""
        return typography.art_scale(self.height)

    def card_path(self, kind: str, card: Dict[str, str], duration: float) -> Path:
        """Where the rendered title or end card lives in the cache (it may not exist yet)."""
        codec = intermediate.select(self.height, self.output)
        key = _hash(RENDER_VERSION, kind, json.dumps(card, sort_keys=True), duration, self.width, self.height, self.fps,
                    codeid.file_hash(str(Path(titles.__file__))), codeid.file_hash(str(Path(typography.__file__))), codec.id)
        return self.clip_dir / f"card_{kind}_{key}{codec.suffix}"

    def render_card(self, kind: str, card: Dict[str, str], duration: float) -> Path:
        codec = intermediate.select(self.height, self.output)
        out = self.card_path(kind, card, duration)
        key = out.stem[len(f"card_{kind}_"):]
        if out.exists():
            return out
        png = self.clip_dir / f"card_{kind}_{key}.png"
        if kind == "title":
            titles.render_title_card(card.get("kicker"), card.get("title", ""), card.get("subtitle"), png, background="black",
                                     scale=self.art_scale)
            fade = f"fade=t=in:st=0.7:d=1.2,fade=t=out:st={duration - 0.9:.3f}:d=0.9,"
        else:
            sub = [card["subtitle"]] if card.get("subtitle") else []
            titles.render_end_card(card.get("title", ""), sub, png, kicker=card.get("kicker"), background="black",
                                   scale=self.art_scale)
            fade = "fade=t=in:st=0.3:d=1.0,"
        _run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-loop", "1", "-framerate", str(self.fps),
              "-i", str(png), "-t", f"{duration:.3f}", "-vf", f"{self._scale_artwork()}{self._graphics(codec)}{fade}{codec.format_filter()}", *codec.encode_args(),
              "-r", str(self.fps), str(out)])
        return out

    def _finishing(self):
        """The finishing look of this master: the SDR one's filter text, or for an HDR master the same vignette and grain in 10 bits and
        scene-linear light (``joins.MaskedFinish``)."""
        sdr = color.finishing_filter()
        if not self.hdr:
            return sdr
        from src.render import hdr
        return hdr.finishing(color.LUT_DIR, self.cache_dir, self.width, self.height, sdr)

    def _tags(self):
        return working.OUTPUTS[self.output].tags

    def _graphics(self, codec: intermediate.Codec, from_yuv: bool = False) -> str:
        """For an HDR master, the step that takes an SDR drawing (a card, a map) to the HDR signal with its white at graphics white
        (203 nits, ``render.hdr``) and ends in the intermediate's pixel format and tags, with a trailing comma; empty for the SDR master."""
        return color.graphics_filter(self.output, codec.pix_fmt, from_yuv=from_yuv) + "," if self.hdr else ""

    def _scale_artwork(self) -> str:
        """The scale step for artwork (cards, lower-thirds) when its canvas is not this render's size: a render below 1080p
        (the preview) scales the 1080p drawing down, an odd aspect ratio is stretched as before. A render at or above 1080p
        with the 16:9 frame has artwork drawn at its own size, so nothing is scaled and nothing is upscaled."""
        return "" if tuple(typography.art_size(self.art_scale)) == (self.width, self.height) else f"scale={self.width}:{self.height}:flags=lanczos,"

    def _hdr_map(self, src: Path) -> Path:
        """A map clip (SDR, BT.709 H.264, drawn at ``map_reference`` or at the film's size) as an HDR intermediate: scaled to the frame
        when it was drawn smaller, then through the graphics table so the map's white is 203 nits (cached by the source's own name)."""
        codec = intermediate.select(self.height, self.output)
        out = self.clip_dir / hdr_map_name(src, self.width, self.height, self.fps, codec)
        if out.exists() and out.stat().st_size > 1000:
            return out
        tmp = out.with_suffix(".part" + codec.suffix)
        scale = f"scale={self.width}:{self.height}:flags=lanczos," if self.map_reference else ""
        _run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-vf",
              f"{scale}{self._graphics(codec, from_yuv=True)[:-1]}", "-an", "-r", str(self.fps), *codec.encode_args(), str(tmp)])
        tmp.replace(out)
        return out

    def _scaled_map(self, src: Path) -> Path:
        """A map clip drawn at ``map_reference`` as a ``width`` x ``height`` intermediate (cached by the source's own name,
        which is content addressed, and the target size)."""
        codec = intermediate.select(self.height, self.output)
        out = self.clip_dir / f"mapscaled_{Path(src).stem}_{_hash(RENDER_VERSION, Path(src).name, self.width, self.height, self.fps, codec.id)}{codec.suffix}"
        if out.exists() and out.stat().st_size > 1000:
            return out
        tmp = out.with_suffix(".part" + codec.suffix)
        _run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-vf",
              f"scale={self.width}:{self.height}:flags=lanczos,{codec.format_filter()}", "-an", "-r", str(self.fps), *codec.encode_args(), str(tmp)])
        tmp.replace(out)
        return out

    # --------------------------------------------------------------- assembly
    def _render_segment(self, sb: NarrativeStoryboard, seg: Segment, clips: Dict[str, TimelineClip]) -> Segment:
        """One symbolic segment (``clip:<id>``, ``map:<chapter>``, ``title``, ``end``) to its real file (cached)."""
        key = seg.path
        if key in clips:
            p = self.render_clip(clips[key])
        elif key.startswith("map:"):
            chapters: Dict[str, Chapter] = {c.chapter_id: c for c in sb.chapters}
            p = self.map_animator.render_map_scene(chapters[key[4:]].map_scene)
            if self.hdr:
                p = self._hdr_map(p)
            elif self.map_reference:
                p = self._scaled_map(p)
        elif key == "title":
            p = self.render_card("title", sb.opening_card, seg.duration_sec)
        elif key == "end":
            p = self.render_card("end", sb.end_card, seg.duration_sec)
        else:
            raise KeyError(key)
        return Segment(p, seg.duration_sec, seg.kind, seg.chapter)

    def _prepare_segments(self, sb: NarrativeStoryboard, segs: List[Segment], clips: Dict[str, TimelineClip]) -> None:
        """Everything a segment's file name or render needs, once and before the worker threads: the intermediate codec, the chapter moods,
        each shot's correction (so ``clip_key`` is known), and the colour tables."""
        intermediate.select(self.height, self.output)   # decide the intermediate codec once, before the worker threads ask for it
        intermediate.select(self.height, self.output, role="group")
        self.bind_moods(sb)
        used_keys = {s.path for s in segs}
        self.bind_corrections(sb, only={c.clip_id for k, c in clips.items() if k in used_keys})
        for m in {moodlib.fingerprint(m): m for m in self._clip_moods.values()}.values():
            color.ensure_luts(self.look, m, self.output)   # build each mood's LUTs once here, not racing in the worker threads
        if self.hdr:
            color.ensure_luts(self.look, None, self.output)   # the plain lattice and the graphics table of an HDR output, once

    def render_segments(self, sb: NarrativeStoryboard, segs: List[Segment], prepared: bool = False) -> List[Segment]:
        """Render every symbolic segment to a real file (parallel, cached). ``prepared``: ``_prepare_segments`` already ran for these
        segments (``render_picture`` does it first, to know the file names)."""
        clips: Dict[str, TimelineClip] = {f"clip:{c.clip_id}": c for c in L.all_clips(sb)}
        if not prepared:
            self._prepare_segments(sb, segs, clips)
        # P6: decode and grade every source range the missing shots need, once, before the shot workers start
        if mezzanine.enabled():
            wanted = {s.path for s in segs}
            self.ensure_mezzanines([c for k, c in clips.items() if k in wanted and c.media_type == MediaType.VIDEO
                                    and not self._shot_cached(c, missing_is_cached=True)])
        # progress for the status file (threads do not inherit the run's context, so the checkpoint is taken here)
        ckpt, lock, finished = current_checkpoint(), threading.Lock(), [0]

        def counted(seg: Segment) -> Segment:
            res = self._render_segment(sb, seg, clips)
            with lock:
                finished[0] += 1
                ckpt.progress(finished[0], len(segs), "shots")
            return res

        t0 = time.time()
        ckpt.progress(0, len(segs), "shots")
        with ThreadPoolExecutor(max_workers=self.jobs) as ex:
            out = list(ex.map(counted, segs))
        logger.info("rendered %d segments in %.0fs", len(out), time.time() - t0)
        return out

    def render_picture(self, sb: NarrativeStoryboard, hit_times=(), fade_in: float = 0.0,
                       fade_out: float = 2.0) -> Tuple[Path, Dict[str, float], float]:
        """Shots, cards and maps -> the finished picture. Returns (picture, starts, total).

        The timeline is cut into join groups at hard cuts (``render.joins``). Each group is rendered once, to a ProRes
        file cached under a hash of its own members, transitions, fades, finishing look and chapter lower-thirds, so a
        change to one shot re-renders only the group that holds it. A lower-third is drawn inside the group that owns its
        start frame and no group boundary falls inside one (``joins.plan_groups``). ``hit_times`` are the score hits a
        lower-third lands on when one is within half a second; ``final_encode`` must be given the same ones.

        ``fade_in`` and ``fade_out`` are the fades from and to black on the whole picture (the film's end fades out over two
        seconds; the chapter preview ends on a hard cut like the chapter does).

        ``picture`` is the concat list of the group files in film order (``picture_<hash>.concat.txt``). The delivery
        encode reads it through the concat demuxer, which is a stream copy, so no full-length file is written."""
        segs, trans = L.build(sb, self.policy)
        clips: Dict[str, TimelineClip] = {f"clip:{c.clip_id}": c for c in L.all_clips(sb)}
        self._prepare_segments(sb, segs, clips)
        # a lean render, or one that checks the disk, needs the shots' file names before it renders them: maps and cards are made now
        # (they stay), the shots are only named
        staged = self.lean or self.disk_guard is not None
        real = self._segments_with_paths(sb, segs, clips) if staged else self.render_segments(sb, segs, prepared=True)
        starts, total = compute_layout(real, trans)
        by_key = {s.path: t for s, t in zip(segs, starts)}
        lower_thirds = self._lower_thirds(sb, by_key, hit_times)
        life_frames = int(round(titles.overlay_total_duration() * self.fps))
        overlays = [joins.Overlay(self._lower_third_clip(png), int(round(t * self.fps)), life_frames) for png, t in lower_thirds]
        groups = joins.build_groups(real, trans, overlays, fade_in=fade_in, fade_out=fade_out)
        size, finishing, group_dir = (self.width, self.height), self._finishing(), self.cache_dir / "groups"
        paths = joins.group_paths(groups, group_dir, size=size, render_version=RENDER_VERSION, finishing=finishing, output=self.output)
        if staged:
            self._check_disk(groups, paths, clips, seconds=total, fixed_sec=sum(s.duration_sec for s in segs if s.path not in clips))
        if self.lean:
            self._render_groups_lean(groups, paths, clips, finishing)
        else:
            if staged:
                self.render_segments(sb, segs, prepared=True)        # the shots (the file names are the ones the groups were keyed on)
            # the groups read the shots through the same leases a lean render uses, and a shot another process removed is rendered again
            by_path = {Path(r.path): clips[sg.path] for sg, r in zip(segs, real) if sg.path in clips}
            self._render_groups_resilient(groups, by_path, size=size, finishing=finishing)
        tag = "" if self.output == color.DEFAULT_OUTPUT else f"{self.output}_"      # the output is in the list's name (``core.cleanup`` keeps one list per output)
        lst = joins.write_concat_list(paths, self.cache_dir / f"picture_{tag}{_hash(*[p.name for p in paths])}.concat.txt",
                                      header=[f"lower-thirds {self._lower_thirds_signature(lower_thirds)}"])
        return lst, by_key, total

    # --------------------------------------------------------------- disk budget and the lean cache
    def _segments_with_paths(self, sb: NarrativeStoryboard, segs: List[Segment], clips: Dict[str, TimelineClip]) -> List[Segment]:
        """The timeline's segments with real file names: maps and cards are rendered (cached, small, kept), a shot only gets the name its
        file will have."""
        fixed = [s for s in segs if s.path not in clips]
        with ThreadPoolExecutor(max_workers=self.jobs) as ex:
            made = {s.path: r for s, r in zip(fixed, ex.map(lambda s: self._render_segment(sb, s, clips), fixed))}
        return [made[s.path] if s.path in made else Segment(self.shot_path(clips[s.path]), s.duration_sec, s.kind, s.chapter) for s in segs]

    def _check_disk(self, groups: List[joins.Group], paths: List[Path], clips: Dict[str, TimelineClip], seconds: float, fixed_sec: float = 0.0) -> None:
        """Before anything is rendered: what this output still has to write (the groups that are missing and, in full mode, their shots
        and mezzanines) plus what the outputs after it will need, against the free space of the cache volume. Raises
        ``diskbudget.DiskBudgetError`` with the numbers and the way out."""
        g = self.disk_guard
        if g is None:
            return
        by_path = {self.shot_path(c): c for c in clips.values()}
        todo = [gr for gr, p in zip(groups, paths) if not (p.exists() and p.stat().st_size > joins.MIN_BYTES)]
        if not todo:
            return
        picture_sec = sum(gr.frames for gr in todo) / self.fps
        shot_sec = sum(by_path[s.path].duration_sec for gr in todo for s in gr.segments
                       if s.path in by_path and not (Path(s.path).exists() and Path(s.path).stat().st_size > 1000))
        masters = dict(g.masters or {})
        masters[self.output] = dataclasses.replace(masters.get(self.output, diskbudget.MasterState()), reencode=True)      # this output renders: its master is encoded again
        existing = {o: diskbudget.existing_group_gib(self.cache_dir, o, self.width, self.height) for o in g.later}     # what a later output already has
        b = diskbudget.budget([self.output, *g.later], seconds=g.seconds, width=self.width, height=self.height, mode=self.cache_mode,
                              presets=g.presets, missing_seconds={self.output: picture_sec}, missing_shot_seconds={self.output: shot_sec},
                              fixed_seconds={o: fixed_sec for o in g.later}, existing_groups_gib=existing, masters=masters)
        diskbudget.check(b, self.cache_dir, allow_low_disk=g.allow_low_disk, say=g.say, output_dir=g.output_dir)

    def _render_groups_lean(self, groups: List[joins.Group], paths: List[Path], clips: Dict[str, TimelineClip], finishing) -> None:
        """Render the missing join groups a window at a time (``diskbudget.WINDOW_SEC`` of picture): the window's mezzanines and shots, then
        its groups, then the shots of the window are removed and so are the mezzanines no later window reads. Only the finished groups
        stay on disk, which is exactly what a resume needs. A window that is killed leaves its files, which the resume reuses."""
        by_path = {self.shot_path(c): c for c in clips.values()}
        todo = [gr for gr, p in zip(groups, paths) if not (p.exists() and p.stat().st_size > joins.MIN_BYTES)]
        windows: List[List[joins.Group]] = []
        cur, sec = [], 0.0
        for gr in todo:
            cur.append(gr)
            sec += gr.frames / self.fps
            if sec >= diskbudget.WINDOW_SEC:
                windows.append(cur)
                cur, sec = [], 0.0
        if cur:
            windows.append(cur)

        def clips_of(win: List[joins.Group]) -> List[TimelineClip]:
            return [by_path[s.path] for gr in win for s in gr.segments if s.path in by_path]

        ckpt, size = current_checkpoint(), (self.width, self.height)
        total_shots = sum(1 for w in windows for c in clips_of(w) if not self._shot_cached(c, missing_is_cached=True))
        done = 0
        ckpt.progress(0, total_shots, "shots")
        guard = self.disk_guard
        r_shot = diskbudget.mb_per_sec(intermediate.select(self.height, self.output).profile, self.width, self.height)
        r_group = diskbudget.mb_per_sec(intermediate.select(self.height, self.output, role="group").profile, self.width, self.height)
        for i, win in enumerate(windows):
            win_sec = sum(gr.frames for gr in win) / self.fps
            diskbudget.ensure_free(self.cache_dir, win_sec * ((1.0 + diskbudget.MEZZ_MARGIN) * r_shot + r_group) * 1e6 / diskbudget.GIB,
                                   what=f"window {i + 1} of {len(windows)} ({win_sec:.0f} s of picture)",
                                   allow_low_disk=bool(guard and guard.allow_low_disk), say=guard.say if guard else None)
            wclips = clips_of(win)
            missing = [c for c in wclips if not self._shot_cached(c, missing_is_cached=True)]
            if mezzanine.enabled():
                self.ensure_mezzanines([c for c in missing if c.media_type == MediaType.VIDEO])
            lock = threading.Lock()

            def one(c: TimelineClip) -> Path:
                nonlocal done
                p = self.render_clip(c)
                with lock:
                    done += 1
                    ckpt.progress(done, total_shots, "shots")
                return p

            with ThreadPoolExecutor(max_workers=self.jobs) as ex:
                list(ex.map(one, missing))
            self._render_groups_resilient(win, by_path, size=size, finishing=finishing)
            freed = self._drop_shots(wclips)
            later = [c for w in windows[i + 1:] for c in clips_of(w) if not self._shot_cached(c, missing_is_cached=True)]
            freed += self._prune_mezzanines(wclips, later)
            logger.info("lean window %d/%d: %d shots, %d groups, %.1f GiB of shots and mezzanines removed", i + 1, len(windows), len(missing), len(win),
                        freed / diskbudget.GIB)

    def _render_groups_resilient(self, groups: List[joins.Group], by_path: Dict[Path, TimelineClip], *, size, finishing) -> List[Path]:
        """``joins.render_groups`` for groups whose shots are cache files another process may remove (a ``clean``, another lean render that
        made the same shot): the shots are leased while the groups read them, a shot that vanished is rendered again, and a group render
        that failed is tried once more after that check. Any other failure is raised."""
        last: Optional[Exception] = None
        for _attempt in range(2):
            names = [Path(s.path) for g in groups for s in g.segments if Path(s.path) in by_path]
            for p in names:
                if not (p.exists() and p.stat().st_size > 1000):
                    logger.warning("shot %s is gone; rendering it again", p.name)
                    self.render_clip(by_path[p])
            with contextlib.ExitStack() as stack:
                for p in names:
                    stack.enter_context(cachelease.read("shot", p.name))
                try:
                    return joins.render_groups(groups, self.cache_dir / "groups", size=size, render_version=RENDER_VERSION, finishing=finishing,
                                               jobs=self.jobs, output=self.output)
                except RuntimeError as e:
                    last = e
        raise last  # type: ignore[misc]

    def _may_delete(self, path: Path, kind: str, name: str) -> bool:
        """The last check before a lean render unlinks a cache file: this assembler wrote it in this run, it is a regular intermediate
        file inside the cache folder (``core.cleanup.check_deletable``, the guard ``movie-maker clean`` applies), and no process reads it
        (``render.cachelease``)."""
        from src.core import cleanup

        p = Path(path)
        with self._written_lock:
            if p not in self._written:
                return False
        if p.suffix != intermediate.SUFFIX or cleanup.check_deletable(p, [self.cache_dir]) is not None:
            return False
        return True

    def _drop_shots(self, clips: List[TimelineClip]) -> int:
        """Remove the shot files of ``clips`` that this assembler rendered in this run (their groups are rendered), unless another process
        reads them. A shot that was in the cache before, or that another render shares, stays. Returns the bytes freed."""
        freed = 0
        for c in clips:
            try:
                p = self.shot_path(c)
            except OSError:
                continue
            if not self._may_delete(p, "shot", p.name):
                continue
            with cachelease.try_exclusive("shot", p.name) as got:
                if not got:
                    continue
                try:
                    size = p.stat().st_size
                    p.unlink()
                    freed += size
                except OSError:
                    pass
            with self._written_lock:
                self._written.discard(p)
        return freed

    def _prune_mezzanines(self, done: List[TimelineClip], remaining: List[TimelineClip]) -> int:
        """Remove the mezzanine files of the sources ``done`` read that this assembler made in this run, that no clip of ``remaining``
        (shots still to render) is covered by, and that no process reads (the family lease). A mezzanine that was in the cache before stays.
        Returns the bytes freed."""
        if not mezzanine.enabled():
            return 0
        needs: Dict[str, List[mezzanine.Range]] = {}
        for c in remaining:
            if c.media_type != MediaType.VIDEO:
                continue
            try:
                family, _size, need, _info = self.mezz_plan(c)
            except Exception:  # noqa: BLE001  an unreadable source has no mezzanine to protect
                continue
            needs.setdefault(family, []).append(need)
        freed, seen = 0, set()
        for c in done:
            if c.media_type != MediaType.VIDEO:
                continue
            try:
                family = self.mezz_plan(c)[0]
            except Exception:  # noqa: BLE001
                continue
            if family in seen:
                continue
            seen.add(family)
            with cachelease.try_exclusive("mezz", family) as got:
                if not got:
                    continue          # another process is cutting shots from this family
                for f in mezzanine.list_files(self.mezz_dir, family):
                    if any(f.covers(n) for n in needs.get(family, [])) or not self._may_delete(f.path, "mezz", family):
                        continue
                    try:
                        size = f.path.stat().st_size
                        with self._file_lock(f.path.name):
                            f.path.unlink()
                        freed += size
                    except OSError:
                        continue
                    with self._written_lock:
                        self._written.discard(f.path)
        return freed

    @staticmethod
    def picture_members(picture: Path) -> List[Path]:
        """The group files a picture concat list reads (empty for a plain picture file). A resume checks them too, so a
        cleaned-away group is re-rendered instead of failing the delivery encode."""
        return joins.read_members(picture) if Path(picture).suffix == ".txt" else []

    def _lower_thirds(self, sb: NarrativeStoryboard, starts: Dict[str, float], hit_times=()) -> List[Tuple[str, float]]:
        """(PNG, start second) of every chapter lower-third. Renders the PNGs (cached by content)."""
        out: List[Tuple[str, float]] = []
        for chap in sb.chapters:
            if not (chap.card_title and chap.clips):
                continue
            if chap.map_scene is not None:   # E11: the map scene carries the chapter card, no second title on the first shot
                continue
            png = self.clip_dir / f"lt_{chap.chapter_id}_{_hash(chap.card_kicker, chap.card_title, chap.card_subtitle, codeid.file_hash(str(Path(titles.__file__))), codeid.file_hash(str(Path(typography.__file__))), self.art_scale)}.png"
            if not png.exists():
                titles.render_lower_third(chap.card_kicker or "", chap.card_title, chap.card_subtitle, png, scale=self.art_scale)
            t = starts[f"clip:{chap.clips[0].clip_id}"] + LOWER_THIRD_DELAY_SEC
            near = [h for h in hit_times if abs(h - t) <= 0.5]  # land the card on a score hit when one is close
            if near:
                t = min(near, key=lambda h: abs(h - t))
            out.append((str(png), t))
        return out

    def _lower_thirds_signature(self, lower_thirds: List[Tuple[str, float]]) -> str:
        return _hash(RENDER_VERSION, [(Path(p).name, int(round(t * self.fps))) for p, t in lower_thirds])

    def _lower_third_clip(self, png: str) -> Path:
        """The lower-third as an RGBA clip with its alpha fades baked in (cached), the input a group overlays."""
        fps = self.fps
        life_frames = int(round(titles.overlay_total_duration() * fps))
        if self.hdr:
            return self._lower_third_clip_hdr(png, life_frames)
        clip = self.clip_dir / f"ltclip_{_hash(RENDER_VERSION, Path(png).name, life_frames, fps, self.width, self.height)}.mov"
        if not clip.exists():
            part = clip.with_suffix(".part.mov")
            _run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-loop", "1", "-framerate", str(fps), "-i", png,
                  "-vf", f"{self._scale_artwork()}format=rgba,fade=t=in:st=0:d=0.8:alpha=1,fade=t=out:st={0.8 + 3.5:.3f}:d=0.8:alpha=1,format=argb",
                  "-frames:v", str(life_frames), "-c:v", "qtrle", "-pix_fmt", "argb", "-r", str(fps), str(part)])
            part.replace(clip)
        return clip

    def _lower_third_clip_hdr(self, png: str, life_frames: int) -> Path:
        """The lower-third for an HDR master: the same alpha fades, colours through the graphics table (white text at 203 nits) and a
        10-bit YCbCr with alpha (ProRes 4444) instead of the 8-bit ARGB of the SDR one, so the HLG-coded scrim does not band."""
        fps = self.fps
        codec = intermediate.select(self.height, self.output)
        clip = self.clip_dir / f"ltclip_{_hash(RENDER_VERSION, Path(png).name, life_frames, fps, self.width, self.height, codec.id, 'alpha10')}.mov"
        if not clip.exists():
            part = clip.with_suffix(".part.mov")
            gfx = color.graphics_filter(self.output, "yuva444p10le", alpha=True)
            _run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-loop", "1", "-framerate", str(fps), "-i", png,
                  "-vf", f"{self._scale_artwork()}format=rgba,fade=t=in:st=0:d=0.8:alpha=1,fade=t=out:st={0.8 + 3.5:.3f}:d=0.8:alpha=1,{gfx}",
                  "-frames:v", str(life_frames), "-c:v", "prores_ks", "-profile:v", "4444", "-vendor", "apl0", "-pix_fmt", "yuva444p10le",
                  *codec.tags.encoder_args(), "-r", str(fps), str(part)])
            part.replace(clip)
        return clip

    def final_encode(self, picture: Path, audio_wav: Path, sb: NarrativeStoryboard, starts: Dict[str, float],
                     total: float, out: Path, hit_times=(), metadata: Optional[Path] = None) -> Path:
        """Delivery encode of the finished picture (the concat list ``render_picture`` returned), audio mux, metadata.

        The finishing look and the lower-thirds are already in the picture. ``sb``, ``starts`` and ``hit_times`` must be
        the ones ``render_picture`` was given: the lower-thirds recorded in the list are checked against them. A plain
        video file instead of the list is encoded as it is (it is taken to be finished already).
        ``metadata`` is an FFMETADATA1 file (src/render/metadata.py): its chapters and tags go into the final stream-copy
        mux. If that mux fails with it, the master is muxed again without it (a tag problem never costs the render)."""
        safety.assert_not_in_media(out)
        picture = Path(picture)
        if picture.suffix == ".txt":
            want = f"lower-thirds {self._lower_thirds_signature(self._lower_thirds(sb, starts, hit_times))}"
            if want not in joins.read_header(picture):
                raise ValueError("the picture was rendered with other lower-third times than final_encode was given: pass the "
                                 "same hit_times to render_picture and final_encode")
        else:
            logger.warning("final_encode was given a plain video file (%s): it is encoded as the finished picture, with no "
                           "finishing look and no lower-thirds added", picture.name)
        video_only = Path(out).with_suffix(".video.mp4")
        maxrate = final_maxrate_kbps(self.width, self.height)
        if self.hdr:
            # the intermediates are 10-bit 4:2:2 BT.2020 HLG; the master is 10-bit 4:2:0 HEVC of the same signal, no tone mapping
            enc = ["-vf", f"format=yuv420p10le,{self._tags().setparams()}", *hdr_master_args(self.width, self.height, self.fps)]
        else:
            enc = ["-vf", "format=yuv420p",
                   "-c:v", "libx264", "-preset", "slow", "-crf", str(FINAL_CRF), "-maxrate", f"{maxrate}k", "-bufsize", f"{2 * maxrate}k", "-profile:v", "high", "-pix_fmt", "yuv420p",
                   "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"]
        _run(["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error", *joins.concat_input_args(picture), *enc,
              "-r", str(self.fps), "-an", "-t", f"{total:.3f}", str(video_only)])
        aac = self._encode_audio(audio_wav, Path(out).with_suffix(".audio.m4a"))
        mux = ["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(video_only), "-i", str(aac)]
        plain = [*mux, "-map", "0:v", "-map", "1:a", "-c", "copy", "-movflags", "+faststart", str(out)]
        if metadata is not None:
            from src.render.metadata import mux_metadata_args
            try:
                _run([*mux, "-i", str(metadata), "-map", "0:v", "-map", "1:a", "-c", "copy", *mux_metadata_args(2), str(out)])
            except Exception as e:  # noqa: BLE001
                logger.warning("mux with chapters and metadata failed (%s); muxing without", e)
                self.metadata_mux_error = str(e)[:500]   # reported in render.json, never silent
                _run(plain)
        else:
            _run(plain)
        video_only.unlink(missing_ok=True)
        aac.unlink(missing_ok=True)
        return out

    @staticmethod
    def _encode_audio(wav: Path, out_m4a: Path, ceiling_db: float = -1.0, max_trim_db: float = 1.0) -> Path:
        """AAC 320 kbps, 48 kHz stereo. AAC quantisation can push the true peak of the encoded file about 0.5 dB over
        the WAV it came from, and the overshoot is not monotonic in the gain, so the smallest gain trim (0.1 dB steps)
        whose encoded file measures under the ceiling is used."""
        import re
        import numpy as np
        import soundfile as sf

        x = sr = None
        trim_db = 0.0
        best = None
        while trim_db <= max_trim_db + 1e-9:
            src = Path(wav)
            if trim_db > 0:
                if x is None:
                    x, sr = sf.read(str(wav), dtype="float32", always_2d=True)
                src = out_m4a.with_suffix(".trim.wav")
                sf.write(str(src), x * np.float32(10 ** (-trim_db / 20)), sr, subtype="FLOAT")
            _run(["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(src), "-c:a", "aac", "-b:a", "320k",
                  "-ar", "48000", "-ac", "2", str(out_m4a)])
            r = subprocess.run(["ffmpeg", "-nostats", "-nostdin", "-i", str(out_m4a), "-af", "ebur128=peak=true", "-f", "null", "-"],
                               capture_output=True, text=True)
            m = re.search(r"Peak:\s+(-?[\d.]+)\s+dBFS", r.stderr[r.stderr.rfind("Summary:"):])
            if m is None or float(m.group(1)) <= ceiling_db:
                best = True
                break
            trim_db = round(trim_db + 0.1, 3)
        out_m4a.with_suffix(".trim.wav").unlink(missing_ok=True)
        if best is None:
            raise RuntimeError(f"could not bring the AAC true peak under {ceiling_db} dBTP with up to {max_trim_db} dB of trim")
        return out_m4a
