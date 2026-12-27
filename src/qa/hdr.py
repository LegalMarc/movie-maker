"""QA of an HDR master (O2): signalling, graphics white, clipped highlights and agreement with the SDR master.

The film QA's picture checks (sideways and repeated shots, the colour checks of ``qa/colour.py``, the title-safe areas) read frames as
Rec.709 pictures and their thresholds are calibrated on SDR renders, so they run on the SDR master only: the two masters share one
plan, one timeline and one sound, and the SDR master is the film the checks are about. The HDR master gets the checks that can only
go wrong in HDR:

  output tags           the master carries the signal its output promises (an SDR master carries no HDR transfer, an HDR master
                        carries one: ARIB STD-B67 on BT.2020, HEVC Main10, 10-bit, ``hvc1``)
  hdr: graphics white   the brightest pixel of a title or end card is graphics white (HLG signal 0.75, 203 nits), not the peak
  hdr: clipped          shots with a share of pixels at the top of the HLG signal (above the 1000 nit reference peak)
  hdr: matches SDR      below the knee of the shoulder the two masters carry the same picture up to the HDR master's deliberate
                        exposure lift (``hdr.DIFFUSE_LIFT``, 0.66 stop: diffuse white at 203 nits): per shot, the median ratio of the
                        HDR master's light (in graphics white units) to the SDR master's over the shadows and mid-tones, in stops
                        minus the lift. A level error is therefore a departure from the lift, not from zero

Frames are decoded to full-range 8-bit RGB by ffmpeg from the master's own tags, so for an HDR master the values are the HLG signal
(0..1) and for the SDR master the gamma 2.2 picture.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from src.qa import colour as qc
from src.qa import visual as qv
from src.qa.results import CheckResult, failed, passed, verdict, warned
from src.qa.timeline import Timeline

HDR_TRANSFERS = ("arib-std-b67", "smpte2084")
GRAPHICS_WHITE_SIGNAL = 0.75        # HLG signal of 203 nits
GRAPHICS_TOL = 0.035                # card text sits within this of graphics white (the title is not pure white; measured on the render)
CLIP_SIGNAL = 0.995                 # a channel this close to the top of the signal is clipped
CLIP_SHARE_WARN = 0.02              # share of a frame at the top of the signal that is worth a WARN
MATCH_WARN_STOPS = 0.20             # median HDR / SDR light below the knee, in stops away from the deliberate exposure lift
MATCH_FAIL_STOPS = 0.50
FADE_OUT_SEC = 2.5                  # the closing fade (2 s) with some slack
MATCH_BAND = (0.02, 0.40)           # SDR light (SDR white = 1) of the pixels compared: shadows and mid-tones, below the shoulder's knee
OUTPUT_TAGS = {
    "sdr709": {"color_primaries": "bt709", "color_transfer": "bt709", "color_space": "bt709"},
    "hlg2020": {"color_primaries": "bt2020", "color_transfer": "arib-std-b67", "color_space": "bt2020nc",
                "codec_name": "hevc", "profile": "Main 10", "pix_fmt": "yuv420p10le", "codec_tag_string": "hvc1"},
}


def _probe_video(master: Path) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name,profile,pix_fmt,color_primaries,color_transfer,color_space,color_range,codec_tag_string",
                        "-of", "json", str(master)], capture_output=True, text=True)
    streams = json.loads(r.stdout or "{}").get("streams") or [{}]
    return streams[0]


def check_output_tags(master: Path, output: str) -> CheckResult:
    """An SDR master carries no HDR transfer; an HDR master is tagged for its output. Both are FAIL: an HDR-tagged SDR picture (or
    the reverse) is shown wrong by every player."""
    vs = _probe_video(Path(master))
    want = OUTPUT_TAGS.get(output)
    if want is None:
        return warned("output tags", f"no tag expectations for output {output!r}")
    bad = [f"{k} is {vs.get(k)!r}, expected {v!r}" for k, v in want.items() if vs.get(k) != v]
    if output == "sdr709" and vs.get("color_transfer") in HDR_TRANSFERS:
        bad.append(f"an SDR master carries the HDR transfer {vs.get('color_transfer')}")
    if bad:
        return failed("output tags", f"{output} master: " + "; ".join(bad))
    return passed("output tags", f"{output}: " + ", ".join(f"{k}={v}" for k, v in want.items()))


def _frames(master: Path, times: List[float], d: Path, prefix: str) -> List[Optional[np.ndarray]]:
    paths = qv.grab_frames(master, times, d, width=480, prefix=prefix, png=True, workers=4)
    out: List[Optional[np.ndarray]] = []
    for p in paths:
        try:
            out.append(qc.load_rgb(p).astype(np.float64) / 255.0 if p is not None else None)
        except Exception:   # noqa: BLE001  an unreadable frame is a missing sample
            out.append(None)
    return out


def check_graphics_white(master: Path, tl: Timeline, work: Path) -> CheckResult:
    """The brightest pixel of each title and end card is graphics white (203 nits, HLG signal 0.75)."""
    spans = tl.spans_of("title", "end")
    if not spans:
        return passed("hdr: graphics white", "the film has no title or end card")
    times = [sp.start + min(2.0, 0.6 * (sp.end - sp.start)) for sp in spans]
    frames = _frames(master, times, work / "hdr_cards", "card")
    fails, seen = [], []
    for sp, t, f in zip(spans, times, frames):
        if f is None:
            continue
        luma = f @ np.array([0.2627, 0.6780, 0.0593])
        peak = float(np.percentile(luma, 99.99))
        seen.append((sp.kind, round(peak, 3)))
        if abs(peak - GRAPHICS_WHITE_SIGNAL) > GRAPHICS_TOL:
            fails.append((f"{sp.kind} card peaks at HLG signal {peak:.3f}, graphics white is {GRAPHICS_WHITE_SIGNAL}", [t]))
    return verdict("hdr: graphics white", fails, [], f"card text peaks at {seen}, graphics white (203 nits) is signal {GRAPHICS_WHITE_SIGNAL}", peaks=seen)


def check_clipped(master: Path, tl: Timeline, work: Path) -> CheckResult:
    """Shots whose mid-frame has a share of its pixels at the top of the HLG signal (above what the reference display shows)."""
    shots = [s for s in tl.shots]
    frames = _frames(master, [s.mid for s in shots], work / "hdr_shots", "s")
    warns = []
    worst = 0.0
    for s, f in zip(shots, frames):
        if f is None:
            continue
        share = float((f.max(axis=-1) >= CLIP_SIGNAL).mean())
        worst = max(worst, share)
        if share > CLIP_SHARE_WARN:
            warns.append((f"{s.clip_id}: {share * 100:.1f} percent of the frame at the top of the signal", [s.mid]))
    return verdict("hdr: clipped", [], warns, f"no shot has more than {CLIP_SHARE_WARN * 100:.0f} percent of its frame at the top of the HLG signal "
                   f"(worst {worst * 100:.2f} percent)", worst_share=worst)


def _sdr_light(rgb: np.ndarray) -> np.ndarray:
    """Luminance of the SDR master's picture in SDR white units (gamma 2.2, BT.709 weights)."""
    return (np.clip(rgb, 0, 1) ** 2.2) @ np.array([0.2126, 0.7152, 0.0722])


def _hdr_light(sig: np.ndarray) -> np.ndarray:
    """Luminance of the HDR master's picture in SDR white units (HLG signal to display light, 203 nits = 1)."""
    from src.render import hdr, working as W
    d = hdr.hlg_to_display(np.clip(sig, 0, 1))
    return (d @ W.LUMA_2020) / hdr.SDR_WHITE_REL


def expected_offset_stops() -> float:
    """The deliberate level difference of the HDR master from the SDR one below the knee, in stops: the exposure lift that puts HLG diffuse
    white at 203 nits instead of the SDR master's 128. Cards and maps are graphics, which both masters show at 203 nits; they are not
    shots of the timeline and this check does not read them (``hdr: graphics white`` does)."""
    import math

    from src.render import hdr
    return math.log2(hdr.DIFFUSE_LIFT)


def check_matches_sdr(sdr_master: Path, hdr_master: Path, tl: Timeline, work: Path) -> CheckResult:
    """Below the shoulder the two masters carry the same picture, the HDR one lifted by the deliberate exposure offset
    (``expected_offset_stops``). For each shot, the median ratio of the HDR master's luminance to the SDR master's over the pixels the SDR
    master shows between ``MATCH_BAND`` of white, in stops, minus the offset: a shot is flagged when its level is off the lift, not when it
    is off zero."""
    offset = expected_offset_stops()
    shots = [s for s in tl.shots if s.mid < tl.total - FADE_OUT_SEC]       # the film's closing fade is a fade of the signal: it dims HLG light faster than SDR light, by design
    times = [s.mid for s in shots]
    a = _frames(sdr_master, times, work / "match_sdr", "a")
    b = _frames(hdr_master, times, work / "match_hdr", "b")
    fails, warns, deltas = [], [], []
    for s, fa, fb in zip(shots, a, b):
        if fa is None or fb is None or fa.shape != fb.shape:
            continue
        ls, lh = _sdr_light(fa), _hdr_light(fb)
        sel = (ls > MATCH_BAND[0]) & (ls < MATCH_BAND[1])
        if sel.mean() < 0.02:
            continue
        stops = float(np.median(np.log2(np.maximum(lh[sel], 1e-4) / ls[sel]))) - offset
        deltas.append(stops)
        if abs(stops) > MATCH_FAIL_STOPS:
            fails.append((f"{s.clip_id}: HDR is {stops:+.2f} stops off the SDR master plus the exposure offset", [s.mid]))
        elif abs(stops) > MATCH_WARN_STOPS:
            warns.append((f"{s.clip_id}: HDR is {stops:+.2f} stops off the SDR master plus the exposure offset", [s.mid]))
    if not deltas:
        return warned("hdr: matches SDR", "no shot could be compared")
    return verdict("hdr: matches SDR", fails, warns,
                   f"{len(deltas)} shots: median {float(np.median(deltas)):+.3f} stops, worst {max(deltas, key=abs):+.3f} between the HDR and SDR "
                   f"masters over the shadows and mid-tones, after the deliberate exposure offset of {offset:+.2f} stops (diffuse white at 203 nits)",
                   median_stops=float(np.median(deltas)), worst_stops=float(max(deltas, key=abs)), offset_stops=offset)


def hdr_checks(master: Path, tl: Timeline, work: Path, sdr_master: Optional[Path] = None) -> List[CheckResult]:
    out = [check_graphics_white(master, tl, work), check_clipped(master, tl, work)]
    if sdr_master is not None and Path(sdr_master).is_file():
        out.append(check_matches_sdr(Path(sdr_master), master, tl, work))
    else:
        out.append(warned("hdr: matches SDR", "the SDR master was not found beside the HDR one: not compared"))
    return out
