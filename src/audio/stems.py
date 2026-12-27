"""Separate audio stems of the mix, for an editor who finishes the film in another program.

The mixer (``audio.mix.render_mix``) keeps its four buses apart when it is given a stems directory and sums them at the
end, so the stems are the real mix and not a second one. Each stem is a 48 kHz stereo 24-bit WAV as long as the film
and starting at film time zero, so they line up on any timeline at the same offset.

  narration     the prepped narration takes (no automation: nothing ducks the voice)
  dialogue      the sound of the video shots as the mix plays it: featured clip voices and native sound, with the
                narration ducking already applied
  music_ducked  the score as mixed: ducked under speech and lifted in breathing windows
  music_raw     the same score at its mix level with no automation (use it to build your own ducking)
  ambience      the ambience beds as mixed (ducked under speech)

``narration + dialogue + music_ducked + ambience`` at unity gain is the mix before mastering (``sum_residual_db`` checks
it). ``music_raw`` is an alternative to ``music_ducked`` and is not part of that sum. The master then lifts the sum by a
linear gain to -16 LUFS and limits true peaks (``audio.master``); neither step is baked into the stems.

24-bit integer files cannot hold values above full scale. If any stem would clip, one common gain is applied to all of
them (``gain_db`` in ``stems.json``), so their sum is still the mix, only lower by that gain.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf

from src.audio.loudness import SAMPLE_RATE

logger = logging.getLogger(__name__)

SUBTYPE = "PCM_24"
STEM_NAMES = ("narration", "dialogue", "music_ducked", "music_raw", "ambience")
MIX_STEMS = ("narration", "dialogue", "music_ducked", "ambience")   # the stems whose sum is the mix
CEILING_DBFS = -1.0   # a stem peak above this scales every stem down together
DESCRIPTIONS = {
    "narration": "Narration takes as prepped for the mix. Never ducked.",
    "dialogue": "Sound of the video shots as the mix plays it (featured voices and native sound), ducking applied.",
    "music_ducked": "Score as mixed: ducked under speech, lifted in breathing windows.",
    "music_raw": "Score at its mix level with no automation. Alternative to music_ducked, not part of the sum.",
    "ambience": "Ambience beds as mixed, ducked under speech.",
}
STEMS_JSON = "stems.json"


def peak_dbfs(x: np.ndarray) -> float:
    p = float(np.abs(x).max()) if x.size else 0.0
    return float(20 * np.log10(p)) if p > 0 else float("-inf")


def common_gain_db(peaks_dbfs: List[float], ceiling_dbfs: float = CEILING_DBFS) -> float:
    """0 dB, or the one negative gain that brings the loudest peak under the ceiling, in whole hundredths of a dB (the
    value written to ``stems.json`` is then exactly the gain that was applied, which the null test and an editor undo)."""
    top = max(peaks_dbfs, default=float("-inf"))
    if not np.isfinite(top):
        return 0.0
    return min(0.0, math.floor((ceiling_dbfs - top) * 100) / 100)


def write_stems(stems_dir: Path, buses: Dict[str, np.ndarray], ceiling_dbfs: float = CEILING_DBFS) -> dict:
    """Write each bus as ``<name>.wav`` (24-bit) in ``stems_dir`` and a ``stems.json`` describing them. Returns that dict."""
    stems_dir = Path(stems_dir)
    stems_dir.mkdir(parents=True, exist_ok=True)
    gain_db = common_gain_db([peak_dbfs(b) for b in buses.values()], ceiling_dbfs)
    g = np.float32(10 ** (gain_db / 20))
    info: Dict[str, dict] = {}
    frames = None
    for name, bus in buses.items():
        x = bus * g if gain_db < 0 else bus
        path = stems_dir / f"{name}.wav"
        sf.write(str(path), x, SAMPLE_RATE, subtype=SUBTYPE)
        frames = len(x)
        info[name] = {"file": path.name, "peak_dbfs": round(peak_dbfs(x), 2), "description": DESCRIPTIONS.get(name, "")}
    report = {"sample_rate": SAMPLE_RATE, "subtype": SUBTYPE, "frames": frames, "seconds": round(frames / SAMPLE_RATE, 3) if frames else 0.0,
              "gain_db": float(gain_db), "mix_stems": [n for n in MIX_STEMS if n in info], "stems": info}
    (stems_dir / STEMS_JSON).write_text(json.dumps(report, indent=1))
    return report


def read_stems(stems_dir: Path) -> Optional[dict]:
    p = Path(stems_dir) / STEMS_JSON
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _db(rms: float) -> float:
    return float(20 * np.log10(rms)) if rms > 0 else float("-inf")


def sum_residual(stems_dir: Path, mix_wav: Path, block_sec: float = 30.0) -> dict:
    """Null test: the stems of the mix summed at unity (undoing the common gain) minus the mix itself.

    Returns the residual's RMS and peak in dBFS, the same RMS relative to the mix's RMS, and the sample counts. A
    residual near -140 dBFS is the rounding of the 24-bit files and nothing else."""
    stems_dir = Path(stems_dir)
    info = read_stems(stems_dir)
    if info is None:
        raise FileNotFoundError(f"{stems_dir / STEMS_JSON} not found")
    names = info["mix_stems"]
    undo = 10 ** (-info["gain_db"] / 20)
    handles = {n: sf.SoundFile(str(stems_dir / info["stems"][n]["file"])) for n in names}
    ref = sf.SoundFile(str(mix_wav))
    try:
        if ref.samplerate != SAMPLE_RATE or any(h.samplerate != SAMPLE_RATE for h in handles.values()):
            raise ValueError("stems and mix must all be 48 kHz")
        n_ref = len(ref)
        lengths = {n: len(h) for n, h in handles.items()}
        block = int(block_sec * SAMPLE_RATE)
        sq_res = sq_ref = 0.0
        peak_res = 0.0
        count = 0
        while True:
            a = ref.read(block, dtype="float64", always_2d=True)
            if len(a) == 0:
                break
            tot = np.zeros_like(a)
            for h in handles.values():
                x = h.read(len(a), dtype="float64", always_2d=True)
                tot[: len(x)] += x
            res = tot * undo - a
            sq_res += float((res ** 2).sum())
            sq_ref += float((a ** 2).sum())
            peak_res = max(peak_res, float(np.abs(res).max()))
            count += res.size
    finally:
        for h in handles.values():
            h.close()
        ref.close()
    rms_res = (sq_res / max(count, 1)) ** 0.5
    rms_ref = (sq_ref / max(count, 1)) ** 0.5
    return {"residual_rms_dbfs": round(_db(rms_res), 2), "residual_peak_dbfs": round(_db(peak_res), 2),
            "residual_vs_mix_db": round(_db(rms_res) - _db(rms_ref), 2) if rms_ref > 0 else None,
            "samples": count // 2, "mix_samples": n_ref, "stem_samples": lengths}
