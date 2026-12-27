"""Video orientation: honour the display matrix, and catch clips whose matrix contradicts their picture.

Phones write a rotation into the container when recording starts. If the phone is pointing down or flat at
that moment the rotation can be wrong for the rest of the take, so a landscape scene is flagged as portrait
and plays sideways everywhere, Photos included. ``resolve`` therefore compares the picture as the matrix
would show it with the picture as coded, and uses the coded orientation only when it is clearly more
plausible (sky above ground). Manifest ``orientation_overrides`` ("clip id": "coded" | "matrix") pin a decision.

ffmpeg's own autorotate is switched off for these clips (``-noautorotate``) and the rotation is applied
explicitly with ``display_filter``, so the rendered orientation is always the one decided here.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

MARGIN = 0.30  # coded orientation must score this much higher than the matrix orientation to win


@dataclass
class VideoGeometry:
    coded_w: int
    coded_h: int
    rotation: int       # display-matrix rotation in degrees as ffprobe reports it (counter-clockwise), 0 if none
    use_matrix: bool    # False when the matrix contradicts the picture and is ignored
    score_matrix: Optional[float] = None
    score_coded: Optional[float] = None

    @property
    def effective_rotation(self) -> int:
        return self.rotation if self.use_matrix else 0

    @property
    def display_size(self) -> Tuple[int, int]:
        if abs(self.effective_rotation) % 180 == 90:
            return self.coded_h, self.coded_w
        return self.coded_w, self.coded_h


def probe(path) -> Tuple[int, int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height:stream_side_data=rotation:stream_tags=rotate", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    st = json.loads(out)["streams"][0]
    rot = 0
    for sd in st.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(round(float(sd["rotation"])))
    if not rot:
        rot = int(st.get("tags", {}).get("rotate", 0) or 0)
    return int(st["width"]), int(st["height"]), rot


def display_filter(rotation: int) -> str:
    """ffmpeg filter fragment that applies a display-matrix rotation (counter-clockwise degrees, as ffprobe
    prints it) to a frame decoded with -noautorotate. Empty for no rotation."""
    r = rotation % 360
    return {0: "", 90: "transpose=2,", 180: "hflip,vflip,", 270: "transpose=1,"}[r]


def _rotate_array(img: np.ndarray, rotation: int) -> np.ndarray:
    """Same rotation as display_filter, on an (h, w, 3) array."""
    k = (rotation % 360) // 90   # counter-clockwise quarter turns
    return np.rot90(img, k)


def _frame(path, t: float, w: int = 320) -> Optional[np.ndarray]:
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-noautorotate", "-ss", f"{t:.2f}", "-i", str(path), "-frames:v", "1",
         "-vf", f"scale={w}:-2,format=rgb24", "-f", "rawvideo", "-"], capture_output=True)
    if r.returncode or not r.stdout:
        return None
    cw, ch, _ = probe(path)
    h = int(round(w * ch / cw / 2) * 2)
    arr = np.frombuffer(r.stdout, np.uint8)
    return arr[: w * h * 3].reshape(h, w, 3) if arr.size >= w * h * 3 else None


def uprightness(img: np.ndarray) -> float:
    """Higher when the picture is the right way up: bright, blue sky-like top; darker, greener or browner bottom."""
    f = img.astype(np.float32) / 255.0
    h = f.shape[0]
    top, bot = f[: h // 3], f[-(h // 3):]

    def luma(a): return float((0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]).mean())
    def blue(a): return float((a[..., 2] - 0.5 * (a[..., 0] + a[..., 1])).mean())
    def green(a): return float((a[..., 1] - 0.5 * (a[..., 0] + a[..., 2])).mean())

    return (luma(top) - luma(bot)) + 2.0 * (blue(top) - blue(bot)) - 1.0 * (green(top) - green(bot))


def resolve(path, override: Optional[str] = None, samples: int = 3) -> VideoGeometry:
    cw, ch, rot = probe(path)
    if rot % 360 == 0 or override == "matrix":
        return VideoGeometry(cw, ch, rot, True)
    if override == "coded":
        return VideoGeometry(cw, ch, rot, False)
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                               capture_output=True, text=True).stdout.strip() or 0)
    sm, sc = [], []
    for k in range(samples):
        fr = _frame(path, dur * (k + 1) / (samples + 1))
        if fr is None:
            continue
        sm.append(uprightness(_rotate_array(fr, rot)))
        sc.append(uprightness(fr))
    if not sm:
        return VideoGeometry(cw, ch, rot, True)
    m, c = float(np.mean(sm)), float(np.mean(sc))
    return VideoGeometry(cw, ch, rot, not (c - m > MARGIN), m, c)
