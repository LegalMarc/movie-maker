#!/usr/bin/env python
"""Frame pairs and numbers for an SDR master and its HDR master (O2): what the two carry, side by side, on a screen that is only SDR.

    python scripts/hdr_report.py --sdr movie.mp4 --hdr movie.hdr.mp4 --times 5,12.5,30 --out frames/ [--width 960]

For each time it writes ``pair_<t>.jpg``: left, the SDR master's frame; middle, the HDR master's frame shown as an SDR picture with its
white at graphics white (203 nits) and everything above clipped, which is the part of the HDR master that should match the SDR one; right,
a map of the HDR master's light above graphics white (grey up to 203 nits, then a colour scale to the 1000 nit peak: blue at 203, yellow at 400,
red at 1000), which is what the HDR master adds. Printed as JSON: per frame the share of the picture above 203 and above 500 nits, the
99.9th percentile of the luminance in nits, the median ratio of the HDR to the SDR light in the shadows and mid-tones (in stops), the
mean CIELAB distance between the left and middle pictures, over the whole frame and over the shadows and mid-tones only. The HDR master is decoded by ffmpeg from its own tags: the values are the HLG
signal, converted to display light here with the BT.2100 OOTF at 1000 nits (``render.hdr.hlg_to_display``).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.qa import colour as qc          # noqa: E402
from src.render import hdr, working as W  # noqa: E402


def grab(master: Path, t: float, width: int, out: Path) -> np.ndarray:
    subprocess.run(["ffmpeg", "-y", "-nostdin", "-v", "error", "-ss", f"{t:.3f}", "-i", str(master), "-frames:v", "1",
                    "-vf", f"scale={width}:-2:flags=lanczos,format=rgb24", str(out)], check=True)
    return np.asarray(Image.open(out).convert("RGB"), dtype=np.float64) / 255.0


def sdr_view(sig: np.ndarray) -> np.ndarray:
    return np.clip(sig, 0, 1)


def hdr_as_sdr(sig: np.ndarray) -> np.ndarray:
    """The HDR master's frame as an SDR picture: display light, 203 nits = white, clipped, Rec.709 primaries, gamma 2.2."""
    d = hdr.hlg_to_display(np.clip(sig, 0, 1)) / hdr.SDR_WHITE_REL
    return np.clip(np.clip(d @ W.M_2020_TO_709.T, 0, 1) ** (1 / 2.2), 0, 1)


def nits_of(sig: np.ndarray) -> np.ndarray:
    return (hdr.hlg_to_display(np.clip(sig, 0, 1)) @ W.LUMA_2020) * hdr.PEAK_NITS


def highlight_map(sig: np.ndarray) -> np.ndarray:
    n = nits_of(sig)
    base = np.repeat((np.clip(n / 203.0, 0, 1) ** (1 / 2.2) * 0.55)[..., None], 3, axis=2)
    u = np.clip((n - 203.0) / (1000.0 - 203.0), 0, 1)
    stops = [0.0, 0.25, 0.5, 1.0]            # 203 nits, 400, 600, 1000: blue, yellow, orange, red
    hot = np.stack([np.interp(u, stops, [0.0, 1.0, 1.0, 1.0]), np.interp(u, stops, [0.4, 1.0, 0.5, 0.0]),
                    np.interp(u, stops, [1.0, 0.2, 0.0, 0.0])], axis=-1)
    return np.where(n[..., None] > 203.0, hot, base)


def label(img: Image.Image, text: str) -> Image.Image:
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 10 + 7 * len(text), 18], fill=(0, 0, 0))
    d.text((4, 3), text, fill=(255, 255, 255))
    return img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdr", required=True)
    ap.add_argument("--hdr", required=True)
    ap.add_argument("--times", required=True, help="seconds, comma separated")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=960)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in [float(x) for x in a.times.split(",")]:
        s = grab(Path(a.sdr), t, a.width, out / f"sdr_{t:07.2f}.png")
        h = grab(Path(a.hdr), t, a.width, out / f"hlg_{t:07.2f}.png")
        v = hdr_as_sdr(h)
        n = nits_of(h)
        ls = (np.clip(s, 0, 1) ** 2.2) @ W.LUMA_709
        lh = (hdr.hlg_to_display(np.clip(h, 0, 1)) @ W.LUMA_2020) / hdr.SDR_WHITE_REL
        sel = (ls > 0.02) & (ls < 0.40)
        stops = float(np.median(np.log2(np.maximum(lh[sel], 1e-4) / ls[sel]))) if sel.mean() > 0.02 else None
        dlab = np.linalg.norm(qc.rgb_to_lab(s * 255.0) - qc.rgb_to_lab(v * 255.0), axis=-1)
        de = float(dlab.mean())
        de_low = float(dlab[sel].mean()) if sel.mean() > 0.02 else None
        rows.append({"t": t, "above_203_nits": round(float((n > 203).mean()), 4), "above_500_nits": round(float((n > 500).mean()), 4),
                     "p999_nits": round(float(np.percentile(n, 99.9)), 1), "max_nits": round(float(n.max()), 1),
                     "median_stops_hdr_over_sdr_below_knee": None if stops is None else round(stops, 3),
                     "median_stops_after_the_exposure_offset": None if stops is None else round(stops - math.log2(hdr.DIFFUSE_LIFT), 3),
                     "mean_delta_e_sdr_vs_hdr_clipped": round(de, 2),
                     "mean_delta_e_below_knee": None if de_low is None else round(de_low, 2)})
        tiles = [label(Image.fromarray((sdr_view(s) * 255 + 0.5).astype(np.uint8)), "SDR master"),
                 label(Image.fromarray((v * 255 + 0.5).astype(np.uint8)), "HDR master, 203 nit white, clipped"),
                 label(Image.fromarray((highlight_map(h) * 255 + 0.5).astype(np.uint8)), "HDR light above 203 nits")]
        sheet = Image.new("RGB", (sum(x.width for x in tiles), tiles[0].height))
        x = 0
        for tile in tiles:
            sheet.paste(tile, (x, 0))
            x += tile.width
        sheet.save(out / f"pair_{t:07.2f}.jpg", quality=90)
    print(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
