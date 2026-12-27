"""Ken Burns speed report: re-solve every photo of a storyboard with the framing
solver at a git ref (before) and the working tree (after), and print the pan and
zoom speeds. 

    .venv/bin/python scripts/measure_motion.py data/outputs/sample_trip_directors_cut_v5.storyboard.json \
        --baseline-ref 4dd58dc --json out.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PEAK_SMOOTHERSTEP = 1.875   # peak/mean speed of the pre-v6 smootherstep ease


def load_old(ref: str):
    src = subprocess.check_output(["git", "show", f"{ref}:src/render/framing.py"], cwd=ROOT, text=True)
    td = Path(tempfile.mkdtemp())
    p = td / "framing_old.py"
    p.write_text(src)
    spec = importlib.util.spec_from_file_location("framing_old", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["framing_old"] = mod
    spec.loader.exec_module(mod)
    return mod


def photos(sb):
    seen = set()
    groups = [c["clips"] for c in sb["chapters"]] + [sb.get("cold_open") or [], sb.get("reprise") or []]
    for g in groups:
        for c in g:
            if c["media_type"] == "photo" and c["clip_id"] not in seen:
                seen.add(c["clip_id"])
                yield c


def image_size(path: Path, max_side=3840):
    from PIL import Image, ImageOps
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except Exception:
        pass
    try:
        w, h = ImageOps.exif_transpose(Image.open(path)).size
    except Exception:
        return None
    k = min(1.0, max_side / max(w, h))
    return round(w * k), round(h * k)


def stats(s, e, dur, peak_factor):
    mw, mh = (s.w + e.w) / 2, (s.h + e.h) / 2
    dx = abs((e.x + e.w / 2) - (s.x + s.w / 2)) / mw / dur
    dy = abs((e.y + e.h / 2) - (s.y + s.h / 2)) / mh / dur
    dz = abs(math.log(e.w / s.w)) / dur
    return dict(pan_x_mean=dx, pan_y_mean=dy, zoom_mean=dz,
                pan_x_peak=dx * peak_factor, pan_y_peak=dy * peak_factor, zoom_peak=dz * peak_factor)


def summarize(rows, port_only=False):
    sel = [r for r in rows if r["portrait"]] if port_only else rows
    out = {"n": len(sel)}
    for k in ("pan_x_peak", "pan_y_peak", "zoom_peak", "pan_x_mean", "pan_y_mean", "zoom_mean"):
        v = [r[k] for r in sel]
        out[k] = {"max": max(v) if v else 0, "mean": statistics.mean(v) if v else 0}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("storyboard")
    ap.add_argument("--baseline-ref", default="4dd58dc")
    ap.add_argument("--json")
    a = ap.parse_args()
    from src.core.models import MotionEffect
    from src.render import framing as new
    old = load_old(a.baseline_ref)
    sb = json.load(open(a.storyboard))
    before, after = [], []
    for c in photos(sb):
        p = Path(c["source_path"])
        if not p.exists():
            continue
        size = image_size(p)
        if not size:
            continue
        w, h = size
        focal = new.analyze(p)
        m = MotionEffect(c["motion_effect"])
        d = c["duration_sec"]
        so, eo = old.solve_ken_burns(w, h, 1920, 1080, m, focal, d)
        sn, en = new.solve_ken_burns(w, h, 1920, 1080, m, focal, d)
        meta = dict(clip=c["clip_id"], motion=m.value, dur=d, portrait=h > w * 1.15)
        before.append({**meta, **stats(so, eo, d, PEAK_SMOOTHERSTEP)})
        after.append({**meta, **stats(sn, en, d, new.PEAK_FACTOR)})
    rep = {"all": {"before": summarize(before), "after": summarize(after)},
           "portrait": {"before": summarize(before, True), "after": summarize(after, True)},
           "rows": {"before": before, "after": after}}
    for grp in ("all", "portrait"):
        print(f"== {grp} (n={rep[grp]['before']['n']})  peak speeds, fraction of frame per second (zoom: ln rate/s)")
        for k in ("pan_x_peak", "pan_y_peak", "zoom_peak", "pan_x_mean", "pan_y_mean", "zoom_mean"):
            b, n = rep[grp]["before"][k], rep[grp]["after"][k]
            print(f"  {k:11s} before max {b['max']:.3f} mean {b['mean']:.3f} | after max {n['max']:.3f} mean {n['mean']:.3f}")
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
