#!/usr/bin/env python
"""Measure the disk a picture render holds, in full mode and in lean mode.

The first ``--clips`` shots of one chapter of a rendered storyboard (no map, no cards) are rendered by ``VideoAssembler.render_picture`` in
the cache mode asked for, in a scratch folder, while a thread samples the size of the whole cache every ``--sample`` seconds. The result is
the peak and the final size of the cache and of each folder (mezzanines, shots, groups), the rate per second of picture, the wall time and
the master encode's size. Nothing but ``--scratch`` is written (``CACHE_DIR`` and ``OUTPUT_DIR`` are set before anything is imported), the
originals are only read, and the scratch folder is removed at the end unless ``--keep``.

    python scripts/bench_disk_budget.py --storyboard data/outputs/x.storyboard.json --project projects/sample_trip --chapter cluster_2 \
        --clips 7 --mode lean --output hlg2020 --size 3840x2160 --scratch /path/to/scratch
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def tree_bytes(p: Path) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(p):
        for f in files:
            try:
                total += os.lstat(os.path.join(dirpath, f)).st_size
            except OSError:
                pass
    return total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--storyboard", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--chapter", required=True)
    ap.add_argument("--clips", type=int, default=7, help="how many of the chapter's first shots to render")
    ap.add_argument("--mode", default="lean", choices=("full", "lean"))
    ap.add_argument("--output", default="sdr709")
    ap.add_argument("--size", default="3840x2160")
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--window", type=float, default=None, help="lean window in seconds of picture (default: diskbudget.WINDOW_SEC)")
    ap.add_argument("--sample", type=float, default=2.0)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()

    scratch = Path(a.scratch).expanduser().resolve()
    cache, out = scratch / "cache", scratch / "outputs"
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CACHE_DIR"], os.environ["OUTPUT_DIR"] = str(cache), str(out)
    sys.path.insert(0, str(ROOT))

    import numpy as np
    import soundfile as sf

    from src.core import safety
    from src.core.jobs import job
    from src.core.manifest import ProjectManifest
    from src.core.models import NarrativeStoryboard
    from src.render import diskbudget, intermediate
    from src.render.assembler import VideoAssembler

    if a.window:
        diskbudget.WINDOW_SEC = a.window
    sb = NarrativeStoryboard.model_validate_json(Path(a.storyboard).read_text())
    sb.width, sb.height = (int(v) for v in a.size.lower().split("x"))
    chap = next(c for c in sb.chapters if c.chapter_id == a.chapter)
    chap.clips = chap.clips[:a.clips]
    chap.map_scene = None
    sb.cold_open, sb.reprise, sb.opening_card, sb.end_card, sb.chapters = [], [], None, None, [chap]
    manifest = ProjectManifest.load(a.project)
    safety.register_media_root(Path(a.storyboard).resolve().parents[2] / "data" / "inputs" / "media")

    asm = VideoAssembler(cache, out, manifest=manifest, width=sb.width, height=sb.height, fps=sb.fps, jobs=a.jobs, output=a.output, cache_mode=a.mode)
    peak, stop = [0], threading.Event()

    def sampler():
        while not stop.is_set():
            peak[0] = max(peak[0], tree_bytes(cache))
            stop.wait(a.sample)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    t0 = time.time()
    with job("ffmpeg", description="bench disk budget", cpu_slots=asm.jobs):
        picture, starts, total = asm.render_picture(sb, hit_times=())
    t_picture = time.time() - t0
    stop.set()
    th.join()
    peak[0] = max(peak[0], tree_bytes(cache))
    wav = scratch / "silence.wav"
    sf.write(str(wav), np.zeros((int(total * 48000) + 4800, 2), dtype="float32"), 48000, subtype="FLOAT")
    t1 = time.time()
    master = asm.final_encode(picture, wav, sb, starts, total, out / f"bench_{a.output}_{a.mode}.mp4")
    sizes = {k: tree_bytes(cache / k) for k in ("mezz", "shots", "groups")}
    res = {
        "mode": a.mode, "output": a.output, "size": [sb.width, sb.height], "seconds_of_picture": round(total, 2), "shots": len(chap.clips),
        "shot_profile": intermediate.select(sb.height, a.output).profile, "group_profile": intermediate.select(sb.height, a.output, role="group").profile,
        "window_sec": diskbudget.WINDOW_SEC, "picture_wall_sec": round(t_picture), "encode_wall_sec": round(time.time() - t1),
        "peak_cache_gib": round(peak[0] / 2 ** 30, 2), "final_cache_gib": round(tree_bytes(cache) / 2 ** 30, 2),
        "final_by_folder_gib": {k: round(v / 2 ** 30, 2) for k, v in sizes.items()},
        "final_mb_per_sec": {k: round(v / 1e6 / total, 1) for k, v in sizes.items()},
        "peak_mb_per_sec": round(peak[0] / 1e6 / total, 1),
        "master_mb": round(master.stat().st_size / 1e6, 1), "master_mbps": round(master.stat().st_size * 8 / total / 1e6, 1),
        "loadavg": [round(x, 1) for x in os.getloadavg()],
    }
    print(json.dumps(res, indent=1))
    if not a.keep:
        shutil.rmtree(scratch, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
