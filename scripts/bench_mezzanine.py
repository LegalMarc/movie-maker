#!/usr/bin/env python
"""Time the shot renders of a few real video clips with and without mezzanines (P6): a first render, a retrim and a
slow-motion change.

Never renders the film. Caches and outputs go under ``--scratch`` (``CACHE_DIR`` and ``OUTPUT_DIR`` are set before anything is
imported), the originals are only read. Each mode gets its own cache, so "cold" really is cold.

    python scripts/bench_mezzanine.py --storyboard data/outputs/x.storyboard.json --project projects/sample_trip \
        --scratch /tmp/bench_mezz --clips IMG_1146.MOV,IMG_1164.MOV,IMG_1165.MOV,IMG_1225.MOV,IMG_1240.MOV \
        --modes direct,mezz_sw,mezz --margin 2.0

Steps per mode, all through ``VideoAssembler.render_segments`` (the same entry the film render uses, one ffmpeg slot group):
  cold      every shot, caches empty
  retrim    the second clip's ``source_in`` moved by +0.5 s
  slowmo    the third clip's speed set to 0.5 (a slow-motion change)
  extend    the second clip's ``source_in`` moved by a further +4 s (outside the cached range: a new mezzanine file)
CPU seconds are the user plus system time of the ffmpeg children (and this process); wall seconds are noisy on a shared machine.
Prints one JSON object. ``--keep`` leaves the scratch folder (it is deleted otherwise, the mezzanines are large).
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cpu() -> float:
    c, s = resource.getrusage(resource.RUSAGE_CHILDREN), resource.getrusage(resource.RUSAGE_SELF)
    return c.ru_utime + c.ru_stime + s.ru_utime + s.ru_stime


def dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in Path(p).glob("*") if f.is_file()) if Path(p).is_dir() else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--storyboard", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--clips", required=True, help="comma separated source file names of video clips in the storyboard (three or more)")
    ap.add_argument("--modes", default="direct,mezz")
    ap.add_argument("--margin", type=float, default=None, help="mezzanine margin in seconds each side (default: the module's)")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()

    scratch = Path(a.scratch).resolve()
    os.environ["CACHE_DIR"], os.environ["OUTPUT_DIR"] = str(scratch / "cache"), str(scratch / "outputs")
    sys.path.insert(0, str(ROOT))

    from src.core import safety
    from src.core.jobs import job
    from src.core.manifest import ProjectManifest
    from src.core.models import NarrativeStoryboard
    from src.director import layout as L
    from src.render import mezzanine
    from src.render.assembler import VideoAssembler

    if a.margin is not None:
        mezzanine.MARGIN_SEC = a.margin
    sb = NarrativeStoryboard.model_validate_json(Path(a.storyboard).read_text())
    want = [n.strip() for n in a.clips.split(",") if n.strip()]
    pool = {Path(c.source_path).name: c for ch in sb.chapters for c in ch.clips if c.media_type.value == "video" and abs(c.speed - 1) < 1e-6}
    original = [pool[n].model_copy(deep=True) for n in want]
    for c in original:
        c.transition_in = "cut"
    chap = sb.chapters[0].model_copy(update={"clips": [], "map_scene": None, "card_title": None})
    sb.cold_open, sb.reprise, sb.opening_card, sb.end_card, sb.chapters = [], [], None, None, [chap]
    manifest = ProjectManifest.load(a.project)
    safety.register_media_root(Path(a.storyboard).resolve().parents[2] / "data" / "inputs" / "media")

    report = {"clips": [{"id": c.clip_id, "source_in": c.source_in_sec, "duration": c.duration_sec} for c in original],
              "margin_sec": mezzanine.MARGIN_SEC, "modes": {}}
    for mode in a.modes.split(","):
        clips = [c.model_copy(deep=True) for c in original]    # every mode starts from the same cut
        chap.clips = clips
        os.environ[mezzanine.ENV] = "0" if mode == "direct" else "1"
        os.environ[mezzanine.ENV_HWDECODE] = "0" if mode == "mezz_sw" else "1"     # mezz_sw: software decode, to isolate the hardware decoder
        cache = scratch / f"cache_{mode}"
        asm = VideoAssembler(cache, scratch / "outputs", manifest=manifest, width=sb.width, height=sb.height, fps=sb.fps, jobs=a.jobs)
        rows = {}

        def step(name: str) -> None:
            segs, _ = L.build(sb, asm.policy)
            n_mezz = len(list((cache / "mezz").glob("*.mov"))) if (cache / "mezz").is_dir() else 0
            w, c0 = time.time(), cpu()
            with job("ffmpeg", description=f"bench {mode} {name}", cpu_slots=asm.jobs):
                asm.render_segments(sb, segs)
            rows[name] = {"wall_sec": round(time.time() - w, 1), "cpu_sec": round(cpu() - c0, 1),
                          "shot_bytes": dir_bytes(cache / "shots"), "mezz_bytes": dir_bytes(cache / "mezz"),
                          "mezz_files_added": (len(list((cache / "mezz").glob("*.mov"))) if (cache / "mezz").is_dir() else 0) - n_mezz,
                          "loadavg": [round(x, 1) for x in os.getloadavg()]}
            print(mode, name, rows[name], flush=True)

        step("cold")
        clips[1].source_in_sec = round(clips[1].source_in_sec + 0.5, 3)
        step("retrim")
        clips[2].speed = 0.5
        step("slowmo")
        clips[1].source_in_sec = round(clips[1].source_in_sec + 4.0, 3)
        step("extend")
        src_secs = sum(c.duration_sec * c.speed for c in clips)
        rows["source_seconds_used_by_the_clips"] = round(src_secs, 2)
        report["modes"][mode] = rows
        if not a.keep:
            shutil.rmtree(cache, ignore_errors=True)
    print(json.dumps(report, indent=1))
    if not a.keep:
        shutil.rmtree(scratch / "outputs", ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
