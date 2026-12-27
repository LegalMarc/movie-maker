#!/usr/bin/env python
"""Time the picture render of ONE chapter of a rendered storyboard, stage by stage, and time a one-shot swap.

Never renders the whole film. Caches and outputs go under ``--scratch`` (``CACHE_DIR`` and ``OUTPUT_DIR`` are set before
anything is imported), so the real caches are never written; the originals are only read. Works on the code of any commit
that has ``VideoAssembler`` (it was used on the H.264 pipeline and on the ProRes pipeline).

    python scripts/bench_render_speed.py --storyboard data/outputs/x.storyboard.json --project projects/sample_trip \
        --chapter cluster_2 --scratch /tmp/bench --swap 6 --seed-maps data/cache/maps

Prints one JSON object: wall and CPU seconds for shots, join and final encode, the bytes the intermediates take, and (with
``--swap``) the ffmpeg outputs that the swap re-rendered.
"""
from __future__ import annotations

import argparse
import inspect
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


class Timer:
    def __init__(self):
        self.rows = {}

    def __call__(self, name):
        t = self

        class _Ctx:
            def __enter__(self):
                self.w, self.c = time.time(), cpu()

            def __exit__(self, *a):
                t.rows[name] = {"wall_sec": round(time.time() - self.w, 2), "cpu_sec": round(cpu() - self.c, 2)}
        return _Ctx()


def dir_bytes(p: Path, pattern: str = "*") -> int:
    return sum(f.stat().st_size for f in Path(p).glob(pattern) if f.is_file()) if Path(p).is_dir() else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--storyboard", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--chapter", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--swap", type=int, default=None, help="index of the chapter clip whose source_in is nudged for the swap run")
    ap.add_argument("--seed-maps", default=None, help="a cache maps/ folder to copy this chapter's map clips, routes and basemaps from (no network "
                                                      "unless the size needs deeper tiles than the folder holds)")
    ap.add_argument("--size", default=None, help="WxH: render the chapter at this frame size instead of the storyboard's (3840x2160 for O3)")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--output", default="sdr709", help="the master to render (working.OUTPUTS): sdr709, or hlg2020 for the HDR master (O2)")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--no-grain", action="store_true", help="finishing look without the grain (random, so it hides real differences when two renders are compared)")
    ap.add_argument("--code-root", default=None, help="another checkout to import src from (to time an older commit)")
    ap.add_argument("--shots-only", action="store_true", help="time only the shot renders (to compare intermediate profiles)")
    a = ap.parse_args()

    scratch = Path(a.scratch).resolve()
    cache, out = scratch / "cache", scratch / "outputs"
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CACHE_DIR"], os.environ["OUTPUT_DIR"] = str(cache), str(out)
    sys.path.insert(0, str(Path(a.code_root).resolve() if a.code_root else ROOT))

    import numpy as np
    import soundfile as sf

    from src.core import safety
    from src.core.jobs import job
    from src.core.manifest import ProjectManifest
    from src.core.models import NarrativeStoryboard
    from src.director import layout as L
    from src.render import color
    from src.render.assembler import VideoAssembler

    if a.no_grain:
        color.finishing_filter = lambda: "vignette=angle=PI/9:eval=init"

    sb = NarrativeStoryboard.model_validate_json(Path(a.storyboard).read_text())
    if a.size:
        sb.width, sb.height = (int(v) for v in a.size.lower().split("x"))
    chap = next(c for c in sb.chapters if c.chapter_id == a.chapter)
    sb.cold_open, sb.reprise, sb.opening_card, sb.end_card, sb.chapters = [], [], None, None, [chap]
    manifest = ProjectManifest.load(a.project)
    safety.register_media_root(Path(a.storyboard).resolve().parents[2] / "data" / "inputs" / "media")

    if a.seed_maps and chap.map_scene is not None:
        dst = cache / "maps"
        dst.mkdir(parents=True, exist_ok=True)
        for f in Path(a.seed_maps).glob(f"{chap.map_scene.scene_id}_*.mp4"):
            if not a.size:   # a clip of the storyboard's own size; at another size the map is drawn fresh
                shutil.copy2(f, dst / f.name)
        for f in [*Path(a.seed_maps).glob("osrm_*.json"), *Path(a.seed_maps).glob("basemap_*.png")]:
            shutil.copy2(f, dst / f.name)

    log = []
    real_guard = safety.guard_command

    def logged(cmd, extra_roots=()):
        for o in safety.command_outputs(cmd):
            log.append(Path(o).name)
        return real_guard(cmd, extra_roots)

    safety.guard_command = logged   # every ffmpeg writer goes through it, safety.run and the Popen paths alike

    extra = {"output": a.output} if a.output != "sdr709" else {}      # (older commits have no output argument)
    asm = VideoAssembler(cache, out, manifest=manifest, width=sb.width, height=sb.height, fps=sb.fps, jobs=a.jobs, **extra)

    def run_once(tag: str) -> dict:
        t = Timer()
        res = {"tag": tag}
        log.clear()
        segs, _ = L.build(sb, asm.policy)
        with job("ffmpeg", description=f"bench {tag}", cpu_slots=asm.jobs):
            if chap.map_scene is not None:
                with t("map"):
                    asm.map_animator.render_map_scene(chap.map_scene)
            with t("shots"):
                asm.render_segments(sb, segs)
            if a.shots_only:
                res.update(t.rows)
                res["bytes"] = {"shots": dir_bytes(cache / "shots")}
                return res
            with t("join"):
                kw = {"hit_times": ()} if "hit_times" in inspect.signature(asm.render_picture).parameters else {}
                picture, starts, total = asm.render_picture(sb, **kw)
        wav = scratch / "silence.wav"
        sf.write(str(wav), np.zeros((int(total * 48000) + 4800, 2), dtype="float32"), 48000, subtype="FLOAT")
        with t("final_encode"):
            master = asm.final_encode(picture, wav, sb, starts, total, out / f"bench_{tag}.mp4")
        res.update(t.rows)
        res["total_sec"] = round(sum(r["wall_sec"] for r in t.rows.values()), 2)
        res["total_cpu_sec"] = round(sum(r["cpu_sec"] for r in t.rows.values()), 2)
        res["duration_sec"] = round(total, 3)
        res["master"] = str(master)
        res["master_bytes"] = master.stat().st_size
        res["ffmpeg_outputs"] = list(log)
        res["ffmpeg_runs"] = len(log)
        res["loadavg"] = [round(x, 1) for x in os.getloadavg()]
        res["bytes"] = {"shots": dir_bytes(cache / "shots"), "groups": dir_bytes(cache / "groups"),
                        "pictures": dir_bytes(cache, "picture_*"), "mezz": dir_bytes(cache / "mezz"),
                        "maps": dir_bytes(cache / "maps", "*.mp4")}
        res["size"] = [sb.width, sb.height]
        res["max_child_rss_mb"] = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6, 0)   # bytes on macOS
        res["max_self_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 0)
        return res

    results = [run_once(a.tag + "_cold")]
    if a.swap is not None:
        c = chap.clips[a.swap]
        c.source_in_sec = round(c.source_in_sec + 0.5, 3)
        results.append(run_once(a.tag + f"_swap{a.swap}"))
    print(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
