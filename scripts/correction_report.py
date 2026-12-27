"""Before and after of the per-shot correction (C1) on real shots, measured with the C8 colour functions.

    .venv/bin/python scripts/correction_report.py data/outputs/sample_trip_directors_cut_v6.storyboard.json \
        --chapters cluster_4 cluster_5 cluster_9 --per-chapter 8 --scratch /path/to/scratch --json out.json

It renders the chosen shots twice through the real assembler (``VideoAssembler.render_clip``: correction off, then on at
the given strength), reads the middle frame of each rendered shot, and prints per chapter:

* the white-balance spread (CIELAB a*b* distance of each shot's neutral from its chapter's median neutral, the C8 measure),
* the spread of mean lightness L*,
* the worst and mean clipped and crushed shares,
* the skin hue of every shot with a face (Vision) against the 123 degree line, and the C8 skin verdict.

Caches go under ``--scratch`` (never the real ones). At most ``--jobs`` ffmpeg processes run, under the job scheduler.
It also writes a contact sheet (before left, after right) to ``<scratch>/contact_sheet.jpg``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def pick(clips, n):
    """``n`` clips spread evenly over a chapter's list."""
    if len(clips) <= n:
        return list(clips)
    idx = np.linspace(0, len(clips) - 1, n).round().astype(int)
    return [clips[i] for i in sorted(set(idx))]


def mid_frame(path: Path) -> np.ndarray:
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                               capture_output=True, text=True).stdout.strip() or 1.0)
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{dur / 2:.3f}", "-i", str(path), "-frames:v", "1", "-vf", "scale=960:540,format=rgb24",
                        "-f", "rawvideo", "-"], capture_output=True)
    return np.frombuffer(r.stdout, dtype=np.uint8).reshape(540, 960, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("storyboard")
    ap.add_argument("--chapters", nargs="+", required=True)
    ap.add_argument("--per-chapter", type=int, default=8)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--project", default=str(ROOT / "projects" / "sample_trip"))
    ap.add_argument("--json")
    a = ap.parse_args()

    from PIL import Image, ImageDraw
    from src.core.jobs import job
    from src.core.manifest import ProjectManifest
    from src.core.models import NarrativeStoryboard
    from src.qa import colour as Q, vision
    from src.render import correction as C
    from src.render.assembler import VideoAssembler
    from src.director import layout as L

    scratch = Path(a.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    sb = NarrativeStoryboard.model_validate_json(Path(a.storyboard).read_text())
    sb.cold_open, sb.reprise = [], []
    keep = [c for c in sb.chapters if c.chapter_id in a.chapters]
    for ch in keep:
        ch.clips = pick(ch.clips, a.per_chapter)
    sb.chapters = keep
    chapter_of = {c.clip_id: ch.chapter_id for ch in keep for c in ch.clips}
    clips = list(L.all_clips(sb))
    print(f"{len(clips)} shots in {len(keep)} chapters")

    out = {}
    for mode in ("off", "on"):
        manifest = ProjectManifest.load(a.project)
        manifest.correction = C.CorrectionSpec(enabled=(mode == "on"), strength=a.strength)
        asm = VideoAssembler(scratch / f"cache_{mode}", scratch / "out", manifest=manifest, jobs=a.jobs)
        asm.correction_cache = scratch / "cache_on"            # one set of measurements for both runs
        asm.bind_moods(sb)
        with job("ffmpeg", description=f"correction report {mode}", cpu_slots=a.jobs):
            asm.bind_corrections(sb)
            with ThreadPoolExecutor(a.jobs) as ex:
                files = list(ex.map(asm.render_clip, clips))
        out[mode] = {"files": {c.clip_id: f for c, f in zip(clips, files)}, "corr": dict(asm._clip_corrections)}
        print(mode, "rendered", len(files), "shots;", len(asm._clip_corrections), "corrected")

    res = {"off": {}, "on": {}}
    for mode in ("off", "on"):
        for c in clips:
            rgb = mid_frame(out[mode]["files"][c.clip_id])
            faces = []
            if vision.available():
                tmp = scratch / "f.png"
                Image.fromarray(rgb).save(tmp)
                faces = vision.faces_upright(tmp)
            res[mode][c.clip_id] = (rgb, Q.measure_frame(rgb, faces))

    report = {"chapters": {}}
    for cid in a.chapters:
        ids = [c.clip_id for c in clips if chapter_of[c.clip_id] == cid]
        row = {"shots": len(ids), "corrected": sum(i in out["on"]["corr"] for i in ids)}
        for mode in ("off", "on"):
            fc = [res[mode][i][1] for i in ids]
            ab = np.array([f.neutral for f in fc if f.neutral is not None])
            d = np.hypot(*(ab - np.median(ab, axis=0)).T) if len(ab) >= 3 else np.array([float("nan")])
            skin = []
            for i in ids:
                f = res[mode][i][1]
                if f.faces:
                    hue = float(np.degrees(np.arctan2(np.median([np.sin(np.radians(x.hue_deg)) for x in f.faces]),
                                                      np.median([np.cos(np.radians(x.hue_deg)) for x in f.faces]))) % 360)
                    skin.append({"clip": i, "hue": round(hue, 1), "off": round(abs((hue - Q.SKIN_LINE_DEG + 180) % 360 - 180), 1),
                                 "verdict": Q.skin_verdict(Q.FaceColour(hue, float(np.median([x.chroma for x in f.faces])), 0.0), f.chroma)})
            row[mode] = {"wb_mean": round(float(np.nanmean(d)), 2), "wb_median": round(float(np.nanmedian(d)), 2), "wb_max": round(float(np.nanmax(d)), 1),
                         "neutrals": int(len(ab)), "L_std": round(float(np.std([f.lab[0] for f in fc])), 1),
                         "clip_mean": round(float(np.mean([f.clip for f in fc])) * 100, 2), "clip_max": round(float(max(f.clip for f in fc)) * 100, 1),
                         "crush_mean": round(float(np.mean([f.crush for f in fc])) * 100, 2), "crush_max": round(float(max(f.crush for f in fc)) * 100, 1),
                         "skin": skin}
        report["chapters"][cid] = row
    report["corrections"] = {i: C.describe(c) for i, c in out["on"]["corr"].items()}
    print(json.dumps(report, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1))

    # contact sheet: before | after per shot
    tw, th = 320, 180
    cols = 2
    cells = []
    for c in clips:
        b, f = res["off"][c.clip_id][0], res["on"][c.clip_id][0]
        cells.append((c.clip_id, Image.fromarray(b).resize((tw, th)), Image.fromarray(f).resize((tw, th)),
                      C.describe(out["on"]["corr"].get(c.clip_id)), chapter_of[c.clip_id]))
    per_row = cols
    rows = (len(cells) + per_row - 1) // per_row
    sheet = Image.new("RGB", (per_row * (2 * tw + 12), rows * (th + 30)), (20, 20, 20))
    dr = ImageDraw.Draw(sheet)
    for k, (cid, b, f, text, ch) in enumerate(cells):
        x, y = (k % per_row) * (2 * tw + 12), (k // per_row) * (th + 30)
        sheet.paste(b, (x, y + 14))
        sheet.paste(f, (x + tw + 2, y + 14))
        dr.text((x + 2, y + 1), f"{ch} {cid[5:30]}   {text}"[:120], fill=(230, 230, 230))
    sheet.save(scratch / "contact_sheet.jpg", quality=88)
    print("contact sheet", scratch / "contact_sheet.jpg")


if __name__ == "__main__":
    main()
