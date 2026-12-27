"""Before and after of the working space (C9) on real shots: photo and video of the same places, and how far the look moved.

Three steps. The first two run in a git tree (the "before" tree and the "after" tree), the third compares:

    python scripts/working_space_report.py select  --storyboard S.storyboard.json --out shots.json [--pairs N] [--per-kind N]
    python scripts/working_space_report.py render  --storyboard S.storyboard.json --shots shots.json --tag after --scratch DIR
    python scripts/working_space_report.py compare --shots shots.json --before DIR/frames/before --after DIR/frames/after \
                                                   --out report.json --sheet sheet.jpg

``select`` pairs every photo with the video taken nearest in time (at most ``--max-gap`` seconds apart), lists the closest
``--pairs`` of them and spreads ``--per-kind`` more photos and videos evenly over the cut.

``render`` renders the listed shots through the real assembler (``VideoAssembler.render_clip``, corrections on, graded
mezzanines for video) into ``--scratch``/cache_<tag> and saves three frames of each (start + 0.1 s, middle, end - 0.1 s) to
``--scratch``/frames/<tag>. Run it once in the tree before the change and once in the tree after. Nothing real is written:
the caches live under ``--scratch``.

``compare`` reads the two frame folders and prints, with the C8 measures (``qa.colour``):

* video continuity: the CIELAB difference between a video shot's frame before and after, per pixel and in mean colour;
* the same for photos (which are meant to move toward the video);
* the colour jump a photo-then-video (and video-then-photo) cut would get, before and after: the CIELAB distance of the mean
  colour of the two frames beside the cut, exactly as the C8 colour-jump check measures it.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _clips(sb):
    from src.director import layout as L
    return {c.clip_id: c for c in L.all_clips(sb)}


def _when(path, kind):
    """Capture time of a source as a naive datetime (the scanner's own reader), None when unknown."""
    from src.ingest.scanner import MediaScanner
    sc = MediaScanner.__new__(MediaScanner)
    meta = sc._probe_video(Path(path)) if kind == "video" else sc._probe_photo(Path(path))
    t = meta.get("created_at")
    return None if t is None else t.replace(tzinfo=None)


def select(a) -> None:
    from src.core.models import NarrativeStoryboard
    sb = NarrativeStoryboard.model_validate_json(Path(a.storyboard).read_text())
    clips = _clips(sb)
    photos = {i: c for i, c in clips.items() if c.media_type.value != "video"}
    videos = {i: c for i, c in clips.items() if c.media_type.value == "video"}
    tp = {i: _when(c.source_path, "photo") for i, c in photos.items()}
    tv = {i: _when(c.source_path, "video") for i, c in videos.items()}
    cand = []
    for i, tpi in tp.items():
        for j, tvj in tv.items():
            if tpi is None or tvj is None:
                continue
            gap = abs((tpi - tvj).total_seconds())
            if gap <= a.max_gap:
                cand.append((gap, i, j))
    cand.sort()
    pairs, used_p, used_v = [], set(), set()
    first = [c for c in cand if a.first and a.first in (c[1], c[2])]   # a named pair goes first (the lake)
    for gap, i, j in first + cand:
        if i in used_p or j in used_v:
            continue
        pairs.append({"photo": i, "video": j, "gap_sec": gap})
        used_p.add(i)
        used_v.add(j)
        if len(pairs) >= a.pairs:
            break

    def spread(ids, n):
        idx = np.linspace(0, len(ids) - 1, n).round().astype(int)
        return [ids[k] for k in sorted(set(idx))]
    out = {"pairs": pairs, "videos": spread(list(videos), a.per_kind), "photos": spread(list(photos), a.per_kind)}
    out["clip_ids"] = list(dict.fromkeys([p["photo"] for p in pairs] + [p["video"] for p in pairs] + out["videos"] + out["photos"]))
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"{len(pairs)} pairs, {len(out['videos'])} videos, {len(out['photos'])} photos, {len(out['clip_ids'])} shots to render")


def _frame(path, t, out):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1", "-vf", "scale=960:540:flags=bicubic", str(out)],
                   check=True)


def render(a) -> None:
    scratch = Path(a.scratch)
    os.environ["CACHE_DIR"] = str(scratch / f"cache_{a.tag}")
    os.environ["OUTPUT_DIR"] = str(scratch / f"out_{a.tag}")
    from concurrent.futures import ThreadPoolExecutor
    from src.core.jobs import job
    from src.core.manifest import ProjectManifest
    from src.core.models import NarrativeStoryboard
    from src.render.assembler import VideoAssembler

    sb = NarrativeStoryboard.model_validate_json(Path(a.storyboard).read_text())
    clips = _clips(sb)
    ids = json.loads(Path(a.shots).read_text())["clip_ids"]
    sel = [clips[i] for i in ids if i in clips]
    manifest = ProjectManifest.load(Path(a.project))
    asm = VideoAssembler(scratch / f"cache_{a.tag}", scratch / f"out_{a.tag}", manifest=manifest, jobs=a.jobs)
    asm.bind_moods(sb)
    frames = scratch / "frames" / a.tag
    frames.mkdir(parents=True, exist_ok=True)

    def one(c):
        try:
            f = asm.render_clip(c)
        except Exception as e:  # noqa: BLE001
            print("FAILED", c.clip_id, e)
            return None
        d = c.duration_sec
        for name, t in (("a", 0.1), ("m", d / 2), ("z", max(d - 0.1, 0.05))):
            _frame(f, t, frames / f"{c.clip_id}_{name}.png")
        return c.clip_id

    with job("ffmpeg", description=f"working space report {a.tag}", cpu_slots=a.jobs):
        asm.bind_corrections(sb, only={c.clip_id for c in sel})
        with ThreadPoolExecutor(a.jobs) as ex:
            done = [x for x in ex.map(one, sel) if x]
    (scratch / "frames" / f"{a.tag}_corrections.json").write_text(json.dumps({c: str(asm._clip_corrections.get(c)) for c in done}, indent=1))
    print(a.tag, "rendered", len(done), "of", len(sel), "shots into", frames)


def _load(dirpath, cid, name):
    from PIL import Image
    return np.asarray(Image.open(Path(dirpath) / f"{cid}_{name}.png").convert("RGB"))


def compare(a) -> None:
    from PIL import Image, ImageDraw
    from src.qa import colour as Q

    shots = json.loads(Path(a.shots).read_text())

    def mean_lab(img):
        return Q.measure_frame(img).lab

    def moved(cid):
        b, f = _load(a.before, cid, "m"), _load(a.after, cid, "m")
        lb, lf = Q.rgb_to_lab(b), Q.rgb_to_lab(f)
        per_pixel = float(np.linalg.norm(lb - lf, axis=-1).mean())
        return {"per_pixel": round(per_pixel, 2), "mean_colour": round(Q.colour_distance(mean_lab(b), mean_lab(f)), 2),
                "dL": round(float(lf[..., 0].mean() - lb[..., 0].mean()), 2)}

    report = {}
    for kind in ("videos", "photos"):
        rows = {cid: moved(cid) for cid in shots[kind]}
        pp = np.array([r["per_pixel"] for r in rows.values()])
        report[kind] = {"n": len(rows), "per_pixel_mean": round(float(pp.mean()), 2), "per_pixel_median": round(float(np.median(pp)), 2),
                        "mean_colour_mean": round(float(np.mean([r["mean_colour"] for r in rows.values()])), 2),
                        "dL_mean": round(float(np.mean([r["dL"] for r in rows.values()])), 2), "shots": rows}
    jumps = []
    for p in shots["pairs"]:
        row = {"photo": p["photo"], "video": p["video"], "gap_sec": p.get("gap_sec")}
        for tag, d in (("before", a.before), ("after", a.after)):
            ph_end, vd_start = mean_lab(_load(d, p["photo"], "z")), mean_lab(_load(d, p["video"], "a"))
            vd_end, ph_start = mean_lab(_load(d, p["video"], "z")), mean_lab(_load(d, p["photo"], "a"))
            row[tag] = {"photo_then_video": round(Q.colour_distance(ph_end, vd_start), 1), "video_then_photo": round(Q.colour_distance(vd_end, ph_start), 1),
                        "photo_L": round(ph_end[0], 1), "video_L": round(vd_start[0], 1)}
        jumps.append(row)
    report["pairs"] = jumps
    for order in ("photo_then_video", "video_then_photo"):
        report[f"jump_{order}"] = {t: round(float(np.mean([j[t][order] for j in jumps])), 1) for t in ("before", "after")}
    report["jump_warn_threshold"] = Q.JUMP_WARN
    print(json.dumps({k: v for k, v in report.items() if k not in ("videos", "photos")} | {
        k: {x: y for x, y in report[k].items() if x != "shots"} for k in ("videos", "photos")}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1))

    if a.sheet:
        tw, th = 288, 162
        cols = ["before photo", "before video", "after photo", "after video"]
        sheet = Image.new("RGB", (4 * (tw + 4) + 150, len(jumps) * (th + 18) + 22), (20, 20, 20))
        dr = ImageDraw.Draw(sheet)
        for k, c in enumerate(cols):
            dr.text((150 + k * (tw + 4), 4), c, fill=(230, 230, 230))
        for r, j in enumerate(jumps):
            y = 22 + r * (th + 18)
            dr.text((4, y + 2), f"{j['photo'][5:22]}", fill=(230, 230, 230))
            dr.text((4, y + 16), f"{j['video'][5:22]}", fill=(230, 230, 230))
            dr.text((4, y + 34), f"jump {j['before']['photo_then_video']:.0f} -> {j['after']['photo_then_video']:.0f}", fill=(255, 210, 120))
            for k, (d, kind, cid) in enumerate(((a.before, "photo", j["photo"]), (a.before, "video", j["video"]),
                                                (a.after, "photo", j["photo"]), (a.after, "video", j["video"]))):
                img = Image.fromarray(_load(d, cid, "m")).resize((tw, th))
                sheet.paste(img, (150 + k * (tw + 4), y))
        sheet.save(a.sheet, quality=88)
        print("contact sheet", a.sheet)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--storyboard", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--pairs", type=int, default=11)
    s.add_argument("--per-kind", type=int, default=20)
    s.add_argument("--max-gap", type=float, default=150.0)
    s.add_argument("--first", help="clip id of a photo or video whose pair goes first")
    r = sub.add_parser("render")
    r.add_argument("--storyboard", required=True)
    r.add_argument("--shots", required=True)
    r.add_argument("--tag", required=True)
    r.add_argument("--scratch", required=True)
    r.add_argument("--project", default=str(ROOT / "projects" / "sample_trip"))
    r.add_argument("--jobs", type=int, default=3)
    c = sub.add_parser("compare")
    c.add_argument("--shots", required=True)
    c.add_argument("--before", required=True)
    c.add_argument("--after", required=True)
    c.add_argument("--out")
    c.add_argument("--sheet")
    a = ap.parse_args()
    {"select": select, "render": render, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
