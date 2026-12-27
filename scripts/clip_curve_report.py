"""Before and after of the per-clip highlight curve (C6) on real shots, measured with the C8 colour functions.

    .venv/bin/python scripts/clip_curve_report.py data/outputs/sample_trip_directors_cut_v6.storyboard.json \
        --scratch /path/to/scratch --assets /path/to/assets

Every shot of the storyboard is measured (the C1 measurement with the C6 curve choice, cached under ``--scratch``). Then the
rain-chapter skies (``--sky``) and ``--others`` more shots (spread evenly: two thirds of them shots that got a curve, the rest shots
that did not, as a control) are rendered twice through the real assembler (``VideoAssembler.render_clip``, graded mezzanines for video):
once as C1 was before C6 (no curve, and the exposure the hold-back chooses without one) and once as it now is. The
middle frame of each rendered shot is read and measured:

* the C8 clipped share (luma code 250 or more) and crushed share,
* the highlight detail: among the brightest 5 percent of pixels of the C1-only picture, the mean absolute gradient of the output luma
  (codes per pixel; a blown plateau reads 0) and the number of distinct luma codes they use,
* the mean CIELAB change of the mid-tones (pixels at luma code 70 to 180 in the C1-only picture),
* the face colour (Vision, the C8 inner box): its CIELAB change and hue change, for shots with a face.

It writes ``report.json`` and ``contact_sheet.jpg`` (before left, after right) to ``--assets``. Caches live under ``--scratch``, never the
real ones. At most ``--jobs`` ffmpeg processes run, under the job scheduler.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SKIES = ("IMG_1306.MOV", "IMG_1287.MOV", "IMG_1280.HEIC", "IMG_1277.MOV")   # the overcast rain-chapter skies of v7_resume.md


def mid_frame(path: Path) -> np.ndarray:
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                               capture_output=True, text=True).stdout.strip() or 1.0)
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{dur / 2:.3f}", "-i", str(path), "-frames:v", "1", "-vf", "scale=960:540,format=rgb24",
                        "-f", "rawvideo", "-"], capture_output=True)
    return np.frombuffer(r.stdout, dtype=np.uint8).reshape(540, 960, 3)


def spread(items, n):
    if n <= 0 or not items:
        return []
    idx = sorted(set(np.linspace(0, len(items) - 1, min(n, len(items))).round().astype(int)))
    return [items[i] for i in idx]


def luma(rgb):
    return rgb.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def gradient(y):
    gy, gx = np.gradient(y)
    return np.hypot(gx, gy)


def face_box_pixels(rgb, face):
    from src.qa import colour as Q
    h, w = rgb.shape[:2]
    x, y, fw, fh = face.box
    top = 1.0 - (y + fh)
    x0, x1 = max(int((x + fw * Q.SKIN_INNER[0]) * w), 0), min(int(np.ceil((x + fw * Q.SKIN_INNER[1]) * w)), w)
    y0, y1 = max(int((top + fh * Q.SKIN_INNER[2]) * h), 0), min(int(np.ceil((top + fh * Q.SKIN_INNER[3]) * h)), h)
    return (slice(y0, y1), slice(x0, x1))


def compare(before, after, faces):
    from src.qa import colour as Q
    yb, ya = luma(before), luma(after)
    top = yb >= np.percentile(yb, 95)
    mid = (yb >= 70) & (yb <= 180)
    lab_b, lab_a = Q.rgb_to_lab(before), Q.rgb_to_lab(after)
    d = np.sqrt(((lab_b - lab_a) ** 2).sum(-1))
    out = {"clip_before": float((yb >= Q.CLIP_CODE).mean()), "clip_after": float((ya >= Q.CLIP_CODE).mean()),
           "crush_before": float((yb <= Q.CRUSH_CODE).mean()), "crush_after": float((ya <= Q.CRUSH_CODE).mean()),
           "detail_before": float(gradient(yb)[top].mean()), "detail_after": float(gradient(ya)[top].mean()),
           "levels_before": int(len(np.unique(np.rint(yb[top])))), "levels_after": int(len(np.unique(np.rint(ya[top])))),
           "mid_dE": float(d[mid].mean()) if mid.any() else None, "mid_share": float(mid.mean())}
    fc = [f for f in faces if f.confidence >= Q.SKIN_MIN_CONF and f.area >= Q.SKIN_MIN_AREA]
    if fc:
        sl = face_box_pixels(before, max(fc, key=lambda f: f.area))
        if d[sl].size:
            fb, fa = Q.face_colour(before, max(fc, key=lambda f: f.area)), Q.face_colour(after, max(fc, key=lambda f: f.area))
            out["face_dE"] = float(d[sl].mean())
            out["face_hue_shift"] = None if fb is None or fa is None else float(abs((fa.hue_deg - fb.hue_deg + 180.0) % 360.0 - 180.0))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("storyboard")
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--others", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--project", default=str(ROOT / "projects" / "sample_trip"))
    a = ap.parse_args()

    from PIL import Image, ImageDraw
    from src.core.jobs import job
    from src.core.manifest import ProjectManifest
    from src.core.models import NarrativeStoryboard
    from src.director import layout as L
    from src.qa import colour as Q, vision
    from src.render import correction as C
    from src.render.assembler import VideoAssembler

    scratch, assets = Path(a.scratch), Path(a.assets)
    scratch.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)
    sb = NarrativeStoryboard.model_validate_json(Path(a.storyboard).read_text())
    sb.cold_open, sb.reprise = [], []
    clips = list(L.all_clips(sb))
    chapter_of = {c.clip_id: ch.chapter_id for ch in sb.chapters for c in ch.clips}
    manifest = ProjectManifest.load(a.project)
    asm = VideoAssembler(scratch / "cache", scratch / "out", manifest=manifest, jobs=a.jobs)
    asm.bind_moods(sb)

    t0 = time.time()
    with job("ffmpeg", description="clip curve measurement", cpu_slots=a.jobs):
        asm.bind_corrections(sb)
    t_measure = time.time() - t0
    corr = dict(asm._clip_corrections)
    curved = [c for c in clips if c.clip_id in corr and not corr[c.clip_id].tone.is_identity()]
    plain = [c for c in clips if c.clip_id not in {x.clip_id for x in curved}]
    sky_ids = {f"clip_{s}" for s in SKIES}
    skies = [c for c in clips if c.clip_id in sky_ids]
    n_curved = round(a.others * 2 / 3)
    others = spread([c for c in curved if c.clip_id not in sky_ids], n_curved) + spread([c for c in plain if c.clip_id not in sky_ids], a.others - n_curved)
    chosen = skies + others
    print(f"{len(clips)} shots measured in {t_measure:.0f} s: {len(curved)} get a curve; rendering {len(chosen)}", flush=True)

    files = {}
    timing = {}
    # "before" is C1 as it was before C6: no curve and the exposure the hold-back chooses without one (``Auto.ev_plain``), read from the same
    # measurement records through a wrapper that takes the curve out of every Auto
    import dataclasses
    from src.render import correction_measure as M
    real_measure = M.measure_clip

    def c1_only(*args, **kw):
        au = real_measure(*args, **kw)
        if au is None or au.tone is None:
            return au
        return dataclasses.replace(au, tone=None, ev=au.ev_plain if au.ev_plain is not None else au.ev, ev_plain=None)
    M.measure_clip = c1_only
    try:
        asm.bind_corrections(sb)
    finally:
        M.measure_clip = real_measure
    corr_before = dict(asm._clip_corrections)
    for mode in ("before", "after"):
        asm._clip_corrections = {k: v for k, v in (corr_before if mode == "before" else corr).items() if v is not None}
        t1 = time.time()
        with job("ffmpeg", description=f"clip curve {mode}", cpu_slots=a.jobs):
            with ThreadPoolExecutor(a.jobs) as ex:
                out = list(ex.map(asm.render_clip, chosen))
        timing[mode] = time.time() - t1
        files[mode] = {c.clip_id: f for c, f in zip(chosen, out)}
        print(mode, "rendered", len(out), "shots in", round(timing[mode]), "s", flush=True)

    rows, cells = [], []
    for c in chosen:
        fb, fa = mid_frame(files["before"][c.clip_id]), mid_frame(files["after"][c.clip_id])
        faces = []
        if vision.available():
            tmp = scratch / "f.png"
            Image.fromarray(fb).save(tmp)
            faces = vision.faces_upright(tmp)
        r = compare(fb, fa, faces)
        tone = corr.get(c.clip_id).tone if corr.get(c.clip_id) else None
        r.update(clip=c.clip_id, chapter=chapter_of[c.clip_id], sky=c.clip_id in sky_ids, kind=c.media_type.value,
                 tone=None if tone is None or tone.is_identity() else list(tone.params), ev=None if c.clip_id not in corr else round(corr[c.clip_id].ev, 2))
        rows.append(r)
        cells.append((c.clip_id, fb, fa, r))

    def summary(sel):
        sel = [r for r in sel]
        if not sel:
            return {}
        f = lambda k: [r[k] for r in sel if r.get(k) is not None]   # noqa: E731
        return {"n": len(sel), "clip_before_mean": round(float(np.mean(f("clip_before"))) * 100, 2), "clip_after_mean": round(float(np.mean(f("clip_after"))) * 100, 2),
                "clip_before_worst": round(max(f("clip_before")) * 100, 1), "clip_after_worst": round(max(f("clip_after")) * 100, 1),
                "detail_before": round(float(np.mean(f("detail_before"))), 3), "detail_after": round(float(np.mean(f("detail_after"))), 3),
                "levels_before": round(float(np.mean(f("levels_before"))), 1), "levels_after": round(float(np.mean(f("levels_after"))), 1),
                "mid_dE_mean": round(float(np.mean(f("mid_dE"))), 2), "mid_dE_max": round(max(f("mid_dE")), 2),
                "face_dE_mean": round(float(np.mean(f("face_dE"))), 2) if f("face_dE") else None,
                "face_hue_shift_max": round(max(f("face_hue_shift")), 2) if f("face_hue_shift") else None, "faces": len(f("face_dE"))}

    report = {"shots": len(clips), "curved": len(curved), "measure_seconds": round(t_measure, 1), "render_seconds": {k: round(v, 1) for k, v in timing.items()},
              "skies": summary([r for r in rows if r["sky"]]), "curved_others": summary([r for r in rows if not r["sky"] and r["tone"]]),
              "uncurved_others": summary([r for r in rows if not r["sky"] and not r["tone"]]), "rows": rows}
    (assets / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))

    tw, th = 320, 180
    sheet = Image.new("RGB", (2 * (2 * tw + 12), ((len(cells) + 1) // 2) * (th + 30)), (20, 20, 20))
    dr = ImageDraw.Draw(sheet)
    for k, (cid, fb, fa, r) in enumerate(cells):
        x, y = (k % 2) * (2 * tw + 12), (k // 2) * (th + 30)
        sheet.paste(Image.fromarray(fb).resize((tw, th)), (x, y + 14))
        sheet.paste(Image.fromarray(fa).resize((tw, th)), (x + tw + 2, y + 14))
        tone = f"s{r['tone'][1]:.2f} k{r['tone'][0]:.2f}" if r["tone"] else "no curve"
        dr.text((x + 2, y + 1), f"{cid[5:28]} {tone} clip {r['clip_before'] * 100:.1f}>{r['clip_after'] * 100:.1f}%", fill=(230, 230, 230))
    sheet.save(assets / "contact_sheet.jpg", quality=88)
    print("contact sheet", assets / "contact_sheet.jpg")


if __name__ == "__main__":
    main()
