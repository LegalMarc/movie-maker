"""How close is the Grade tab's in-page preview to a real render of the same shot with the same grade (C7)?

    .venv/bin/python scripts/grade_fidelity.py --project /path/to/project-clone --storyboard data/outputs/<run>.storyboard.json \
        --scratch /path/to/scratch --shots 12 --json fidelity.json

For each chosen video shot and each grade of ``CASES`` it

* writes the grade into the project's ``review/decisions.json`` (a clone: this script writes there),
* renders the shot through the film's own picture engine at 960x540 (``VideoAssembler.render_clip`` with the project's mood, the
  C1 correction and that grade, the graded mezzanine path included, which is what the chapter preview's picture stage runs) and
  reads its middle frame at 512 pixels,
* makes the page's picture from the exported encoded frame, the exported lattice and the exported automatic gains, with the
  page's own JavaScript (``gradePixels``, ``shaperTable``, ``toneTable``, ``finalCorrection`` from ``app/index.html``, under node),
* and compares them in CIELAB (CIE76 distance, the same ``qa.colour.rgb_to_lab`` as the colour checks).

It also reports the distance between the render and the plain look (no correction, no grade), so the numbers can be read against how
much the grade moves the picture. Shots whose framing is not the whole source frame (portrait clips, slow motion) are skipped:
a render crops and zooms them, the page shows the whole frame.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CASES = [
    ("automatic only", {}),
    ("exposure +0.6", {"exposure_ev": 0.6}),
    ("exposure -0.7", {"exposure_ev": -0.7}),
    ("warmer, greener", {"temperature": 0.5, "tint": -0.3}),
    ("cooler, magenta", {"temperature": -0.6, "tint": 0.4}),
    ("saturation 0.6", {"saturation": 0.6}),
    ("saturation 1.4", {"saturation": 1.4}),
    ("highlights -1 (recover)", {"highlights": -1.0}),
    ("highlights +1 (open)", {"highlights": 1.0}),
    ("mixed", {"exposure_ev": -0.4, "temperature": -0.4, "saturation": 1.3}),
    ("auto off, exposure +0.3", {"exposure_ev": 0.3, "auto": False}),
]
NODE = r"""
const fs = require('fs'); const IN = JSON.parse(fs.readFileSync(IN_PATH, 'utf8'));
const lut = unpackLut(IN.n, IN.lut, atob), sig = Float32Array.from(IN.sig), npx = sig.length / 3;
const k = finalCorrection(IN.parts, IN.grade, IN.auto_on), out = new Uint8ClampedArray(npx * 4);
gradePixels(sig, npx, hasShaper(k.gain) ? shaperTable(k.gain) : null, k.tone ? toneTable(k.tone) : null, lut, k.sat, out);
fs.writeFileSync(OUT_PATH, Buffer.from(out));
"""


def math_block() -> str:
    s = (ROOT / "src/editorial/app/index.html").read_text(encoding="utf-8")
    return s[s.index("/* ---- Grade maths"):s.index("/* ---- end grade maths */")]


def real_frame(path: Path, w: int, h: int) -> np.ndarray:
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                               capture_output=True, text=True).stdout.strip() or 1.0)
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{dur / 2:.3f}", "-i", str(path), "-frames:v", "1", "-vf", f"scale={w}:{h}:flags=area,format=rgb24",
                        "-f", "rawvideo", "-"], capture_output=True)
    return np.frombuffer(r.stdout, dtype=np.uint8).reshape(h, w, 3)


def lab_distance(a: np.ndarray, b: np.ndarray) -> dict:
    """CIE76 distance of two 8-bit RGB pictures of one size: per pixel (mean, median, p95, max), the same on 32 x 18 block means
    (so a few pixels of framing difference at edges do not count), and the signed mean difference a minus b in L*, a*, b*."""
    from src.qa import colour as Q
    la, lb = Q.rgb_to_lab(a.reshape(-1, 3)), Q.rgb_to_lab(b.reshape(-1, 3))
    d = np.linalg.norm(la - lb, axis=1)
    h, w = a.shape[:2]

    def blocks(x):
        return x.reshape(18, h // 18, 32, w // 32, 3).mean(axis=(1, 3)).reshape(-1, 3)
    bd = np.linalg.norm(blocks(la.reshape(h, w, 3)) - blocks(lb.reshape(h, w, 3)), axis=1)
    return {"mean": round(float(d.mean()), 2), "median": round(float(np.median(d)), 2), "p95": round(float(np.percentile(d, 95)), 2), "max": round(float(d.max()), 1),
            "blocks_mean": round(float(bd.mean()), 2), "bias": [round(float(v), 2) for v in (la - lb).mean(axis=0)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, help="a CLONE of the project: review/decisions.json is written there")
    ap.add_argument("--storyboard", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--shots", type=int, default=12)
    ap.add_argument("--sdr", type=int, default=2, help="how many SDR (non-HLG) videos to add")
    ap.add_argument("--cases", type=int, default=len(CASES))
    ap.add_argument("--json")
    a = ap.parse_args()

    import os
    scratch = Path(a.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    os.environ["CACHE_DIR"] = str(scratch / "cache")
    os.environ["OUTPUT_DIR"] = str(scratch / "out")
    from PIL import Image
    from src.core.jobs import job
    from src.core.manifest import ProjectManifest
    from src.core.models import MediaType, NarrativeStoryboard
    from src.director import layout as L
    from src.editorial import grade as GR
    from src.render import correction as C
    from src.render import working as W
    from src.render.assembler import VideoAssembler, probe_video

    root = Path(a.project)
    sb = NarrativeStoryboard.model_validate_json(Path(a.storyboard).read_text())
    manifest = ProjectManifest.load(root)
    cache = scratch / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    # video shots shown whole: landscape, no rotation, speed 1, spread over the chapters
    cands, sdr = [], []
    for ch in sb.chapters:
        vids = []
        for c in ch.clips:
            if c.media_type != MediaType.VIDEO or abs(c.speed - 1.0) > 1e-6:
                continue
            info = probe_video(Path(c.source_path))
            if info["rotation"] % 360 == 0 and abs(info["width"] / info["height"] - 16 / 9) < 0.01:
                vids.append(c)
                if not info["hlg"]:
                    sdr.append(c)
        cands += [vids[i] for i in np.linspace(0, len(vids) - 1, min(2, len(vids))).round().astype(int)] if vids else []
    cands = [c for c in cands if c not in sdr][:a.shots] + sdr[:a.sdr]      # HLG shots, then the SDR videos there are (C9: one lattice, two input tables)
    chosen = cands
    print(f"{len(chosen)} shots, {a.cases} grades each")
    program = math_block() + NODE.replace("IN_PATH", json.dumps(str(scratch / "in.json"))).replace("OUT_PATH", json.dumps(str(scratch / "out.rgba")))
    (scratch / "probe.js").write_text(program)
    dec = root / "review" / "decisions.json"
    rows = []
    for k, clip in enumerate(chosen):
        name = Path(clip.source_path).name
        for cname, grade in CASES[:a.cases]:
            full = {**C.Grade().model_dump(), **grade}
            doc = {"schema": "movie-maker.review-decisions", "version": 1, "saved_at": "2026-10-07T12:00:00+00:00", "assets": {}, "comments": [], "lexicon": {}}
            if grade:
                doc["assets"][clip.asset_id] = {"grade": full, "ts": {"grade": "2026-10-07T12:00:00+00:00"}}
            dec.parent.mkdir(parents=True, exist_ok=True)
            dec.write_text(json.dumps(doc))
            # the real render at 960x540 through the film's picture engine
            asm = VideoAssembler(cache, scratch / "out", manifest=ProjectManifest.load(root), width=960, height=540, fps=sb.fps, jobs=1)
            asm.bind_moods(sb)
            with job("ffmpeg", description="grade fidelity", cpu_slots=1):
                asm.bind_corrections(sb, only={clip.clip_id})
                path = asm.render_clip(clip)
            real = real_frame(path, 512, 288)
            # the page: the export's numbers, the page's own maths
            shot = GR.ShotIn(clip.clip_id, clip.asset_id, "x", clip.source_path, "video", clip.source_in_sec, clip.source_out_sec, clip.duration_sec, clip.speed)
            blk = GR.export_grade([shot], root, scratch / "page", cache, say=lambda m: None, jobs=1)
            rec = blk["shots"][clip.clip_id]
            sig_js = (scratch / "page" / rec["sig"]).read_text()
            import base64
            import io
            sig = np.asarray(Image.open(io.BytesIO(base64.b64decode(re.search(r"base64,([^\"]+)", sig_js).group(1)))).convert("RGB"), dtype=np.float32) / 255.0
            lut_js = (scratch / "page" / blk["luts"][rec["lut"]]["src"]).read_text()
            payload = {"n": blk["luts"][rec["lut"]]["n"], "lut": re.search(r', "([^"]+)"\);', lut_js).group(1), "sig": sig.ravel().tolist(),
                       "grade": full, "parts": rec["auto"]["parts"] if rec["auto"] else None, "auto_on": bool(rec["auto"])}
            (scratch / "in.json").write_text(json.dumps(payload))
            subprocess.run(["node", str(scratch / "probe.js")], check=True)
            js = np.frombuffer((scratch / "out.rgba").read_bytes(), dtype=np.uint8).reshape(sig.shape[0], sig.shape[1], 4)[..., :3]
            exported = np.asarray(Image.open(scratch / "page" / rec["after"]).convert("RGB"))
            # the export's own arithmetic on the float encoded frame (no PNG, no JPEG): what the page's port should reproduce
            sigf, _ = GR._signal_frame(shot, lambda q: probe_video(Path(q)), None)
            corr = C.Correction(tuple(rec["applied"]["gain"]), rec["applied"]["saturation"], W.Tone("highlight", tuple(rec["applied"]["tone"])) if rec["applied"]["tone"] else W.Tone()) if rec["applied"] else None
            exact = GR.render_frame(sigf, corr, GR.lut_table(manifest.look, None))
            before = np.asarray(Image.open(scratch / "page" / rec["before"]).convert("RGB"))
            row = {"shot": clip.clip_id, "source": name, "chapter": rec["chapter"], "hlg": rec["hlg"], "case": cname,
                   "page_vs_render": lab_distance(js, real), "export_vs_render": lab_distance(exported, real), "plain_look_vs_render": lab_distance(before, real),
                   "page_vs_export": lab_distance(js, exported), "page_vs_float": lab_distance(js, exact), "float_vs_render": lab_distance(exact, real)}
            rows.append(row)
            if k < 3 and cname in ("mixed", "warmer, greener"):     # side by side for the report: render | page | plain look
                Image.fromarray(np.concatenate([real, js, before], axis=1)).save(scratch / f"side_{clip.clip_id}_{cname.replace(' ', '_').replace(',', '')}.jpg", quality=90)
            print(f"{clip.clip_id:<34} {cname:<24} page vs render mean {row['page_vs_render']['mean']:>5}  p95 {row['page_vs_render']['p95']:>5}   plain look vs render mean {row['plain_look_vs_render']['mean']:>5}", flush=True)
    dec.write_text(json.dumps({"schema": "movie-maker.review-decisions", "version": 1, "saved_at": "2026-10-07T12:00:00+00:00", "assets": {}, "comments": [], "lexicon": {}}))
    means = np.array([r["page_vs_render"]["mean"] for r in rows])
    p95 = np.array([r["page_vs_render"]["p95"] for r in rows])
    plain = np.array([r["plain_look_vs_render"]["mean"] for r in rows])
    summary = {"renders": len(rows), "page_vs_render_mean_of_means": round(float(means.mean()), 2), "worst_mean": round(float(means.max()), 2),
               "mean_p95": round(float(p95.mean()), 2), "worst_p95": round(float(p95.max()), 2), "plain_look_vs_render_mean": round(float(plain.mean()), 2),
               "export_vs_render_mean": round(float(np.mean([r["export_vs_render"]["mean"] for r in rows])), 2),
               "page_vs_export_mean": round(float(np.mean([r["page_vs_export"]["mean"] for r in rows])), 2),
               "page_vs_float_mean": round(float(np.mean([r["page_vs_float"]["mean"] for r in rows])), 2),
               "float_vs_render_mean": round(float(np.mean([r["float_vs_render"]["mean"] for r in rows])), 2),
               "float_vs_render_blocks_mean": round(float(np.mean([r["float_vs_render"]["blocks_mean"] for r in rows])), 2),
               "page_vs_render_blocks_mean": round(float(np.mean([r["page_vs_render"]["blocks_mean"] for r in rows])), 2),
               "page_vs_render_abs_bias_L": round(float(np.mean([abs(r["page_vs_render"]["bias"][0]) for r in rows])), 2)}
    print(json.dumps(summary, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
