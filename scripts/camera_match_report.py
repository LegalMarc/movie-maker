"""The numbers behind the camera match (C2): how far apart the two phones are, what the match does, and what it does to C8's colour checks.

    .venv/bin/python scripts/camera_match_report.py data/outputs/sample_trip_directors_cut_v6.storyboard.json \
        --scratch /path/to/scratch --scan-manifest data/cache/scan_manifest.json --json out.json [--render]

Caches (thumbnails, C1 measurements, rendered shots) go under ``--scratch``, never the real ones. At most ``--jobs`` ffmpeg
processes run, under the job scheduler.

1. The difference between the cameras, before matching. Every pair of assets of the project's two main cameras captured within
   three minutes of each other at the same place (``camera_match.same_moment``), per chapter: the colour of the neutral
   surfaces (the statistic the match uses) before C1, after C1, the ratio of the two shots' C1 white-balance gains, and the
   median luma, as the second camera against the first. A median over many pairs; the spread is the scene, not the camera.
2. What the match decides for the storyboard: references, matched shots and why the others were not.
3. A numpy proxy of C8's colour checks over every shot of the storyboard, before and after: the white-balance spread of each
   shot against its chapter, and the colour jump at every hard cut (all cuts, and the cuts that join the two cameras).
4. With ``--render``: the matched shots and their neighbours at hard cuts rendered through the real assembler, match off and on,
   measured with C8's own functions on the rendered frames, and a contact sheet of the matched shots.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def se(v: np.ndarray) -> float:
    return float(1.2533 * np.median(np.abs(v - np.median(v))) * 1.4826 / np.sqrt(max(len(v), 1)))


def stat_row(label: str, v: np.ndarray, scale: float = 100.0) -> dict:
    return {"n": int(len(v)), "median": round(float(np.median(v)) * scale, 2), "se": round(se(v) * scale, 2),
            "mad": round(float(np.median(np.abs(v - np.median(v)))) * scale, 2)}


def tone_stats(t, corr, look: str):
    """(median CIELAB chroma, spread in stops between the 20th and 80th percentile of luma) of a shot's mid-tone band after C1 and the look.
    Whole-frame numbers: they follow the content of the frames as much as the camera, which is why the report calls them an upper bound."""
    from src.qa import colour as Q
    from src.render import camera_match as CMa, working as W
    lin = CMa.output_linear(t.sig, corr, look)
    y = lin @ CMa.LUMA
    keep = (y >= CMa.NEUTRAL_LO) & (y <= CMa.NEUTRAL_HI)
    if int(keep.sum()) < CMa.MIN_PIXELS:
        return None
    lab = Q.rgb_to_lab(255.0 * W.srgb_oetf(np.clip(lin[keep], 0.0, 1.0)))
    q = np.quantile(y[keep], [0.2, 0.8])
    return float(np.median(np.hypot(lab[:, 1], lab[:, 2]))), float(np.log2(q[1] / max(q[0], 1e-6)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("storyboard")
    ap.add_argument("--project", default=str(ROOT / "projects" / "sample_trip"))
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--scan-manifest", default=str(ROOT / "data" / "cache" / "scan_manifest.json"))
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--json")
    ap.add_argument("--camera-match", type=float, default=1.0, help="the match strength the report runs with (the project default is off, 0.0)")
    ap.add_argument("--render", action="store_true", help="render the matched shots and their cut neighbours, match off and on")
    ap.add_argument("--assets", help="folder for the contact sheets (with --render, --stress)")
    ap.add_argument("--stress", action="store_true", help="inject a known cast into real photos of the other camera and see what the method recovers")
    a = ap.parse_args()

    from src.core.jobs import job
    from src.core.manifest import ProjectManifest
    from src.core.models import MediaAsset, NarrativeStoryboard
    from src.director import layout as L
    from src.geo.clusterer import GeoClusterer
    from src.geo.gps import apply_camera_offsets, infer_gps
    from src.qa import colour as Q
    from src.render import camera_match as CMa, color, correction as C, correction_measure as CM, working as W
    from src.render.assembler import VideoAssembler

    scratch = Path(a.scratch)
    cache = scratch / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.scan_manifest, cache / "scan_manifest.json")
    manifest = ProjectManifest.load(a.project)
    look = manifest.look
    sb = NarrativeStoryboard.model_validate_json(Path(a.storyboard).read_text())
    assets = [MediaAsset.model_validate(x) for x in json.loads(Path(a.scan_manifest).read_text())]
    if manifest.camera_offsets:
        apply_camera_offsets(assets, manifest.camera_offsets)
    infer_gps(assets)
    chapter_of = {i: c.cluster_id for c in GeoClusterer().cluster(assets, manifest) for i in c.media_ids}
    library = CMa.capture_index(assets)
    if C.settings(manifest).camera_match != a.camera_match:   # the report measures the match, so it runs with the match on whatever the project says
        manifest.correction = C.CorrectionSpec(enabled=True, strength=C.settings(manifest).strength, camera_match=a.camera_match)
    spec = C.settings(manifest)
    out: dict = {"storyboard": Path(a.storyboard).name, "look": look}

    asm = VideoAssembler(cache, scratch / "out", manifest=manifest, jobs=a.jobs)
    source = CMa.ThumbSource(look, cache, asm._probe_for_correction, asm._load_still, a.jobs)

    with job("ffmpeg", description="camera match report", cpu_slots=a.jobs):
        # ------------------------------------------------------------------ 1. the cameras against each other
        shots = CMa.shots_of(sb)
        film_cams: dict = {}
        for s in shots:
            if s.camera:
                film_cams.setdefault(s.camera, set()).add(s.asset_id)
        cams = sorted(film_cams, key=lambda c: (-len(film_cams[c]), c))
        ref_cam, other = cams[0], cams[1]
        out["cameras"] = {"reference": ref_cam, "other": other, "film_shots": {c: len(v) for c, v in film_cams.items()}}
        xs = [c for c in library.values() if c.camera == other and c.created_at is not None]
        pairs = {c.asset_id: CMa.partner_candidates(c, ref_cam, library, 6) for c in xs}
        xs = [c for c in xs if pairs[c.asset_id] and c.asset_id in chapter_of]
        print(f"{len(xs)} assets of {other} have a partner of {ref_cam} within {CMa.PAIR_SEC:.0f} s")
        source.prefetch(xs + [p for v in pairs.values() for _, p in v])
        rows = []
        for x in xs:
            tx = source.get(x)
            if tx is None:
                continue
            for dt, pc in pairs[x.asset_id]:
                tp = source.get(pc)
                if tp is None:
                    continue
                rec = {"chapter": chapter_of[x.asset_id], "x": x.asset_id, "p": pc.asset_id, "dt": dt}
                for mode in ("raw", "c1"):
                    cx = C.resolve(tx.auto, spec) if mode == "c1" else None
                    cp = C.resolve(tp.auto, spec) if mode == "c1" else None
                    nx, npart = CMa.neutral_of(tx.sig, cx, look), CMa.neutral_of(tp.sig, cp, look)
                    if nx is None or npart is None or max(nx.chroma, npart.chroma) >= CMa.CHROMA_BAD:
                        rec = None
                        break
                    rec[mode] = {"r": npart.lr - nx.lr, "b": npart.lb - nx.lb, "ev": float(np.log2(npart.luma / nx.luma))}
                    sx, sp = tone_stats(tx, cx, look), tone_stats(tp, cp, look)
                    if sx is not None and sp is not None:
                        rec[mode]["sat"] = float(np.log(sp[0] / sx[0]))            # the partner's chroma against the shot's (whole-frame, so mostly content)
                        rec[mode]["contrast"] = float(sp[1] - sx[1])               # the partner's mid-tone spread minus the shot's, in stops
                if rec is None:
                    continue
                gx, gp = np.array(tx.auto.wb), np.array(tp.auto.wb)
                rec["c1_gain"] = {"r": float(np.log(gx[0] / gx[1]) - np.log(gp[0] / gp[1])), "b": float(np.log(gx[2] / gx[1]) - np.log(gp[2] / gp[1]))}
                rec["conf"] = (tx.auto.confidence, tp.auto.confidence)
                rows.append(rec)
        diff = {}
        for key, sel in [("all", rows)] + [(c, [r for r in rows if r["chapter"] == c]) for c in sorted({r["chapter"] for r in rows})]:
            if len(sel) < 3:
                continue
            diff[key] = {"pairs": len(sel), "shots": len({r["x"] for r in sel}),
                         "raw_red_pct": stat_row("", np.array([r["raw"]["r"] for r in sel])), "raw_blue_pct": stat_row("", np.array([r["raw"]["b"] for r in sel])),
                         "c1_red_pct": stat_row("", np.array([r["c1"]["r"] for r in sel])), "c1_blue_pct": stat_row("", np.array([r["c1"]["b"] for r in sel])),
                         "c1_gain_red_pct": stat_row("", np.array([r["c1_gain"]["r"] for r in sel])), "c1_gain_blue_pct": stat_row("", np.array([r["c1_gain"]["b"] for r in sel])),
                         "raw_ev": stat_row("", np.array([r["raw"]["ev"] for r in sel]), 1.0), "c1_ev": stat_row("", np.array([r["c1"]["ev"] for r in sel]), 1.0)}
            sat = [r["c1"]["sat"] for r in sel if "sat" in r["c1"]]
            con = [r["c1"]["contrast"] for r in sel if "contrast" in r["c1"]]
            if len(sat) >= 3:
                diff[key]["c1_chroma_pct"] = stat_row("", np.array(sat))
                diff[key]["c1_contrast_stops"] = stat_row("", np.array(con), 1.0)
        out["camera_difference"] = diff
        # where the disagreement sits: the shots C1 was sure about against the ones it was not
        per_shot: dict = {}
        for r in rows:
            per_shot.setdefault(r["x"], []).append(r)
        sure = [np.median([t["c1"]["r"] for t in v]) for k, v in per_shot.items() if len(v) >= 3 and source.get(library[k]).auto.confidence >= 0.99]
        unsure = [np.median([t["c1"]["r"] for t in v]) for k, v in per_shot.items() if len(v) >= 3 and source.get(library[k]).auto.confidence < 0.99]
        out["disagreement_by_c1_confidence"] = {"sure": {"shots": len(sure), "median_abs_red_pct": round(float(np.median(np.abs(sure))) * 100, 2) if sure else None},
                                                "unsure": {"shots": len(unsure), "median_abs_red_pct": round(float(np.median(np.abs(unsure))) * 100, 2) if unsure else None}}

        # ------------------------------------------------------------------ 2. what the match decides
        asm.bind_moods(sb)
        corr0, missing0 = CM.corrections_for(list(L.all_clips(sb)), spec, asm.manual_grades(), set(asm._clip_moods), look, cache, asm._probe_for_correction, asm._load_still, jobs=a.jobs)
        corr, missing, report = CMa.resolve_storyboard(sb, manifest, a.project, spec, asm.manual_grades(), set(asm._clip_moods), look, cache,
                                                       asm._probe_for_correction, asm._load_still, jobs=a.jobs, library=library)
        assert report is not None
        out["match"] = report.to_json()
        out["match_summary"] = {"shots": len(shots), "other_camera_shots": len(report.matches) + len(report.skipped), "matched": len(report.matches),
                                "by_tier": {t: sum(1 for m in report.matches.values() if m.tier == t) for t in ("pair", "chapter", "profile")}}
        print("match:", out["match_summary"])

        # ------------------------------------------------------------------ 3. numpy proxy of C8's colour checks
        by_clip = {c.clip_id: c for c in L.all_clips(sb)}
        shot_of = {s.clip_id: s for s in shots}

        def frames_of(clip_id: str, with_match: bool):
            s = shot_of[clip_id]
            t = source.get(s)
            if t is None:
                return None
            cr = corr.get(clip_id) if with_match else corr0.get(clip_id)
            n = len(t.sig) // (3 if s.video else 1)
            out_codes = np.clip(np.rint(CM.graded(t.sig, cr, look) * 255.0), 0, 255).astype(np.uint8)
            return out_codes[:n], out_codes[-n:], out_codes

        def measure(codes: np.ndarray):
            k = 16 * (len(codes) // 16)
            return Q.measure_frame(codes[:k].reshape(-1, 16, 3))

        proxy = {}
        for mode, flag in (("before", False), ("after", True)):
            neutral, first, last = {}, {}, {}
            for cid in shot_of:
                fr = frames_of(cid, flag)
                if fr is None:
                    continue
                first[cid], last[cid] = measure(fr[0]).lab, measure(fr[1]).lab
                m = measure(fr[2])
                if m.neutral is not None:
                    neutral[cid] = m.neutral
            proxy[mode] = (neutral, first, last)
        chapters = [(ch.chapter_id, [c.clip_id for c in ch.clips]) for ch in sb.chapters]
        wb = {}
        for mode in ("before", "after"):
            neutral = proxy[mode][0]
            per = {}
            for cid, ids in chapters:
                ab = np.array([neutral[i] for i in ids if i in neutral])
                if len(ab) >= Q.WB_MIN_GROUP:
                    d = np.hypot(*(ab - np.median(ab, axis=0)).T)
                    per[cid] = {"n": len(ab), "mean": round(float(d.mean()), 2), "max": round(float(d.max()), 1)}
            wb[mode] = per
        out["wb_spread_proxy"] = wb
        cuts = []
        for ch in sb.chapters:
            for prev, nxt in zip(ch.clips, ch.clips[1:]):
                if nxt.transition_in == "cut":
                    cuts.append((prev.clip_id, nxt.clip_id, bool(prev.camera_model and nxt.camera_model and prev.camera_model != nxt.camera_model)))
        jumps = {}
        for mode in ("before", "after"):
            _, first, last = proxy[mode]
            vals = [(Q.colour_distance(last[p], first[n]), cross) for p, n, cross in cuts if p in last and n in first]
            jumps[mode] = {"cuts": len(vals), "median": round(float(np.median([v for v, _ in vals])), 2), "mean": round(float(np.mean([v for v, _ in vals])), 2),
                           "cross_camera_cuts": sum(1 for _, c in vals if c),
                           "cross_camera_median": round(float(np.median([v for v, c in vals if c])), 2) if any(c for _, c in vals) else None,
                           "cross_camera_mean": round(float(np.mean([v for v, c in vals if c])), 2) if any(c for _, c in vals) else None,
                           "over_15": sum(1 for v, _ in vals if v >= Q.JUMP_WARN)}
        out["cut_jumps_proxy"] = jumps
        print("wb spread proxy", json.dumps(wb))
        print("cut jumps proxy", json.dumps(jumps))

        # ------------------------------------------------------------------ 4. real renders of the matched shots and their neighbours
        if a.render and report.matches:
            from PIL import Image, ImageDraw
            import subprocess
            need = set(report.matches)
            neighbours = set()
            for p, n, cross in cuts:
                if p in need or n in need:
                    neighbours.update((p, n))
            ids = sorted(need | neighbours)
            clips = [by_clip[i] for i in ids]

            def build(with_match: bool):
                m2 = ProjectManifest.load(a.project)
                m2.correction = C.CorrectionSpec(enabled=True, strength=spec.strength, camera_match=(spec.camera_match if with_match else 0.0))
                v = VideoAssembler(cache, scratch / "out", manifest=m2, jobs=a.jobs)
                v.bind_moods(sb)
                v.bind_corrections(sb, only=set(ids))
                return v

            files = {}
            for mode, flag in (("off", False), ("on", True)):
                v = build(flag)
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(a.jobs) as ex:
                    res = list(ex.map(v.render_clip, clips))
                files[mode] = {c.clip_id: Path(f) for c, f in zip(clips, res)}

            def grab(path: Path, at: float) -> np.ndarray:
                r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(at, 0):.3f}", "-i", str(path), "-frames:v", "1", "-vf", "scale=960:540,format=rgb24", "-f", "rawvideo", "-"], capture_output=True)
                return np.frombuffer(r.stdout, dtype=np.uint8).reshape(540, 960, 3)

            def dur(path: Path) -> float:
                return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip() or 1.0)

            real = {"cuts": []}
            for p, n, cross in cuts:
                if p not in need and n not in need:
                    continue
                row = {"from": p, "to": n, "cross_camera": cross, "matched": [i for i in (p, n) if i in need]}
                for mode in ("off", "on"):
                    fa = Q.measure_frame(grab(files[mode][p], dur(files[mode][p]) - 0.1)).lab
                    fb = Q.measure_frame(grab(files[mode][n], 0.1)).lab
                    row[mode] = round(Q.colour_distance(fa, fb), 2)
                real["cuts"].append(row)
            for key, sel in (("all", real["cuts"]), ("cross_camera", [r for r in real["cuts"] if r["cross_camera"]])):
                if sel:
                    real[key] = {"cuts": len(sel), "off_mean": round(float(np.mean([r["off"] for r in sel])), 2), "on_mean": round(float(np.mean([r["on"] for r in sel])), 2),
                                 "off_max": max(r["off"] for r in sel), "on_max": max(r["on"] for r in sel)}
            neutrals = {}
            for mode in ("off", "on"):
                for i in need:
                    f = files[mode][i]
                    m = Q.measure_frame(grab(f, dur(f) / 2))
                    neutrals.setdefault(i, {})[mode] = m.neutral
            real["matched_neutral_ab"] = {i: {k: (None if v is None else [round(x, 2) for x in v]) for k, v in d.items()} for i, d in neutrals.items()}
            out["rendered"] = real
            print("rendered cuts", json.dumps({k: v for k, v in real.items() if k not in ("cuts", "matched_neutral_ab")}))
            if a.assets:
                dst = Path(a.assets)
                dst.mkdir(parents=True, exist_ok=True)
                tw, th = 320, 180
                cells = []
                for i in sorted(need):
                    b, f = grab(files["off"][i], dur(files["off"][i]) / 2), grab(files["on"][i], dur(files["on"][i]) / 2)
                    m = report.matches[i]
                    cells.append((i, Image.fromarray(b).resize((tw, th)), Image.fromarray(f).resize((tw, th)),
                                  f"{m.tier} red {100 * (m.wb[0] / m.wb[1] - 1):+.0f}% blue {100 * (m.wb[2] / m.wb[1] - 1):+.0f}% ev {m.ev:+.1f}"))
                cols = 2
                rows_n = (len(cells) + cols - 1) // cols
                sheet = Image.new("RGB", (cols * (2 * tw + 12), rows_n * (th + 30)), (20, 20, 20))
                dr = ImageDraw.Draw(sheet)
                for k, (cid, b, f, text) in enumerate(cells):
                    x, y = (k % cols) * (2 * tw + 12), (k // cols) * (th + 30)
                    sheet.paste(b, (x, y + 14))
                    sheet.paste(f, (x + tw + 2, y + 14))
                    dr.text((x + 2, y + 1), f"{cid[5:30]}  {text}"[:110], fill=(230, 230, 230))
                sheet.save(dst / "contact_sheet.jpg", quality=88)
                print("contact sheet", dst / "contact_sheet.jpg")

        # ------------------------------------------------------------------ 5. what the method can resolve: a known cast on real photos
        if a.stress:
            from PIL import Image, ImageDraw
            cast = np.array([1.08, 1.0, 0.93])        # a second phone that renders 8 percent too red and 7 percent too weak in blue
            res, shown = [], []
            for x in xs:
                if x.video or not Path(x.path).suffix.lower() in (".jpg", ".jpeg"):
                    continue
                tx = source.get(x)
                if tx is None:
                    continue
                parts = []
                for dt, pc in pairs[x.asset_id]:
                    tp = source.get(pc)
                    if tp is not None:
                        parts.append(CMa.Partner(pc.asset_id, tp, C.resolve(tp.auto, spec), dt))
                parts = sorted(parts, key=lambda p: (-p.thumbs.auto.confidence, p.dt, p.asset_id))[:CMa.MAX_PARTNERS]
                base = C.resolve(tx.auto, spec)
                sig = W.encode(W.decode(tx.sig.astype(np.float64)) * cast).astype(np.float32)
                corr_cast = dataclasses.replace(base or C.Correction(), gain=tuple(float(g) for g in np.asarray((base or C.Correction()).gain) * cast))
                ev, _ = CMa.evidence_for(sig, base, look, parts)
                ev0, _ = CMa.evidence_for(tx.sig, base, look, parts)
                if ev is None or ev0 is None or ev.n_eff < 2.0:
                    continue
                share = ev.n_eff / (ev.n_eff + CMa.K_PAIR) * ev.agree     # the pair tier's share for a shot C1 knew nothing about
                m, _ = CMa.to_match(ev.g, share, 0.0, 0.0, "pair", ev.partners, None)
                fixed = CMa.apply(base, m)          # for the thumbnails that already carry the cast
                share0 = ev0.n_eff / (ev0.n_eff + CMa.K_PAIR) * ev0.agree
                m0, _ = CMa.to_match(ev0.g, share0, 0.0, 0.0, "pair", ev0.partners, None)
                lr = lambda s_, c: CMa.neutral_of(s_, c, look).lr   # noqa: E731
                # what the injected cast leaves behind: the same shot with and without it, each after its own match
                left_before = abs(lr(sig, base) - lr(tx.sig, base))
                left_after = abs(lr(sig, fixed) - lr(tx.sig, CMa.apply(base, m0)))
                ref_n = float(np.median([CMa.neutral_of(p.thumbs.sig, p.corr, look).lr for p in parts if CMa.neutral_of(p.thumbs.sig, p.corr, look)]))
                gap = lambda s_, c: abs(CMa.neutral_of(s_, c, look).lr - ref_n)   # noqa: E731
                res.append({"asset": x.asset_id, "partners": len(ev.partners), "natural_red_pct": 100 * float(np.expm1(ev0.g[0])), "estimated_red_pct": 100 * float(np.expm1(ev.g[0])),
                            "natural_blue_pct": 100 * float(np.expm1(ev0.g[1])), "estimated_blue_pct": 100 * float(np.expm1(ev.g[1])),
                            "cast_left_before": float(left_before), "cast_left_after": float(left_after), "gap_with_cast": float(gap(sig, base)), "gap_after_match": float(gap(sig, fixed)), "gap_without_cast": float(gap(tx.sig, base))})
                natural = max(abs(res[-1]["natural_red_pct"]), abs(res[-1]["natural_blue_pct"]))
                shown.append((x, base, corr_cast, CMa.apply(corr_cast, m), m, natural))     # for the pictures: the cast is a gain on the original
            if res:
                out["stress"] = {"shots": len(res), "cast": cast.tolist(),
                                 "gap_without_cast_median": round(float(np.median([r["gap_without_cast"] for r in res])), 4),
                                 "gap_with_cast_median": round(float(np.median([r["gap_with_cast"] for r in res])), 4),
                                 "gap_after_match_median": round(float(np.median([r["gap_after_match"] for r in res])), 4),
                                 "natural_red_abs_median_pct": round(float(np.median(np.abs([r["natural_red_pct"] for r in res]))), 2),
                                 "cast_left_before_median": round(float(np.median([r["cast_left_before"] for r in res])), 4),
                                 "cast_left_after_median": round(float(np.median([r["cast_left_after"] for r in res])), 4),
                                 "cast_left_after_p90": round(float(np.quantile([r["cast_left_after"] for r in res], 0.9)), 4)}
                print("stress", json.dumps(out["stress"]))
                if a.assets:
                    shown = [t for t in shown if t[4] is not None and t[5] < 4.0]     # shots that agree with their partners without the cast, so the cast is what the match sees
                    shown.sort(key=lambda t: -max(abs(t[4].wb[0] / t[4].wb[1] - 1.0), abs(t[4].wb[2] / t[4].wb[1] - 1.0)))
                    pick = shown[:5]
                    tw, th = 400, 267
                    sheet = Image.new("RGB", (3 * (tw + 6), len(pick) * (th + 20)), (20, 20, 20))
                    dr = ImageDraw.Draw(sheet)
                    for i, (x, base, c_cast, fixed, m, _) in enumerate(pick):
                        pil = asm._load_still(Path(x.path))
                        for j, c in enumerate((base, c_cast, fixed)):
                            im = color.grade_image(pil, max_side=tw, look=look, correction=c).resize((tw, th))
                            sheet.paste(im, (j * (tw + 6), i * (th + 20) + 14))
                        dr.text((2, i * (th + 20) + 1), f"{x.asset_id}   original | injected cast red +8% blue -7% | cast and match (red {100 * (m.wb[0] / m.wb[1] - 1):+.0f}% blue {100 * (m.wb[2] / m.wb[1] - 1):+.0f}%)", fill=(230, 230, 230))
                    Path(a.assets).mkdir(parents=True, exist_ok=True)
                    sheet.save(Path(a.assets) / "stress_sheet.jpg", quality=88)
                    print("stress sheet", Path(a.assets) / "stress_sheet.jpg")

    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
