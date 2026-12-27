"""Export the edit database as a static review page: ``projects/<name>/review/``.

    review/index.html        the page (single file, inline CSS and JS, no server, opens from disk)
    review/snapshot.js       ``window.REVIEW_SNAPSHOT = {...}`` (a script, because browsers block fetch() on file://)
    review/snapshot.json     the same data for tools
    review/media/thumbs/     one JPEG per shot (a video's frame from the middle of its slice)
    review/media/full/       540p H.264 of each WHOLE video, with its own sound (shots play their slice from it)
    review/media/lib/        one 800 px (long side) JPEG per asset of the project (the Library's cards)
    review/media/view/       one 1600 px (long side) JPEG per photo (the Library's viewer; videos play their proxy)
    review/media/film/       540p H.264 proxy of each rendered run's master (the page's film player), cached by the master's size and mtime
    review/voice/            the narration cut into sentences and into each foreign-word use, as played in the film
    review/decisions.json    written by the page (never touched here)
    review/history/          every earlier decisions.json, append only (never touched here, see src/editorial/history.py)
    review/pron_requests/    the page writes re-render requests here
    review/pron_audio/       the voice renderer writes its answers here

Photos have no proxy file: the page animates their thumbnail with the shot's camera move for the shot's
duration (a preview of the move, not the exact render).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Union

from src.core import safety
from src.core.manifest import ProjectManifest
from src.editorial import decisions as D
from src.editorial import versions as VN
from src.editorial.db import connect, current_run, db_path, jload, now_iso
from src.ingest import raw

logger = logging.getLogger(__name__)

APP_FILE = Path(__file__).parent / "app" / "index.html"
SNAPSHOT_VERSION = 1
THUMB_PX = 800
PROXY_HEIGHT = 540
LIB_THUMB_PX = 800   # the long side of the Library's card pictures
LIB_VIEW_PX = 1600   # the long side of a photo as the Library's viewer shows it (loaded only in the viewer)


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def _key(*parts) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:8]


def _stat_sig(path: str) -> str:
    try:
        st = Path(path).stat()
        sig = f"{st.st_size}-{st.st_mtime_ns}"
    except OSError:
        return "missing"
    return sig + (f"-raw{raw.cache_signature(path)}" if raw.is_raw(path) else "")   # a RAW developer change re-makes the thumbnails


# ------------------------------------------------------------------------ media

def _still_thumb(src: str, out: Path, px: int) -> None:
    """DNG through the Core Image RAW developer (src.ingest.raw); HEIC and JPEG through ImageIO (oriented),
    falling back to Pillow, then to macOS ``sips``."""
    if raw.is_raw(src):
        raw.write_thumbnail(src, out, px, quality=80)
        return
    try:
        _imageio_thumb(src, out, px)
        return
    except Exception as e:
        logger.debug("ImageIO thumbnail failed for %s: %s", src, e)
    try:
        from PIL import Image, ImageOps
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except Exception:
            pass
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((px, px))
            im.save(out, "JPEG", quality=80)
        return
    except Exception as e:
        logger.debug("Pillow thumbnail failed for %s: %s", src, e)
    r = safety.run(["sips", "-s", "format", "jpeg", "-Z", str(px), src, "--out", str(out)], capture_output=True, text=True)
    if r.returncode != 0 or not out.exists():
        raise RuntimeError("no decoder could make a thumbnail")


_QUARTZ_PRIMED = False


def _prime_quartz() -> None:
    """pyobjc loads framework symbols lazily, which is not thread safe: touch them once before the pool starts."""
    global _QUARTZ_PRIMED
    if _QUARTZ_PRIMED:
        return
    try:
        import Quartz
        from Foundation import NSURL  # noqa: F401
        for n in ("CGImageSourceCreateWithURL", "CGImageSourceCreateThumbnailAtIndex", "CGImageDestinationCreateWithURL", "CGImageDestinationAddImage",
                  "CGImageDestinationFinalize", "kCGImageSourceCreateThumbnailFromImageAlways", "kCGImageSourceCreateThumbnailWithTransform",
                  "kCGImageSourceThumbnailMaxPixelSize", "kCGImageSourceShouldCacheImmediately", "kCGImageDestinationLossyCompressionQuality"):
            getattr(Quartz, n)
    except Exception:
        pass
    _QUARTZ_PRIMED = True


def _imageio_thumb(src: str, out: Path, px: int) -> None:
    import Quartz
    from Foundation import NSURL
    s = Quartz.CGImageSourceCreateWithURL(NSURL.fileURLWithPath_(src), None)
    if s is None:
        raise RuntimeError("ImageIO cannot open the file")
    im = Quartz.CGImageSourceCreateThumbnailAtIndex(s, 0, {
        Quartz.kCGImageSourceCreateThumbnailFromImageAlways: True, Quartz.kCGImageSourceCreateThumbnailWithTransform: True,
        Quartz.kCGImageSourceThumbnailMaxPixelSize: px, Quartz.kCGImageSourceShouldCacheImmediately: True})
    if im is None:
        raise RuntimeError("ImageIO thumbnail failed")
    dest = Quartz.CGImageDestinationCreateWithURL(NSURL.fileURLWithPath_(str(out)), "public.jpeg", 1, None)
    Quartz.CGImageDestinationAddImage(dest, im, {Quartz.kCGImageDestinationLossyCompressionQuality: 0.8})
    if not Quartz.CGImageDestinationFinalize(dest):
        raise RuntimeError("cannot write thumbnail")


_HDR_VF = "scale=in_color_matrix=bt2020:flags=bilinear,eq=contrast=1.12:saturation=1.3:gamma=0.9"  # crude, preview only


def _video_thumb(src: str, out: Path, at: float, px: int, hdr: bool) -> None:
    vf = f"scale=w='if(gt(iw,ih),min({px},iw),-2)':h='if(gt(iw,ih),-2,min({px},ih))'" + ("," + _HDR_VF if hdr else "")   # the long side is capped, so a portrait clip is not 1422 px tall
    r = safety.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{max(at, 0):.3f}", "-i", src, "-map", "0:v:0", "-frames:v", "1", "-vf", vf, "-q:v", "4", str(out)],
                   capture_output=True, text=True, timeout=120)
    if r.returncode != 0 or not out.exists():
        r = safety.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-map", "0:v:0", "-frames:v", "1", "-vf", vf, "-q:v", "4", str(out)],
                       capture_output=True, text=True, timeout=120)  # a seek past a short file: take the first frame
    if r.returncode != 0 or not out.exists():
        raise RuntimeError(r.stderr[-200:] or "no frame produced")


def _video_proxy(src: str, out: Path, start: float, dur: Optional[float], hdr: bool) -> None:
    vf = f"scale=-2:{PROXY_HEIGHT}" + (":in_color_matrix=bt2020," + _HDR_VF.split(",", 1)[1] if hdr else "") + ",format=yuv420p"
    tmp = out.with_name(out.stem + ".tmp.mp4")
    base = ["ffmpeg", "-y", "-v", "error"] + (["-ss", f"{max(start, 0):.3f}"] if start else []) + (["-t", f"{dur:.3f}"] if dur else []) + [
            "-i", src, "-map", "0:v:0", "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "30", "-g", "15", "-pix_fmt", "yuv420p"]
    tail = ["-movflags", "+faststart", str(tmp)]
    err = ""
    # iPhone files carry extra data/audio streams ffmpeg cannot decode: try each real audio stream, then picture only
    for audio in (["-map", "0:a:0?", "-c:a", "aac", "-b:a", "48k", "-ac", "1"], ["-map", "0:a:1?", "-c:a", "aac", "-b:a", "48k", "-ac", "1"], ["-an"]):
        r = safety.run(base + audio + tail, capture_output=True, text=True, timeout=300)
        if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 1000:
            tmp.replace(out)
            return
        err = r.stderr[-200:]
        tmp.unlink(missing_ok=True)
    raise RuntimeError(err or "ffmpeg produced no output")


def _film_proxy_path(out: Path, master: Path) -> Path:
    """The film player's proxy of one master: named by the master's file name and keyed by its path, size and mtime."""
    return out / "media" / "film" / f"{_safe(master.stem)}-{_key(master, _stat_sig(str(master)), PROXY_HEIGHT, 'film')}.mp4"


def _film_proxy(src: str, out: Path) -> None:
    """540p H.264 with stereo AAC (the score matters here, unlike the per-clip proxies). A keyframe every second keeps seeking quick."""
    tmp = out.with_name(out.stem + ".tmp.mp4")
    r = safety.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-map", "0:v:0", "-map", "0:a:0?", "-vf", f"scale=-2:{PROXY_HEIGHT},format=yuv420p",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-g", "30", "-keyint_min", "30", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "96k", "-ac", "2", "-map_metadata", "-1", "-map_chapters", "-1", "-movflags", "+faststart", str(tmp)],
                   capture_output=True, text=True, timeout=3600)
    if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size < 1000:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(r.stderr[-200:] or "ffmpeg produced no film proxy")
    tmp.replace(out)


def _audio_cut(src: str, out: Path, start: float, end: float) -> None:
    tmp = out.with_suffix(".tmp.m4a")
    r = safety.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{max(start, 0):.3f}", "-t", f"{max(end - start, 0.2):.3f}", "-i", src,
                    "-vn", "-ac", "1", "-c:a", "aac", "-b:a", "72k", str(tmp)], capture_output=True, text=True, timeout=120)
    if r.returncode != 0 or not tmp.exists():
        raise RuntimeError(r.stderr[-200:])
    tmp.replace(out)


# --------------------------------------------------------------------- snapshot

def _rows(conn, sql, *args):
    return [dict(r) for r in conn.execute(sql, args)]


def _run_list(conn, title: str, project_id: Optional[str] = None) -> List[dict]:
    """Every run with its version facts (src/editorial/versions.py): the page groups, folds and marks them from these fields."""
    rows = _rows(conn, "SELECT * FROM runs ORDER BY built_at")
    cl = {c["run_id"]: c for c in VN.classify(rows, title, project_id=project_id, main_stem=VN.project_main_stem(conn))}
    out = []
    for r in rows:
        c = cl[r["run_id"]]
        out.append({"id": r["run_id"], "label": c["name"], "stored_label": r["label"] or "", "kind": r["kind"] or "render", "duration": r["duration_sec"], "shots": r["shot_count"],
                    "built_at": r["built_at"], "created_at": r["created_at"], "version": c["version"], "lineage": c["lineage"], "group": c["group"], "file": c["file"],
                    "superseded": c["superseded"], "superseded_why": c["superseded_why"], "current_film": c["current_film"], "latest_plan": c["latest_plan"]})
    return out


def annotate_versions(conn, snaps: Dict[str, dict], cur_id: str, explicit: bool = False, say=print) -> Optional[dict]:
    """Version facts the page needs beyond each snapshot's run list: the compare tab's version names, each run's one-line
    summary against the film before it (``vs_film``), and the run the page opens on (None for an explicit run export)."""
    from src.editorial import compare as CP

    names = {r2["id"]: r2["label"] for r2 in snaps[cur_id]["runs"]}
    cls = VN.classify(_rows(conn, "SELECT * FROM runs ORDER BY built_at"), snaps[cur_id]["project"]["title"], project_id=snaps[cur_id]["project"]["id"], main_stem=VN.project_main_stem(conn))
    for rid, sn in snaps.items():   # the one-line summary next to the version picker: this run against the film before it
        pf = VN.previous_film(cls, rid)
        if pf is not None:
            try:
                diff = CP.compare_runs(conn, pf["run_id"], rid)
            except Exception as e:
                say(f"  warning: {pf['run_id']} against {rid} not summarised: {type(e).__name__} {e}")
                continue
            sn["vs_film"] = VN.summarize_diff(diff, pf["run_id"], pf["name"])
            sn["compare"] = diff   # the compare tab opens on the same pair as the summary line, with full reasons
    for rid, sn in snaps.items():   # the compare tab names its two runs with the version names too
        cmpd = sn.get("compare")
        if cmpd:
            cmpd["a"]["label"], cmpd["b"]["label"] = names.get(cmpd["a"]["id"], cmpd["a"]["label"]), names.get(cmpd["b"]["id"], cmpd["b"]["label"])
    return None if explicit else VN.default_view(cls)


def build_snapshot(conn, project_root: Path, run_id: str, media: Dict[str, Dict[str, str]], voice: Dict[str, str]) -> dict:
    run = dict(conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone())
    try:
        manifest = ProjectManifest.load(project_root)
        people, title, cast = manifest.people, manifest.title, manifest.cast
    except Exception:
        people, title, cast = {}, run.get("label") or "", []
    assets = {r["asset_id"]: r for r in _rows(conn, "SELECT * FROM assets")}
    sents: Dict[str, List[dict]] = {}
    for r in _rows(conn, "SELECT * FROM sentences WHERE run_id=? ORDER BY chapter_id, idx", run_id):
        sents.setdefault(r["chapter_id"], []).append({
            "idx": r["idx"], "text": r["text"], "spoken": r["spoken_text"], "start": r["start"], "end": r["end"], "heard": r["heard_text"],
            "ratio": r["match_ratio"], "words": jload(r["words"], []), "audio": voice.get(f"s/{r['chapter_id']}/{r['idx']}"),
            "match": jload(r["meta"])})
    chapters = []
    for c in _rows(conn, "SELECT * FROM chapters WHERE run_id=? ORDER BY ord", run_id):
        chapters.append({"id": c["chapter_id"], "ord": c["ord"], "kind": c["kind"], "title": c["title"], "kicker": c["card_kicker"],
                         "card_title": c["card_title"], "subtitle": c["card_subtitle"], "tl_start": c["tl_start"], "tl_end": c["tl_end"],
                         "vo_start": c["vo_start"], "vo_dur": c["vo_dur"], "script": c["script"], "spoken_script": c["spoken_script"],
                         "heard": c["vo_heard"], "map": jload(c["map_json"]), "sentences": sents.get(c["chapter_id"], [])})
    segs: Dict[str, List[dict]] = {}
    for r in _rows(conn, "SELECT * FROM dialogue_segments ORDER BY asset_id, idx"):
        segs.setdefault(r["asset_id"], []).append(r)
    transcribed = {r["asset_id"]: r for r in _rows(conn, "SELECT * FROM transcribed_assets")}
    sd: Dict[tuple, dict] = {(r["clip_id"], r["seg_idx"]): r for r in _rows(conn, "SELECT * FROM shot_dialogue WHERE run_id=?", run_id)}
    shots = []
    for s in _rows(conn, "SELECT * FROM shots WHERE run_id=? ORDER BY ord", run_id):
        a = assets.get(s["asset_id"], {})
        dlg = []
        for r in segs.get(s["asset_id"], []):
            link = sd.get((s["clip_id"], r["idx"]))
            dlg.append({"idx": r["idx"], "start": r["start"], "end": r["end"], "text": r["text"], "conf": bool(r["confident"]),
                        "nsp": r["no_speech_prob"], "overlap": link["overlap_sec"] if link else 0, "inside": bool(link and link["inside"]),
                        "used": bool(link and link["used"]), "words": [[w[0], w[1], w[2]] for w in jload(r["words"], [])]})
        m = media.get(s["clip_id"], {})
        alts = []
        for alt in jload(s["alternatives"], []):
            o = alt if isinstance(alt, dict) else {"asset_id": str(alt)}
            aa = assets.get(o.get("asset_id"), {})
            alts.append({**o, "type": aa.get("media_type"), "camera": aa.get("camera"), "agent_stars": aa.get("agent_stars"),
                         "captured": aa.get("captured_at"), "thumb": (media.get("alt:" + str(o.get("asset_id"))) or {}).get("thumb")})
        shots.append({
            "id": s["clip_id"], "ord": s["ord"], "group": s["group_id"], "section": s["section"], "asset": s["asset_id"], "type": s["media_type"],
            "kind": s["shot_kind"], "camera": a.get("camera"), "captured": a.get("captured_at"), "gps": [a["gps_lat"], a["gps_lon"]] if a.get("gps_lat") is not None else None,
            "gps_inferred": bool(a.get("gps_inferred")), "w": a.get("width"), "h": a.get("height"), "src_dur": a.get("duration_sec"),
            "src_in": s["src_in"], "src_out": s["src_out"], "tl_in": s["tl_in"], "tl_out": s["tl_out"], "dur": s["duration"], "motion": s["motion"],
            "transition": s["transition_in"], "breathing": bool(s["is_breathing"]), "thumb": m.get("thumb"), "proxy": m.get("proxy"),
            "original": Path(a["path"]).resolve().as_uri() if a.get("path") else None, "path": a.get("path"),
            "agent_stars": a.get("agent_stars"), "file_rating": a.get("file_rating"), "rating_source": a.get("rating_source"),
            "reasons": jload(s["reasons"], []), "scores": jload(s["scores"], {}), "alternatives": alts,
            "matched_sentence": jload(s["matched_sentence"]), "planner_decision": bool(s["decision_json"]),
            "sharp": a.get("sharpness"), "faces": a.get("faces"), "face_area": a.get("face_area"), "fps": a.get("fps"), "slowmo": a.get("slowmo"),
            "hdr": bool(a.get("is_hdr")), "speech": s["speech_in_slice"],
            "extra": jload(s["extra"], {}), "transcribed": s["asset_id"] in transcribed, "lang": (transcribed.get(s["asset_id"]) or {}).get("language"), "dialogue": dlg})
    by_pair: Dict[str, List[str]] = {}
    for sh in shots:
        pid = (sh["extra"] or {}).get("pair_id")
        if pid:
            by_pair.setdefault(pid, []).append(sh["id"])
    for sh in shots:
        pid = (sh["extra"] or {}).get("pair_id")
        sh["pair_partner"] = next((x for x in by_pair.get(pid, []) if x != sh["id"]), None) if pid else None
    uses: Dict[str, List[dict]] = {}
    sent_text = {(c["id"], s["idx"]): s["text"] for c in chapters for s in c["sentences"]}
    for u in _rows(conn, "SELECT * FROM word_uses WHERE run_id=? ORDER BY start", run_id):
        uses.setdefault(u["word"], []).append({"chapter": u["chapter_id"], "sent": u["sent_idx"], "t0": u["tok_start"], "t1": u["tok_end"],
                                               "surface": u["surface"], "heard": u["heard"], "start": u["start"], "end": u["end"],
                                               "clip": voice.get(f"w/{u['word']}/{u['chapter_id']}/{u['sent_idx']}/{u['tok_start']}")})
    lexicon = []
    for r in _rows(conn, "SELECT * FROM lexicon ORDER BY (status='approved'), word"):
        us = uses.get(r["word"], [])
        carrier = ""
        if us:
            t = sent_text.get((us[0]["chapter"], us[0]["sent"]), "")
            carrier = re.sub(re.escape(us[0]["surface"]), "{word}", t, count=1, flags=re.I) if t else ""
        lexicon.append({"key": r["word"], "word": r["display_word"], "language": r["language"], "ipa": r["ipa"], "respelling": r["respelling"],
                        "alternatives": jload(r["alternatives"], []), "status": r["status"], "notes": r["notes"], "source": r["source"],
                        "updated_at": r["updated_at"], "uses": us, "carrier": carrier or "Today we are in {word}."})

    # decisions: the database state overlaid with whatever the page last saved (and maybe nobody ingested yet)
    state = D.load_state(conn)
    lex_edits: dict = {}
    dj = project_root / "review" / "decisions.json"
    if dj.exists():
        try:
            doc = json.loads(dj.read_text(encoding="utf-8"))
            state, _ = D.merge(state, doc)
            lex_edits = doc.get("lexicon") or {}
        except Exception as e:
            logger.warning("ignoring unreadable %s: %s", dj, e)
    snapshot_id = _key(run_id, run["built_at"], now_iso())
    decisions = D.state_to_doc(state, project_root.name, run_id, snapshot_id)
    decisions["lexicon"] = lex_edits

    total = run["duration_sec"] or max((s["tl_out"] for s in shots), default=0.0)
    vo_sec = sum((c["vo_dur"] or 0.0) for c in chapters)
    cams: Dict[str, dict] = {}
    for s in shots:
        c = cams.setdefault(s["camera"] or "unknown", {"model": s["camera"] or "unknown", "person": people.get(s["camera"] or "", ""), "seconds": 0.0, "shots": 0})
        c["seconds"] += s["dur"]
        c["shots"] += 1
    tdur = sum(s["dur"] for s in shots) or 1.0
    for c in cams.values():
        c["share"] = round(c["seconds"] / tdur, 4)
    run["label"] = VN.display_name(run["run_id"], run.get("kind"), run.get("label"), title)    # the version name, not the stored text (src/editorial/versions.py)
    return {
        "schema": "movie-maker.review-snapshot", "version": SNAPSHOT_VERSION, "snapshot_id": snapshot_id, "generated_at": now_iso(),
        "project": {"id": project_root.name, "title": title, "cast": cast, "people": people},
        "run": {**{k: run[k] for k in ("run_id", "label", "output_path", "duration_sec", "shot_count", "created_at", "built_at", "manifest_hash", "kind")},
                "notes": jload(run["notes_json"])},
        "runs": _run_list(conn, title, project_root.name),
        "totals": {"duration": total, "shots": len(shots), "vo_seconds": round(vo_sec, 2), "narration_fraction": round(vo_sec / total, 4) if total else 0,
                   "video_share": round(sum(s["dur"] for s in shots if s["type"] == "video") / tdur, 4), "mean_shot": round(tdur / max(1, len(shots)), 2)},
        "cameras": sorted(cams.values(), key=lambda c: -c["seconds"]), "chapters": chapters, "shots": shots, "lexicon": lexicon, "decisions": decisions,
        "renderer": {"requests_dir": "pron_requests", "audio_dir": "pron_audio"},
        "prerendered": _prerendered(project_root), "proposals": _proposals(project_root),
    }


def _prerendered(project_root: Path) -> dict:
    """The voice engine's pre-rendered word audio index (``pron_audio/index.json``), if it has made one."""
    p = project_root / "review" / "pron_audio" / "index.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except (OSError, ValueError):
        return {}


def _proposals(project_root: Path) -> Optional[dict]:
    """``review/proposals.json`` as the page shows it (Q6), or None. The page re-reads the file through the folder connection."""
    p = project_root / "review" / "proposals.json"
    try:
        doc = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except (OSError, ValueError) as e:
        logger.warning("ignoring unreadable %s: %s", p, e)
        return None
    return doc if isinstance(doc, dict) and doc.get("schema") == "movie-maker.review-proposals" else None


# ------------------------------------------------------------------------- main

def _full_proxy_path(out: Path, asset_id: str, path: str, sig: str) -> Path:
    """One 540p proxy per video asset (the whole clip): shots play their slice from it, the Library plays it all."""
    return out / "media" / "full" / f"{_safe(asset_id)}-{_key(path, sig, PROXY_HEIGHT, 'full')}.mp4"


def _plan_library(conn, out: Path, jobs: list, keep: Set[Path], proxies: bool) -> Dict[str, Dict[str, str]]:
    """A thumbnail and a full-clip proxy for every asset of the project, for the Library tab."""
    lib: Dict[str, Dict[str, str]] = {}
    for a in _rows(conn, "SELECT asset_id, path, media_type, duration_sec, is_hdr FROM assets"):
        if a["media_type"] == "other":  # sidecars and unsupported files are listed, with nothing to preview
            continue
        if not Path(a["path"]).exists():
            continue
        sig = _stat_sig(a["path"])
        f = out / "media" / "lib" / f"{_safe(a['asset_id'])}-{_key(a['path'], sig, LIB_THUMB_PX)}.jpg"
        lib[a["asset_id"]] = {"thumb": f"media/lib/{f.name}"}
        keep.add(f)
        if a["media_type"] != "video":
            v = out / "media" / "view" / f"{_safe(a['asset_id'])}-{_key(a['path'], sig, LIB_VIEW_PX)}.jpg"
            lib[a["asset_id"]]["view"] = f"media/view/{v.name}"
            keep.add(v)
            if not v.exists():
                jobs.append(("viewp", a["asset_id"], lambda a=a, v=v: _still_thumb(a["path"], v, LIB_VIEW_PX), v))
        if not f.exists():
            if a["media_type"] == "video":
                jobs.append(("thumbv", a["asset_id"], lambda a=a, f=f: _video_thumb(a["path"], f, min(1.0, (a["duration_sec"] or 2) / 2), LIB_THUMB_PX, bool(a["is_hdr"])), f))
            else:
                jobs.append(("thumbp", a["asset_id"], lambda a=a, f=f: _still_thumb(a["path"], f, LIB_THUMB_PX), f))
        if a["media_type"] == "video":
            p = _full_proxy_path(out, a["asset_id"], a["path"], sig)
            if proxies or p.exists():
                lib[a["asset_id"]]["proxy"] = f"media/full/{p.name}"
                keep.add(p)
            if proxies and not p.exists():
                jobs.append(("proxy", a["asset_id"], lambda a=a, p=p: _video_proxy(a["path"], p, 0.0, None, bool(a["is_hdr"])), p))
    return lib


def _plan_media(conn, run_id: str, out: Path, proxies: bool, keep: Set[Path], jobs: list, media: Dict[str, Dict[str, str]],
                voice: Dict[str, str]) -> None:
    """Queue thumbnails, proxies, voice cuts and alternative thumbnails for one run."""
    thumbs, prox, voice_dir = out / "media" / "thumbs", out / "media" / "proxy", out / "voice"
    shots = _rows(conn, "SELECT s.*, a.path, a.is_hdr FROM shots s JOIN assets a ON a.asset_id=s.asset_id WHERE s.run_id=? ORDER BY s.ord", run_id)
    for s in shots:
        sig = _stat_sig(s["path"])
        name = _safe(s["clip_id"])
        t = thumbs / f"{name}-{_key(s['path'], sig, s['src_in'], s['src_out'], THUMB_PX)}.jpg"
        m = media.setdefault(s["clip_id"], {})
        m["thumb"] = f"media/thumbs/{t.name}"
        keep.add(t)
        if not t.exists():
            if s["media_type"] == "video":
                jobs.append(("thumbv", s["clip_id"], lambda s=s, t=t: _video_thumb(s["path"], t, (s["src_in"] + s["src_out"]) / 2, THUMB_PX, bool(s["is_hdr"])), t))
            else:
                jobs.append(("thumbp", s["clip_id"], lambda s=s, t=t: _still_thumb(s["path"], t, THUMB_PX), t))
        if s["media_type"] == "video":
            p = _full_proxy_path(out, s["asset_id"], s["path"], sig)
            if proxies or p.exists():
                m["proxy"] = f"media/full/{p.name}"
                keep.add(p)
            if proxies and not p.exists():
                jobs.append(("proxy", s["asset_id"], lambda s=s, p=p: _video_proxy(s["path"], p, 0.0, None, bool(s["is_hdr"])), p))
        for alt in jload(s["alternatives"], []):  # alternatives the human can swap in
            aid = str(alt.get("asset_id") if isinstance(alt, dict) else alt)
            if "alt:" + aid in media:
                continue
            a = conn.execute("SELECT path, media_type, duration_sec, is_hdr FROM assets WHERE asset_id=?", (aid,)).fetchone()
            if a is None:
                continue
            f = thumbs / f"alt_{_safe(aid)}-{_key(a['path'], _stat_sig(a['path']), THUMB_PX)}.jpg"
            media["alt:" + aid] = {"thumb": f"media/thumbs/{f.name}"}
            keep.add(f)
            if not f.exists():
                if a["media_type"] == "video":
                    jobs.append(("thumbv", aid, lambda a=a, f=f: _video_thumb(a["path"], f, min(1.0, (a["duration_sec"] or 2) / 2), 480, bool(a["is_hdr"])), f))
                else:
                    jobs.append(("thumbp", aid, lambda a=a, f=f: _still_thumb(a["path"], f, 480), f))
    # narration cut into sentences and foreign-word uses, as the film (or the cached voiceover) plays them
    chap_audio = {c["chapter_id"]: (c["vo_path"], c["vo_start"]) for c in _rows(conn, "SELECT * FROM chapters WHERE run_id=?", run_id)}
    for s in _rows(conn, "SELECT * FROM sentences WHERE run_id=?", run_id):
        path, vstart = chap_audio.get(s["chapter_id"], (None, None))
        if not path or not Path(path).exists() or vstart is None:
            continue
        f = voice_dir / f"s_{_safe(s['chapter_id'])}_{s['idx']}-{_key(path, _stat_sig(path), s['start'] - vstart, s['end'] - vstart)}.m4a"
        voice[f"s/{s['chapter_id']}/{s['idx']}"] = f"voice/{f.name}"
        keep.add(f)
        if not f.exists():
            jobs.append(("voice", f.name, lambda path=path, f=f, s=s, v=vstart: _audio_cut(path, f, s["start"] - v - 0.1, s["end"] - v + 0.2), f))
    for u in _rows(conn, "SELECT * FROM word_uses WHERE run_id=?", run_id):
        path, vstart = chap_audio.get(u["chapter_id"], (None, None))
        if not path or not Path(path).exists() or vstart is None:
            continue
        f = voice_dir / f"w_{_safe(u['word'])}_{_safe(u['chapter_id'])}_{u['sent_idx']}_{u['tok_start']}-{_key(path, _stat_sig(path), u['start'] - vstart, u['end'] - vstart)}.m4a"
        voice[f"w/{u['word']}/{u['chapter_id']}/{u['sent_idx']}/{u['tok_start']}"] = f"voice/{f.name}"
        keep.add(f)
        if not f.exists():
            jobs.append(("voice", f.name, lambda path=path, f=f, u=u, v=vstart: _audio_cut(path, f, u["start"] - v - 0.35, u["end"] - v + 0.35), f))


def _motion_tag(a, motion: Optional[Dict[str, Optional[str]]]) -> Optional[str]:
    """``slowmo`` or ``timelapse`` for a video (the probed tag, else the database's slow-motion flag), None otherwise."""
    if a["media_type"] != "video":
        return None
    return (motion or {}).get(a["asset_id"]) or ("slowmo" if a["slowmo"] else None)


def build_library(conn, run_id: str, libmedia: Dict[str, Dict[str, str]], rows: List[dict], shake: Dict[str, dict], probe: Optional[Dict[str, float]] = None,
                  motion: Optional[Dict[str, Optional[str]]] = None) -> List[dict]:
    """One entry per asset of the project for the Library tab (status and reason come from ``library.compute_library``)."""
    assets = {r["asset_id"]: r for r in _rows(conn, "SELECT * FROM assets")}
    transcribed = {r["asset_id"]: r for r in _rows(conn, "SELECT * FROM transcribed_assets")}
    speech = {r["asset_id"] for r in _rows(conn, "SELECT DISTINCT asset_id FROM dialogue_segments WHERE confident=1")}
    out = []
    for r in rows:
        a = assets.get(r["asset_id"])
        if not a:
            continue
        m = libmedia.get(a["asset_id"], {})
        out.append({"id": a["asset_id"], "type": a["media_type"], "camera": a["camera"], "captured": a["captured_at"],
                    "gps": [a["gps_lat"], a["gps_lon"]] if a["gps_lat"] is not None else None, "gps_inferred": bool(a["gps_inferred"]),
                    "chapter": r["chapter"], "status": r["status"], "reason": r["reason"], "ref": r["ref"], "agent_stars": a["agent_stars"],
                    "file_rating": a["file_rating"], "dur": a["duration_sec"], "w": a["width"], "h": a["height"], "fps": a["fps"],
                    "slowmo": a["slowmo"], "motion": _motion_tag(a, motion), "thumb": m.get("thumb"), "view": m.get("view"), "proxy": m.get("proxy"), "original": Path(a["path"]).resolve().as_uri(), "other": a["media_type"] == "other",
                    "speech": (a["asset_id"] in speech) if a["asset_id"] in transcribed else (None if probe is None or probe.get(a["asset_id"]) is None else probe[a["asset_id"]] >= 0.2),
                    "speech_src": "transcript" if a["asset_id"] in transcribed else ("sound classifier" if probe and probe.get(a["asset_id"]) is not None else None),
                    "lang": (transcribed.get(a["asset_id"]) or {}).get("language"), "faces": a["faces"], "sharp": a["sharpness"],
                    "has_shake": a["asset_id"] in shake})
    out.sort(key=lambda x: (x["captured"] or "", x["id"]))
    return out


def _plan_film(conn, runs: List[str], out: Path, keep: Set[Path], jobs: list) -> Dict[str, Path]:
    """The film proxy of every rendered run whose master exists on disk (an unrendered plan, or a deleted master, has none)."""
    films: Dict[str, Path] = {}
    for rid in runs:
        r = conn.execute("SELECT kind, output_path FROM runs WHERE run_id=?", (rid,)).fetchone()
        if (r["kind"] or "render") != "render" or not r["output_path"] or not Path(r["output_path"]).is_file():
            continue
        master = Path(r["output_path"])
        p = _film_proxy_path(out, master)
        films[rid] = p
        keep.add(p)
        if not p.exists():
            jobs.append(("film", rid, lambda m=master, p=p: _film_proxy(str(m), p), p))
    return films


def _export_grade(conn, root: Path, out: Path, cur, say: Callable[[str], None], cache_dir: Optional[Path], measure: bool = True,
                  keep: Optional[Set[str]] = None, prune: bool = True) -> Optional[dict]:
    """The Grade tab's block for the current run (``src.editorial.grade``). A failure leaves the tab out and says why."""
    try:
        from src.core import config
        from src.editorial import grade as GR
        rows = _rows(conn, "SELECT s.*, a.path FROM shots s JOIN assets a ON a.asset_id=s.asset_id WHERE s.run_id=? ORDER BY s.ord", cur["run_id"])
        for r in rows:
            r["extra"] = jload(r["extra"], {})
        say("grade: before and after pictures, scopes and the automatic correction of each shot")
        return GR.export_grade(GR.shots_from_rows(rows), root, out, Path(cache_dir) if cache_dir else Path(config.CACHE_DIR),
                               master=cur["output_path"], say=say, measure=measure, keep=keep, prune=prune)
    except Exception as e:  # noqa: BLE001  the page works without the tab
        logger.warning("grade export failed: %s", e, exc_info=True)
        say(f"  warning: the Grade tab was not made: {type(e).__name__} {e}")
        return None


def export_review(project_root: Union[str, Path], run_id: Optional[str] = None, proxies: bool = True, workers: int = 6,
                  library: bool = True, library_proxies: bool = True, film: bool = True, say: Callable[[str], None] = print,
                  grade: bool = False, cache_dir: Optional[Path] = None, grade_measure: bool = True) -> Path:
    """Export every run in the database (``run_id`` picks which one the page opens on).

    ``film`` makes the 540p proxy of each rendered run's master for the page's film player (skipped quietly when a run has no master).
    ``grade`` (off here so a test never touches the real caches; on for `review export` and `iterate`) makes the Grade tab's files for the current run (before and after pictures, scopes, the automatic correction; cached);
    ``cache_dir`` is where the render keeps its shot measurements (default ``CACHE_DIR``); ``grade_measure`` false uses only the measurements already there (a plan-only
    iterate renders nothing and must stay cheap: a shot without one shows as "not measured yet")."""
    root = Path(project_root)
    if root.is_file():
        root = root.parent
    conn = connect(db_path(root))
    try:
        cur = (conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone() if run_id else current_run(conn))
        if cur is None:
            raise RuntimeError("the database has no run yet: run `movie-maker review build` first")
        out = safety.assert_not_in_media(root / "review")
        for d in (out / "media" / "thumbs", out / "media" / "full", out / "media" / "lib", out / "media" / "view", out / "media" / "film", out / "voice", out / "pron_requests", out / "pron_audio"):
            d.mkdir(parents=True, exist_ok=True)
        runs = [r["run_id"] for r in conn.execute("SELECT run_id FROM runs ORDER BY built_at")]
        keep: Set[Path] = set()
        jobs: list = []
        per_run = {}
        for rid in runs:
            media: Dict[str, Dict[str, str]] = {}
            voice: Dict[str, str] = {}
            _plan_media(conn, rid, out, proxies, keep, jobs, media, voice)
            per_run[rid] = (media, voice)
        libmedia = _plan_library(conn, out, jobs, keep, proxies and library_proxies) if library else {}
        films = _plan_film(conn, runs, out, keep, jobs) if film else {}
        jobs.sort(key=lambda j: j[0] != "film")  # the long encodes start first
        seen, unique = set(), []
        for j in jobs:  # the same file may be wanted by two runs
            if j[3] not in seen:
                seen.add(j[3])
                unique.append(j)
        _prime_quartz()
        say(f"exporting {len(runs)} run(s): {len(unique)} media files to make")
        failures: List[str] = []

        def run_job(j):
            try:
                j[2]()
                return None
            except Exception as e:
                return f"{j[0]} {j[1]}: {type(e).__name__} {e}"

        with ThreadPoolExecutor(workers) as ex:
            for i, res in enumerate(ex.map(run_job, unique), 1):
                if res:
                    failures.append(res)
                if i % 25 == 0:
                    say(f"  {i}/{len(unique)}")
        for f in failures[:10]:
            say(f"  warning: {f}")
        legacy = out / "media" / "proxy"  # per-slice proxies of the first version
        if legacy.is_dir():
            shutil.rmtree(legacy)
        for d in [out / "media" / "thumbs", out / "voice"] + ([out / "media" / "full"] if proxies and library_proxies else []) + ([out / "media" / "lib", out / "media" / "view"] if library else []) + ([out / "media" / "film"] if film else []):
            for f in d.iterdir():  # prune generated files that no run refers to any more
                if f not in keep and f.is_file():
                    f.unlink()

        from src.editorial.ingest import _mirror_lexicon
        _mirror_lexicon(conn, root)  # lexicon.yaml may have changed since the build (voice tools, ingest)
        from src.editorial import shake as SH
        from src.editorial.library import compute_library
        shake_all = {r["asset_id"]: s2 for r in _rows(conn, "SELECT asset_id, path FROM assets WHERE media_type='video'") if (s2 := SH.series(r["path"]))}
        for lm in libmedia.values():
            for k2 in ("thumb", "view", "proxy"):
                if k2 in lm and not (out / lm[k2]).exists():
                    del lm[k2]
        from src.editorial.library import speech_probe
        untranscribed = {r["asset_id"]: r["path"] for r in _rows(conn, "SELECT asset_id, path FROM assets WHERE media_type='video' AND asset_id NOT IN (SELECT asset_id FROM transcribed_assets)")}
        probe = speech_probe(untranscribed, say=say) if library else {}
        from src.editorial.library import motion_tags
        motion = motion_tags({r["asset_id"]: r["path"] for r in _rows(conn, "SELECT asset_id, path FROM assets WHERE media_type='video'")}, say=say) if library else {}
        from src.editorial import storyview as SV
        story_all = SV.story_snapshot(root)
        if story_all:
            story_all["score_plots"] = SV.score_plots(root, out / "score")

        def card_prev(snap):
            bgs = {}
            for sh in snap["shots"]:
                if sh["group"] not in bgs and sh.get("thumb") and (out / sh["thumb"]).exists():
                    bgs[sh["group"]] = str(out / sh["thumb"])
            return SV.render_card_previews(root, out / "cards", bgs, say=say)
        snaps = {}
        try:
            palette = ProjectManifest.load(root).music.palette
        except Exception:
            palette = None
        say("library: working out why each asset is or is not in each cut")
        for rid in runs:
            media, voice = per_run[rid]
            for sh in media.values():  # drop references to files that failed to render
                for k2 in ("thumb", "proxy"):
                    if k2 in sh and not (out / sh[k2]).exists():
                        del sh[k2]
            voice = {k2: v for k2, v in voice.items() if (out / v).exists()}
            snaps[rid] = build_snapshot(conn, root, rid, media, voice)
            snaps[rid]["library"] = build_library(conn, rid, libmedia, compute_library(conn, root, rid, say), shake_all, probe, motion)
            snaps[rid]["shake"] = shake_all
            snaps[rid]["shake_ref"], snaps[rid]["shaky_at"] = SH.shake_ref(), SH.shaky_at()
            snaps[rid]["story"] = story_all
            fp = films.get(rid)
            if fp is not None and fp.exists():  # the film player and its lanes appear only when a proxy of the master exists
                from src.editorial.lanes import run_lanes
                row = dict(conn.execute("SELECT * FROM runs WHERE run_id=?", (rid,)).fetchone())
                lanes = run_lanes(row, root, palette, snaps[rid]["shots"])
                for w in lanes.pop("warnings"):
                    say(f"  warning: {rid}: {w}")
                snaps[rid]["film"] = {"src": f"media/film/{fp.name}", "duration": row["duration_sec"], "bytes": fp.stat().st_size}
                snaps[rid]["lanes"] = lanes
        from src.editorial import compare as CP
        for rid in runs:   # Q4: the diff of each run against the one built before it (annotate_versions swaps in the film before it when there is one), and which runs have a film (the page diffs other pairs itself)
            prev = CP.previous_run_id(conn, rid)
            if prev is not None:
                try:
                    snaps[rid]["compare"] = CP.compare_runs(conn, prev, rid)
                except Exception as e:
                    say(f"  warning: {prev} against {rid} not compared: {type(e).__name__} {e}")
            for r2 in snaps[rid]["runs"]:
                r2["film"] = bool(snaps.get(r2["id"], {}).get("film"))
        dflt = annotate_versions(conn, snaps, cur["run_id"], explicit=bool(run_id), say=say)
        first = snaps[cur["run_id"]]
        if grade:
            # the Grade tab belongs to the run on screen: the database's current run and, when the page opens on another one
            # (the latest plan, say), that run too, so its tab exists and a saved grade is recorded against it
            # one shared keep set and one prune at the end: each run's own prune would delete the other run's files
            from src.editorial import grade as GR
            gkeep: Set[str] = set()
            gids = list(dict.fromkeys([cur["run_id"]] + ([dflt["run"]] if dflt and dflt["run"] in snaps else [])))
            made = 0
            for gid in gids:
                g = _export_grade(conn, root, out, cur if gid == cur["run_id"] else conn.execute("SELECT * FROM runs WHERE run_id=?", (gid,)).fetchone(),
                                  say, cache_dir, grade_measure, keep=gkeep, prune=False)
                if g is not None:
                    snaps[gid]["grade"] = g
                    made += 1
            if made == len(gids):          # a run whose grade failed left no names to keep: prune nothing then
                GR.prune_dir(out, gkeep)
        if story_all:
            story_all["cards"] = card_prev(first)  # one set of real renders (over the current run's first shot of each chapter)
        (out / "snapshot.json").write_text(json.dumps(first, ensure_ascii=False), encoding="utf-8")
        (out / "snapshot.js").write_text("window.REVIEW_SNAPSHOTS = " + json.dumps(snaps, ensure_ascii=False) + ";\nwindow.REVIEW_CURRENT = "
                                         + json.dumps(cur["run_id"]) + ";\nwindow.REVIEW_DEFAULT = " + json.dumps(dflt) + ";\n", encoding="utf-8")
        shutil.copyfile(APP_FILE, out / "index.html")
        say(f"review page: {out / 'index.html'}")
        return out / "index.html"
    finally:
        conn.close()
