"""The media library: every asset of the project and why it is, or is not, in a run's cut.

Statuses (``library.status``): ``in_cut``, ``never`` (the plan honoured a never-use), ``excluded`` (manifest
pattern or outside the project's map region), ``junk`` (curation: sign, document, screenshot, ...),
``near_duplicate`` (curation kept a sibling), ``sidecar`` / ``companion`` / ``unsupported`` (files in the media folder that are not assets: edit data, the video half of a Live Photo, other types), ``out_of_focus`` (the plan's focus gate), ``moment`` (same moment
as a shot already in the cut, so the per-moment cap dropped it; derived with the planner's own limits) and
``unused`` (kept by every gate, but the planner chose other footage).

Sources: the manifest, the curation filter (cached analysis, the same call the planner makes), the planner's
notes stored with a plan run, and the run's shots.
"""

from __future__ import annotations

import fnmatch
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from src.core.manifest import ProjectManifest, haversine_km
from src.core.models import MediaAsset, MediaType
from src.editorial.db import jload

logger = logging.getLogger(__name__)

STATUSES = ("in_cut", "unused", "moment", "out_of_focus", "near_duplicate", "junk", "excluded", "never", "sidecar", "companion", "unsupported")


def _moment_limits():
    try:
        from src.director import planner
        return float(planner.MOMENT_SEC), float(planner.MOMENT_KM)
    except Exception:
        return 180.0, 0.15


def _pool_from_db(conn) -> Dict[str, MediaAsset]:
    """The project's assets as the planner saw them (the database holds the whole pool, filled at build time)."""
    pool: Dict[str, MediaAsset] = {}
    for r in conn.execute("SELECT * FROM assets WHERE COALESCE(media_type, '') != 'other'"):
        try:
            pool[r["asset_id"]] = MediaAsset(
                id=r["asset_id"], file_path=r["path"], media_type=MediaType(r["media_type"] or "photo"), camera_model=r["camera"],
                created_at=datetime.fromisoformat(r["captured_at"]) if r["captured_at"] else None, gps_lat=r["gps_lat"], gps_lon=r["gps_lon"],
                gps_inferred=bool(r["gps_inferred"]), width=r["width"] or 1920, height=r["height"] or 1080, duration_sec=r["duration_sec"] or 0.0,
                is_hdr=bool(r["is_hdr"]))
        except Exception as e:
            logger.debug("asset %s skipped: %s", r["asset_id"], e)
    try:
        from src.curate.scorer import MediaScorer
        MediaScorer().score_assets(list(pool.values()))  # sets the best sub-clip the curation cache is keyed on
    except Exception:
        pass
    return pool


def compute_library(conn, project_root: Path, run_id: str, say=lambda m: None) -> List[dict]:
    manifest = ProjectManifest.load(project_root)
    pool = _pool_from_db(conn)
    run = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
    notes = jload(run["notes_json"], {}) if run else {}
    cut: Dict[str, dict] = {}
    for r in conn.execute("SELECT asset_id, clip_id, group_id, tl_in FROM shots WHERE run_id=?", (run_id,)):
        cut.setdefault(r["asset_id"], dict(r))
    ch_title = {r["chapter_id"]: r["title"] for r in conn.execute("SELECT chapter_id, title FROM chapters WHERE run_id=?", (run_id,))}

    def chapter_of(a) -> Optional[str]:
        for c in manifest.chapters:
            try:
                if c.match.matches(a):
                    return c.id
            except Exception:
                continue
        return None

    status: Dict[str, tuple] = {}
    candidates = []
    for a in pool.values():
        if a.star_rating < 1.0 and a.rating_reasons and a.rating_reasons[0].startswith("Disqualified"):
            status[a.id] = ("junk", "excluded as junk: " + a.rating_reasons[0].replace("Disqualified: ", ""), None)
            continue
        pat = next((p for p in manifest.exclude if fnmatch.fnmatch(a.id, p)), None)
        if pat:
            status[a.id] = ("excluded", f"excluded by the manifest (pattern {pat})", None)
        elif manifest.region is not None and not manifest.region.contains(a):
            status[a.id] = ("excluded", "outside the project's map region", None)
        else:
            candidates.append(a)
    try:
        from src.curate.dedupe import filter_assets
        _, rep = filter_assets(candidates)
        for j in rep.junk:
            lab = ", ".join(l for l, _ in (j.labels or [])[:2])
            status[j.asset_id] = ("junk", f"excluded as junk: {j.reason}" + (f" ({lab})" if lab else ""), None)
        for g in rep.groups:
            for d in g.dropped:
                status.setdefault(d, ("near_duplicate", f"near-duplicate of {g.kept[0]}", g.kept[0]))
    except Exception as e:
        say(f"  curation report unavailable ({e}); junk and near-duplicates are not labelled")
    focus_out, never = set(notes.get("focus_out") or []), set(notes.get("never") or [])
    sec, km = _moment_limits()
    cut_assets = [pool[a] for a in cut if a in pool and pool[a].created_at]

    def same_moment(a) -> Optional[str]:
        if not a.created_at:
            return None
        for c in cut_assets:
            if abs((a.created_at - c.created_at).total_seconds()) > sec:
                continue
            if None not in (a.gps_lat, a.gps_lon, c.gps_lat, c.gps_lon) and haversine_km(a.gps_lat, a.gps_lon, c.gps_lat, c.gps_lon) > km:
                continue
            return c.id
        return None

    rows: List[dict] = []
    for r in conn.execute("SELECT asset_id, agent_reasons FROM assets WHERE media_type='other' ORDER BY asset_id"):
        kind, why = (jload(r["agent_reasons"], []) + ["unsupported", ""])[:2]
        rows.append({"asset_id": r["asset_id"], "status": kind if kind in STATUSES else "unsupported", "reason": why, "ref": None, "chapter": None})
    for a in pool.values():
        chap = cut[a.id]["group_id"] if a.id in cut else chapter_of(a)
        if a.id in cut:
            c = cut[a.id]
            st = ("in_cut", f"in the cut at {int(c['tl_in'] // 60)}:{c['tl_in'] % 60:04.1f}" + (f", {ch_title.get(chap, chap)}" if chap else ""), c["clip_id"])
        elif a.id in never:
            st = ("never", "never use (your decision, honoured by the plan)", None)
        elif a.id in status:
            st = status[a.id]
        elif a.id in focus_out:
            st = ("out_of_focus", "out of focus: dropped by the plan's focus gate", None)
        else:
            m = same_moment(a)
            if m:
                st = ("moment", f"same moment as {m}, already in the cut (the planner keeps at most a couple of shots per moment)", m)
            else:
                st = ("unused", "kept by every gate, but the planner chose other footage" + (f" for {ch_title.get(chap, chap)}" if chap else " (no chapter claims it)"), None)
        rows.append({"asset_id": a.id, "status": st[0], "reason": st[1], "ref": st[2], "chapter": chap})
    conn.execute("BEGIN")
    try:
        conn.execute("DELETE FROM library WHERE run_id=?", (run_id,))
        conn.executemany("INSERT INTO library(run_id, asset_id, status, reason, ref_asset, chapter_id) VALUES (?,?,?,?,?,?)",
                         [(run_id, r["asset_id"], r["status"], r["reason"], r["ref"], r["chapter"]) for r in rows])
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return rows


def speech_probe(videos: Dict[str, str], cache_file: Optional[Path] = None, say=lambda m: None) -> Dict[str, Optional[float]]:
    """Likely-speech confidence (0..1) for videos nobody transcribed, from the sound classifier the ambience builder uses.
    Cheap (no ASR), cached by path, size and mtime. None when the clip has no usable audio."""
    import json
    import tempfile

    from src.core.config import CACHE_DIR
    cache_file = cache_file or Path(CACHE_DIR) / "editorial" / "speech_probe.json"
    try:
        cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    except Exception:
        cache = {}
    out: Dict[str, Optional[float]] = {}
    todo = []
    for aid, path in videos.items():
        p = Path(path)
        try:
            st = p.stat()
        except OSError:
            continue
        key = f"{p}|{st.st_size}|{st.st_mtime_ns}"
        if key in cache:
            out[aid] = cache[key]
        else:
            todo.append((aid, p, key))
    if todo:
        try:
            from src.audio import ambience as amb
            if not amb.soundanalysis_available():
                return out
        except Exception:
            return out
        say(f"  speech probe: {len(todo)} clips")
        with tempfile.TemporaryDirectory(prefix="speech_") as td:
            for i, (aid, p, key) in enumerate(todo):
                try:
                    info = amb.extract_clip_audio_info(p, 0.0, 45.0, Path(td) / "c.wav")
                    cache[key] = round(float(info.speech_conf), 3) if info else None
                except Exception:
                    cache[key] = None
                out[aid] = cache[key]
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(cache))
    return out


# ------------------------------------------------------------------ motion tags (slow motion, time-lapse)

MOTION_CACHE_VERSION = 1
HFR_MIN_FPS = 100.0   # the same bar the planner uses (src.curate.motion_kind.HFR_MIN_FPS)


def probe_motion_facts(path: str) -> Optional[dict]:
    """The container facts the motion tags are decided from (one ffprobe call, read only)."""
    import json
    import subprocess
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                            "stream=codec_type,r_frame_rate,avg_frame_rate:format_tags", "-of", "json", str(path)],
                           capture_output=True, text=True, timeout=60)
        d = json.loads(r.stdout or "{}")
    except Exception as e:
        logger.debug("motion probe failed for %s: %s", path, e)
        return None
    streams = d.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        return None

    def fps(s: str) -> float:
        try:
            a, _, b = (s or "0/1").partition("/")
            return float(a) / float(b) if b and float(b) else float(a)
        except ValueError:
            return 0.0
    tags = {k.lower(): str(v) for k, v in ((d.get("format") or {}).get("tags") or {}).items()}
    return {"v": MOTION_CACHE_VERSION, "fps": round(max(fps(video.get("r_frame_rate")), fps(video.get("avg_frame_rate"))), 3),
            "has_audio": any(s.get("codec_type") == "audio" for s in streams), "streams": len(streams),
            "apple": tags.get("com.apple.quicktime.make", "").lower() == "apple",
            "playback_intent": "com.apple.quicktime.full-frame-rate-playback-intent" in tags}


def classify_motion(facts: Optional[dict]) -> Optional[str]:
    """``"slowmo"``, ``"timelapse"`` or None, from :func:`probe_motion_facts`.

    Slow motion is a capture at 100 fps or more (iPhone 120 and 240 fps modes), the planner's own rule.
    Time-lapse is an iPhone file with the Camera app's time-lapse signature, the planner's own rule
    (:func:`src.curate.motion_kind.apple_time_lapse`)."""
    if not facts:
        return None
    if facts.get("fps", 0.0) >= HFR_MIN_FPS:
        return "slowmo"
    from src.curate.motion_kind import apple_time_lapse
    if apple_time_lapse(facts):
        return "timelapse"
    return None


def _planner_time_lapse(path: str) -> bool:
    """True when the planner already measured this clip as a time-lapse (its cache under ``data/cache/motion_kind``, read only)."""
    import json
    try:
        from src.curate import motion_kind as MK
        f = Path(MK._DIR) / f"{MK._key(path)}.json"
        return f.exists() and json.loads(f.read_text()).get("kind") == "time_lapse"
    except Exception:
        return False


def motion_tags(videos: Dict[str, str], cache_file: Optional[Path] = None, say=lambda m: None) -> Dict[str, Optional[str]]:
    """``{asset_id: "slowmo" | "timelapse" | None}`` for videos. The probed facts are cached by path, size and mtime (the
    decision is made on every read, so a rule change needs no re-probe). A clip the planner's own measurement calls a
    time-lapse is tagged as one too."""
    import json
    from concurrent.futures import ThreadPoolExecutor

    from src.core.config import CACHE_DIR
    cache_file = cache_file or Path(CACHE_DIR) / "editorial" / "motion_tags.json"
    try:
        cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    except Exception:
        cache = {}
    out: Dict[str, Optional[str]] = {}
    todo = []
    for aid, path in videos.items():
        p = Path(path)
        try:
            st = p.stat()
        except OSError:
            continue
        key = f"{p}|{st.st_size}|{st.st_mtime_ns}"
        facts = cache.get(key)
        if facts is not None and facts.get("v") == MOTION_CACHE_VERSION:
            out[aid] = classify_motion(facts) or ("timelapse" if _planner_time_lapse(str(p)) else None)
        else:
            todo.append((aid, p, key))
    changed = False
    if todo:
        say(f"  motion tags: {len(todo)} clips")
        with ThreadPoolExecutor(8) as ex:
            probed = list(ex.map(lambda t: probe_motion_facts(str(t[1])), todo))
        for (aid, p, key), facts in zip(todo, probed):
            # a probe that failed is kept too (marked), so a file ffprobe cannot read is not tried again on every export
            cache[key] = facts if facts is not None else {"v": MOTION_CACHE_VERSION, "failed": True}
            out[aid] = classify_motion(facts) or ("timelapse" if _planner_time_lapse(str(p)) else None)
        changed = True
    for key in list(cache):   # a file that is gone, or was changed since, has no use for its entry
        path = key.rsplit("|", 2)[0]
        try:
            st = Path(path).stat()
            live = f"{path}|{st.st_size}|{st.st_mtime_ns}" == key
        except OSError:
            live = False
        if not live:
            del cache[key]
            changed = True
    if changed:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_name(cache_file.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(cache))
        os.replace(tmp, cache_file)   # whole or not at all: a second export running at once never reads half a file
    return out
