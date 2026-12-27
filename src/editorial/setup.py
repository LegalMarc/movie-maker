"""Guided new project (Q9): ``movie-maker init`` exports the review page in setup mode, the page writes ``review/setup.json``,
``movie-maker init --apply-setup`` (or ``review ingest``, or ``iterate``) validates it and writes ``story.yaml``.

The page does five things in five steps:

1. chapters: the drafted clusters with their thumbnails. Rename, merge two neighbours in time, split at an asset, reorder, drop.
2. cameras: every camera model found in the media with counts and thumbnails, each given a photographer's name (``people``).
3. voice: every audio file in the voice sample folder, measured by ``src/voice/sample_check.py``; the owner picks the reference.
4. runtime: the target duration against what the material supports, chapter by chapter (``estimate_runtime``).
5. film details: title, the one-paragraph description and the date (the same fields as the Cards tab's Film details).

Files, all in ``projects/<name>/review/``::

    index.html, setup.js          the page and its data (``window.SETUP_DATA``), written by ``export_setup``
    setup/thumbs/, setup/voice/   one small JPEG per asset, one AAC proxy per voice sample
    setup.json                    written by the page (``movie-maker.setup`` version 1, below)
    setup_applied.json            written by ``apply_setup``: which setup.json was applied, so the page can switch to review mode
    backups/story-<stamp>.yaml    the story.yaml before an apply

setup.json::

    {"schema": "movie-maker.setup", "version": 1, "project": "my_trip", "state": "draft" | "final", "saved_at": ISO,
     "chapters": [{"id": "cluster_1", "name": "Harbour", "start": "2025-05-24T08:11:00", "end": "2025-05-24T12:30:00",
                   "center": {"lat": 32.7, "lon": -16.6}, "origin": ["cluster_1"]}],      # film order; null when the page cannot edit chapters
     "dropped": [{"name": "...", "start": ISO, "end": ISO, "assets": ["IMG_1.HEIC"]}],
     "cameras": {"iPhone 15 Pro Max": "Ana", "iPhone 17 Pro Max": ""},                  # "" removes a mapping
     "voice": {"reference": "sample.m4a", "ref_start": 0.0, "ref_end": 10.0} | null,
     "runtime": {"target_duration_sec": 450.0} | null,
     "film": {"title": "Island Memoir", "description": "One paragraph.", "date": "2025-05-24"} | null}   # "" removes description or date

A chapter's membership rule is a date range, exactly what ``init`` writes (``match: {date: {start, end}}``): chapters are
contiguous slices of the time-sorted media, so merge, split and drop are changes of two boundaries. The end is exclusive, so
two chapters that touch share no asset. A dropped chapter's assets go into ``exclude`` (escaped globs). Nothing is guessed
about content: the page only moves boundaries between assets.
"""

from __future__ import annotations

import copy
import difflib
import glob as _glob
import hashlib
import json
import math
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import yaml

from src.core import safety
from src.core.manifest import ProjectManifest
from src.core.models import MediaAsset, MediaType
from src.editorial.sources import DUMP, canonical

SCHEMA = "movie-maker.setup"
APPLIED_SCHEMA = "movie-maker.setup-applied"
VERSION = 1
SETUP_FILE, DATA_FILE, APPLIED_FILE = "setup.json", "setup.js", "setup_applied.json"
APP_FILE = Path(__file__).parent / "app" / "index.html"
THUMB_PX = 240
EDGE_PAD_SEC = 60                # the first and last chapter reach this far past their first and last asset (as ``init`` drafts them)
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
KICKER_RE = re.compile(r"^CHAPTER \d+$")
TARGET_RANGE = (60.0, 7200.0)


class SetupError(ValueError):
    """setup.json cannot be applied. The message lists every problem found."""


# ================================================================================== runtime estimate

def runtime_constants() -> dict:
    """The planner's own numbers, so the page's estimate follows the planner (src/director/planner.py, layout.py)."""
    from src.director import planner as P
    from src.director.layout import DEFAULT_POLICY as POL, VO_DELAY_SEC
    return {
        "map_sec": P.MAP_SEC, "map_dip": POL.map_dip_sec, "title_dip": POL.title_dip_sec, "end_dip": POL.end_dip_sec,
        "reprise_dissolve": POL.reprise_dissolve_sec, "calm": POL.calm_dissolve_sec, "vo_delay": VO_DELAY_SEC,
        "breath_base": P.BREATH_RANGE[1], "breath_gap": P.BREATH_GAP_SEC, "wps": P.WORDS_PER_SEC, "min_shot": P.MIN_SHOT_SEC,
        # a photo's typical and longest montage shot: the mean of the planner's pano, people and detail durations
        "photo_sec": round(sum(P.DURATIONS[k][1] for k in ("pano", "people", "detail")) / 3, 2),
        "photo_max": round(sum(P.DURATIONS[k][2] for k in ("pano", "people", "detail")) / 3, 2),
        "video_typical": 3.0, "video_max": P.DURATIONS["video"][2],
        "capacity_factor": 0.9,
        # narration seconds as a share of a chapter's seconds: the v6 cut narrated 0.39 to 0.67 of its shot time (mean 0.51)
        "narration_share": 0.5,
    }


def asset_shot_seconds(media_type: str, duration_sec: float, c: dict) -> Tuple[float, float]:
    """(typical, longest) seconds this asset can fill in a chapter, 0 when it is too short to be a shot at all."""
    if media_type == "video":
        d = float(duration_sec or 0.0)
        if d < c["min_shot"]:
            return 0.0, 0.0
        return min(d, c["video_typical"]), min(d, c["video_max"])
    return c["photo_sec"], c["photo_max"]


def chapter_floor(c: dict) -> float:
    """The shortest chapter that holds narration at ``narration_share``, the breathing shot and a two-shot closing beat
    (the planner's ``min_budget`` with the narration written as a share of the chapter)."""
    fixed = c["vo_delay"] + c["breath_gap"] + c["calm"] + (c["breath_base"] - c["calm"]) + 2 * (2.0 - c["calm"]) + 0.4
    return fixed / (1.0 - c["narration_share"])


def runtime_fixed(cold_open: float, reprise: float, opening_card: float, end_card: float, n_chapters: int, c: dict) -> float:
    """Seconds of the film outside the chapters' shots: cold open, reprise, cards and the map before each chapter (planner ``_allocate``)."""
    fixed = cold_open + reprise
    if opening_card:
        fixed += opening_card - (c["title_dip"] if n_chapters else 0.0)
    if reprise and n_chapters:
        fixed -= c["reprise_dissolve"]
    if end_card:
        fixed += end_card - c["end_dip"]
    return fixed + n_chapters * (c["map_sec"] - c["map_dip"])


def estimate_runtime(rows: Sequence[dict], target: float, parts: dict, c: dict) -> dict:
    """What the material supports, per chapter, for a target duration.

    ``rows``: one per kept chapter, ``{"id", "n" (usable shots), "shot" (their typical seconds), "cap" (their longest seconds)}``.
    ``parts``: ``{"cold_open", "reprise", "opening_card", "end_card"}`` seconds. The shot time is shared between chapters the way
    the planner shares it (weights of the square root of the pool, between each chapter's floor and its capacity). The page runs
    the same function in JavaScript (``suEstimate``); tests/test_setup_page.py checks both give the same numbers."""
    fixed = runtime_fixed(parts.get("cold_open", 0.0), parts.get("reprise", 0.0), parts.get("opening_card", 0.0), parts.get("end_card", 0.0), len(rows), c)
    floor = chapter_floor(c)
    w = [math.sqrt(r["n"]) for r in rows]
    lo = [floor if r["n"] > 0 else 0.0 for r in rows]
    hi = [max(r["cap"] * c["capacity_factor"], l) for r, l in zip(rows, lo)]
    need = target - fixed

    def total(lam: float) -> float:
        return sum(min(max(lam * wi, l), h) for wi, l, h in zip(w, lo, hi))

    a, b = 0.0, 1000.0
    for _ in range(60):
        m = (a + b) / 2
        if total(m) < need:
            a = m
        else:
            b = m
    lam = (a + b) / 2
    out_rows = []
    for r, wi, l, h in zip(rows, w, lo, hi):
        budget = min(max(lam * wi, l), h)
        if r["n"] == 0:
            status = "empty"
        elif r["cap"] * c["capacity_factor"] < l:
            status = "thin"            # even every usable shot at full length cannot fill the shortest chapter
        elif budget >= h - 0.05:
            status = "capacity"        # the material runs out before the target is reached
        elif budget <= l + 0.05:
            status = "floor"           # the target is so short that this chapter sits at its minimum
        else:
            status = "ok"
        out_rows.append({"id": r["id"], "n": r["n"], "shot_sec": round(r["shot"], 1), "budget_sec": round(budget, 1), "floor_sec": round(l, 1),
                         "capacity_sec": round(h, 1), "narration_sec": round(c["narration_share"] * budget, 1),
                         "words": int(round(c["narration_share"] * budget * c["wps"])), "status": status})
    min_total, max_total = fixed + sum(lo), fixed + sum(hi)
    verdict = "short_material" if target > max_total + 0.5 else ("too_short" if target < min_total - 0.5 else "fits")
    return {"target_sec": target, "fixed_sec": round(fixed, 1), "chapters": out_rows, "material_sec": round(sum(r["shot"] for r in rows), 1),
            "min_total_sec": round(min_total, 1), "max_total_sec": round(max_total, 1),
            "planned_sec": round(fixed + sum(r["budget_sec"] for r in out_rows), 1), "verdict": verdict}


# ================================================================================== setup data (what the page loads)

def _iso(t: Optional[datetime]) -> Optional[str]:
    return t.replace(microsecond=0).isoformat() if t else None


def _kind(a: MediaAsset) -> str:
    return "video" if a.media_type == MediaType.VIDEO else "photo"


def chapter_items(timed: Sequence[MediaAsset], manifest: ProjectManifest, clusters) -> Tuple[Optional[List[dict]], Optional[str]]:
    """The manifest's chapters as ranges ``[lo, hi)`` of the time-sorted assets, or ``(None, why)`` when the page cannot edit them
    (a chapter that is not a contiguous time slice: gps rules, or two chapters that interleave)."""
    if not timed:
        return None, "no asset has a capture time, so chapters cannot be cut by time"
    if any(a.created_at.tzinfo is not None for a in timed):
        return None, "capture times carry time zones, which the date rules of the page do not model"
    index = {a.id: i for i, a in enumerate(timed)}
    stamps = [_iso(a.created_at) for a in timed]
    by_id = {c.cluster_id: c for c in clusters}
    items: List[dict] = []
    covered = [False] * len(timed)
    for ch in manifest.chapters:
        cl = by_id.get(ch.id)
        idx = sorted(index[m] for m in (cl.media_ids if cl else []) if m in index)
        if not idx:
            return None, f"chapter {ch.id} claims no asset with a capture time"
        if idx != list(range(idx[0], idx[-1] + 1)):
            return None, f"chapter {ch.id} is not one stretch of time (its rule is not a plain date range)"
        lo, hi = idx[0], idx[-1] + 1
        if any(covered[lo:hi]):
            return None, f"chapter {ch.id} overlaps another chapter"
        for edge in (lo, hi):
            if 0 < edge < len(timed) and stamps[edge] == stamps[edge - 1]:
                return None, f"chapter {ch.id} ends between two assets taken in the same second"
        for i in range(lo, hi):
            covered[i] = True
        d = ch.match.date if ch.match.date is not None and ch.match.date.start and ch.match.date.end and not ch.match.date.days else None
        items.append({"id": ch.id, "name": ch.name, "lo": lo, "hi": hi, "kind": "chapter", "kicker": ch.card.kicker or "", "origin": [ch.id],
                      # the drafted range, written back unchanged for a chapter nobody cut, so applying a setup with no edits changes nothing
                      "orig": {"lo": lo, "hi": hi, "start": d.start.isoformat() if d else None, "end": d.end.isoformat() if d else None}})
    i = 0
    while i < len(timed):   # assets no chapter claims stay visible as read-only blocks, so adjacency stays honest
        if covered[i]:
            i += 1
            continue
        j = i
        while j < len(timed) and not covered[j]:
            j += 1
        items.append({"id": f"gap_{i}", "name": "Not in any chapter", "lo": i, "hi": j, "kind": "gap", "kicker": "", "origin": [], "orig": None})
        i = j
    return items, None


def build_setup_data(project_root: Path, manifest: ProjectManifest, assets: Sequence[MediaAsset], clusters, thumbs: Dict[str, str],
                     voice_reports: Optional[List[dict]] = None, voice_dir: Optional[Path] = None, constants: Optional[dict] = None,
                     media_dir: Optional[str] = None, story_arg: Optional[str] = None) -> dict:
    """Everything the page needs, as plain JSON. ``thumbs`` maps an asset id to its page-relative thumbnail path.
    ``story_arg`` is the story.yaml path as the owner typed it for ``init --out``: the page prints commands that use it."""
    c = constants or runtime_constants()
    root = Path(project_root)
    timed = sorted((a for a in assets if a.created_at), key=lambda a: (a.created_at, a.id))
    untimed = [a for a in assets if not a.created_at]
    rows = []
    for a in timed:
        typ, mx = asset_shot_seconds(_kind(a), a.duration_sec, c)
        rows.append({"id": a.id, "t": _iso(a.created_at), "type": _kind(a), "cam": a.camera_model or "", "lat": round(a.gps_lat, 5) if a.gps_lat is not None else None,
                     "lon": round(a.gps_lon, 5) if a.gps_lon is not None else None, "dur": round(a.duration_sec or 0.0, 1), "thumb": thumbs.get(a.id), "shot": typ, "max": mx})
    items, why = chapter_items(timed, manifest, clusters)
    cams: Dict[str, List[MediaAsset]] = {}
    for a in assets:
        if a.camera_model:
            cams.setdefault(a.camera_model, []).append(a)
    cameras = []
    for model, lst in sorted(cams.items(), key=lambda kv: -len(kv[1])):
        lst = sorted(lst, key=lambda a: (a.created_at is None, a.created_at, a.id))
        pool = [a for a in lst if thumbs.get(a.id)]
        pick = [pool[round(k * (len(pool) - 1) / 3)] for k in range(4)] if len(pool) >= 4 else pool
        stamps = [a.created_at for a in lst if a.created_at]
        cameras.append({"model": model, "count": len(lst), "photos": sum(1 for a in lst if _kind(a) == "photo"), "videos": sum(1 for a in lst if _kind(a) == "video"),
                        "with_gps": sum(1 for a in lst if a.gps_lat is not None and not a.gps_inferred), "first": _iso(min(stamps)) if stamps else None, "last": _iso(max(stamps)) if stamps else None,
                        "thumbs": [thumbs[i] for i in dict.fromkeys(a.id for a in pick)], "person": manifest.people.get(model, "")})
    ref = (manifest.voice or {}).get("reference")
    target = float(manifest.target_duration_sec)
    parts = {"cold_open": manifest.cold_open.duration_sec if manifest.cold_open else 0.0, "reprise": manifest.reprise.duration_sec if manifest.reprise else 0.0,
             "opening_card": (manifest.opening_card.duration_sec or 4.5) if manifest.opening_card else 0.0,
             "end_card": (manifest.end_card.duration_sec or 6.0) if manifest.end_card else 0.0}
    data = {
        "schema": f"{SCHEMA}-data", "version": VERSION, "generated_at": datetime.now().replace(microsecond=0).isoformat(),
        "project": {"id": root.name, "title": manifest.title, "dir": str(Path(story_arg).parent) if story_arg else f"projects/{root.name}",
                    "story": story_arg or f"projects/{root.name}/story.yaml", "media_dir": media_dir or manifest.media_dir or ""},
        "assets": rows, "untimed": {"count": len(untimed), "ids": [a.id for a in untimed][:40]},
        "chapters": {"editable": items is not None, "reason": why, "items": items or []},
        "cameras": cameras,
        "voice": {"dir": str(voice_dir) if voice_dir else "", "exists": bool(voice_dir and Path(voice_dir).is_dir()), "files": voice_reports or [],
                  "reference": ref, "ref_start": (manifest.voice or {}).get("ref_start"), "ref_end": (manifest.voice or {}).get("ref_end")},
        "runtime": {"target": target, "range": list(manifest.editorial.runtime_range), "parts": parts, "constants": c},
        "film": {"title": manifest.title or "", "description": manifest.description or "", "date": manifest.date or ""},
    }
    if items:
        data["runtime"]["estimate"] = estimate_runtime(_runtime_rows(rows, [i for i in items if i["kind"] == "chapter"]), target, parts, c)
    return data


def add_seconds(stamp: str, sec: int) -> str:
    return (datetime.fromisoformat(stamp) + timedelta(seconds=sec)).isoformat()


def item_span(rows: Sequence[dict], it: dict) -> Tuple[str, str]:
    """Start and exclusive end of a chapter's date rule. Touching chapters share the time of the first asset of the later one;
    the outermost edges reach ``EDGE_PAD_SEC`` past the first and last asset, as the draft does. A chapter nobody cut keeps its drafted range."""
    o = it.get("orig")
    if o and o.get("start") and o["lo"] == it["lo"] and o["hi"] == it["hi"]:
        return o["start"], o["end"]
    start = add_seconds(rows[0]["t"], -EDGE_PAD_SEC) if it["lo"] <= 0 else rows[it["lo"]]["t"]
    end = add_seconds(rows[-1]["t"], EDGE_PAD_SEC) if it["hi"] >= len(rows) else rows[it["hi"]]["t"]
    return start, end


def item_center(rows: Sequence[dict], it: dict) -> Optional[dict]:
    pts = [(r["lat"], r["lon"]) for r in rows[it["lo"]:it["hi"]] if r.get("lat") is not None and r.get("lon") is not None]
    return {"lat": round(sum(p[0] for p in pts) / len(pts), 5), "lon": round(sum(p[1] for p in pts) / len(pts), 5)} if pts else None


def ranges_to_setup(rows: Sequence[dict], items: Sequence[dict]) -> Tuple[List[dict], List[dict]]:
    """The ``chapters`` and ``dropped`` sections of setup.json for the page's chapter state. This is the reference the page's
    ``suChaptersOut`` is tested against (tests/test_setup_page.py)."""
    chapters, dropped = [], []
    for it in items:
        if it["kind"] == "chapter":
            s, e = item_span(rows, it)
            chapters.append({"id": it["id"], "name": it["name"], "start": s, "end": e, "center": item_center(rows, it), "origin": list(it["origin"])})
        elif it["kind"] == "dropped":
            s, e = item_span(rows, it)
            dropped.append({"name": it["name"], "start": s, "end": e, "assets": [r["id"] for r in rows[it["lo"]:it["hi"]]]})
    return chapters, dropped


def _runtime_rows(rows: Sequence[dict], chapters: Sequence[dict]) -> List[dict]:
    out = []
    for ch in chapters:
        seg = rows[ch["lo"]:ch["hi"]]
        out.append({"id": ch["id"], "n": sum(1 for r in seg if r["shot"] > 0), "shot": sum(r["shot"] for r in seg), "cap": sum(r["max"] for r in seg)})
    return out


# ================================================================================== export (files the page reads)

def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def _thumb(src: Path, out: Path, px: int = THUMB_PX) -> bool:
    try:
        from PIL import Image
        with Image.open(src) as im:
            im = im.convert("RGB")
            im.thumbnail((px, px))
            im.save(out, "JPEG", quality=72)
        return True
    except Exception:
        return False


def _voice_proxy(src: Path, out: Path) -> bool:
    tmp = out.with_name(out.stem + ".tmp.m4a")
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-nostdin", "-i", str(src), "-vn", "-ac", "1", "-c:a", "aac", "-b:a", "96k", str(tmp)],
                       capture_output=True, text=True, timeout=300)
    if r.returncode != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(out)
    return True


def export_setup(project_root: Union[str, Path], manifest: ProjectManifest, assets: Sequence[MediaAsset], clusters,
                 voice_dir: Optional[Path] = None, media_dir: Optional[str] = None, classifier: bool = True, story_arg: Optional[str] = None,
                 thumb_for: Optional[Callable[[MediaAsset], Optional[str]]] = None, say: Callable[[str], None] = print) -> Path:
    """Write ``review/index.html``, ``setup.js``, ``setup.data.json`` and the thumbnails and voice proxies. Returns the page path.

    ``thumb_for(asset)`` gives a source image for an asset (default: the dedupe analysis' representative frame, cached by ``init``)."""
    root = Path(project_root)
    out = safety.assert_not_in_media(root / "review")
    (out / "setup" / "thumbs").mkdir(parents=True, exist_ok=True)
    (out / "setup" / "voice").mkdir(parents=True, exist_ok=True)
    if thumb_for is None:
        from src.curate.dedupe import analyze

        def thumb_for(a: MediaAsset) -> Optional[str]:   # noqa: F811
            info = analyze(a)
            return info.thumb_path if info.error is None else None

    thumbs: Dict[str, str] = {}
    keep = set()
    for a in assets:
        src = thumb_for(a)
        if not src or not Path(src).exists():
            continue
        name = f"{_safe(a.id)}-{hashlib.sha1(a.id.encode()).hexdigest()[:6]}.jpg"
        dst = out / "setup" / "thumbs" / name
        if (dst.exists() and dst.stat().st_size > 200) or _thumb(Path(src), dst):
            thumbs[a.id] = f"setup/thumbs/{name}"
            keep.add(dst)
    for f in (out / "setup" / "thumbs").iterdir():
        if f.is_file() and f not in keep:
            f.unlink()
    say(f"setup: {len(thumbs)} thumbnails")

    from src.voice.sample_check import check_folder
    reports: List[dict] = []
    if voice_dir and Path(voice_dir).is_dir():
        cache = _cache_dir()
        for rep in check_folder(Path(voice_dir), classifier=classifier, cache_dir=cache):
            d = rep.to_dict()
            d.pop("path", None)
            dst = out / "setup" / "voice" / f"{_safe(Path(rep.name).stem)}-{hashlib.sha1(rep.name.encode()).hexdigest()[:6]}.m4a"
            d["audio"] = f"setup/voice/{dst.name}" if (dst.exists() or _voice_proxy(Path(voice_dir) / rep.name, dst)) else None
            reports.append(d)
        say(f"setup: {len(reports)} voice sample(s) measured")
    data = build_setup_data(root, manifest, assets, clusters, thumbs, reports, voice_dir, media_dir=media_dir, story_arg=story_arg)
    (out / "setup.data.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    (out / DATA_FILE).write_text("window.SETUP_DATA = " + json.dumps(data, ensure_ascii=False) + ";\n", encoding="utf-8")
    shutil.copyfile(APP_FILE, out / "index.html")
    return out / "index.html"


def _cache_dir() -> Path:
    from src.core.config import CACHE_DIR
    return Path(CACHE_DIR) / "voice_sample_check"


# ================================================================================== validate and apply

def _parse_t(s: Any, what: str, errors: List[str]) -> Optional[datetime]:
    try:
        t = datetime.fromisoformat(str(s))
        return t
    except Exception:
        errors.append(f"{what}: {s!r} is not an ISO date and time")
        return None


def validate_setup(doc: Any, story: dict, voice_dir: Optional[Path] = None, allow_draft: bool = False) -> dict:
    """The setup document in a normal form, or ``SetupError`` listing every problem. ``story`` is the story.yaml as loaded."""
    errors: List[str] = []
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise SetupError(f"not a setup file (schema should be {SCHEMA!r})")
    if doc.get("version") != VERSION:
        raise SetupError(f"setup version {doc.get('version')!r} is not supported (this tool reads version {VERSION})")
    state = doc.get("state")
    if state not in ("draft", "final"):
        errors.append("state must be 'draft' or 'final'")
    elif state == "draft" and not allow_draft:
        raise SetupError("this setup is a draft (the page autosaved it). Press 'Finish setup' in the page, or pass --allow-draft to apply it anyway")
    out: dict = {"state": state, "project": doc.get("project"), "chapters": None, "dropped": [], "cameras": {}, "voice": None, "runtime": None, "film": None}
    old = {c.get("id"): c for c in (story.get("chapters") or []) if isinstance(c, dict)}

    chapters = doc.get("chapters")
    if chapters is not None:
        if not isinstance(chapters, list) or not chapters:
            errors.append("chapters must be a non-empty list (or null to leave the chapters as they are)")
        else:
            seen = set()
            norm = []
            for i, ch in enumerate(chapters, 1):
                if not isinstance(ch, dict):
                    errors.append(f"chapter {i}: not an object")
                    continue
                cid, name = ch.get("id"), ch.get("name")
                if not isinstance(cid, str) or not ID_RE.match(cid):
                    errors.append(f"chapter {i}: id {cid!r} must be 1 to 40 letters, digits, _ or -")
                    continue
                if cid in seen:
                    errors.append(f"chapter {i}: duplicate id {cid}")
                seen.add(cid)
                if not isinstance(name, str) or not name.strip() or len(name) > 120 or "\n" in name:
                    errors.append(f"chapter {cid}: the name must be 1 to 120 characters on one line")
                    continue
                t0, t1 = _parse_t(ch.get("start"), f"chapter {cid} start", errors), _parse_t(ch.get("end"), f"chapter {cid} end", errors)
                if t0 and t1 and not t0 < t1:
                    errors.append(f"chapter {cid}: start must be before end")
                c = ch.get("center")
                if c is not None and not (isinstance(c, dict) and all(isinstance(c.get(k), (int, float)) and not isinstance(c.get(k), bool) for k in ("lat", "lon"))
                                          and -90 <= c["lat"] <= 90 and -180 <= c["lon"] <= 180):
                    errors.append(f"chapter {cid}: center must be {{lat, lon}} within range")
                    c = None
                origin = ch.get("origin") or []
                if not isinstance(origin, list) or not all(isinstance(o, str) for o in origin):
                    errors.append(f"chapter {cid}: origin must be a list of chapter ids")
                    origin = []
                norm.append({"id": cid, "name": name.strip(), "start": str(ch["start"]), "end": str(ch["end"]), "center": c, "origin": list(origin)})
            # a setup that names none of the story's chapters was made for another draft. An id the story has lost (an earlier apply
            # dropped it) is allowed: the chapter is then built fresh.
            if old and norm and not ({o for ch in norm for o in ch["origin"]} & set(old)):
                errors.append("none of the chapters in this setup is in story.yaml: this setup was made for another draft (run `movie-maker init` again to start over)")
            out["chapters"] = norm   # ranges may overlap by a minute or two (the draft pads each one); the first matching chapter claims an asset
    dropped = doc.get("dropped") or []
    if not isinstance(dropped, list):
        errors.append("dropped must be a list")
    else:
        for d in dropped:
            ids = d.get("assets") if isinstance(d, dict) else None
            if not isinstance(ids, list) or not all(isinstance(x, str) and x for x in ids):
                errors.append("dropped: each entry needs a list of asset ids")
                continue
            out["dropped"].append({"name": str(d.get("name", "")), "assets": ids})
        if dropped and chapters is None:
            errors.append("dropped chapters need the chapters list")

    cams = doc.get("cameras") or {}
    if not isinstance(cams, dict):
        errors.append("cameras must be an object of camera model to name")
    else:
        for model, name in cams.items():
            if not isinstance(model, str) or not model.strip() or not isinstance(name, str):
                errors.append(f"cameras: bad entry {model!r}: {name!r}")
            elif len(name.strip()) > 60 or "\n" in name:
                errors.append(f"cameras: the name for {model} must be at most 60 characters on one line")
            else:
                out["cameras"][model] = name.strip()

    voice = doc.get("voice")
    if voice is not None:
        ref = voice.get("reference") if isinstance(voice, dict) else None
        if not isinstance(ref, str) or not ref or "/" in ref or ref.startswith("."):
            errors.append("voice: reference must be the name of a file in the voice sample folder")
        else:
            if voice_dir is not None and not (Path(voice_dir) / ref).is_file():
                errors.append(f"voice: {ref!r} is not in {voice_dir}")
            s, e = voice.get("ref_start", 0.0), voice.get("ref_end")
            if not (isinstance(s, (int, float)) and not isinstance(s, bool) and s >= 0) or not (isinstance(e, (int, float)) and not isinstance(e, bool) and e > s):
                errors.append("voice: ref_start must be 0 or more and ref_end after it")
            elif e - s > 30:
                errors.append("voice: a reference stretch over 30 s is too long (F5 clones from 5 to 12 s)")
            else:
                out["voice"] = {"reference": ref, "ref_start": round(float(s), 2), "ref_end": round(float(e), 2)}

    rt = doc.get("runtime")
    if rt is not None:
        t = rt.get("target_duration_sec") if isinstance(rt, dict) else None
        if not isinstance(t, (int, float)) or isinstance(t, bool) or not TARGET_RANGE[0] <= t <= TARGET_RANGE[1]:
            errors.append(f"runtime: target_duration_sec must be a number from {TARGET_RANGE[0]:.0f} to {TARGET_RANGE[1]:.0f}")
        else:
            out["runtime"] = {"target_duration_sec": float(t)}
    film = doc.get("film")
    if film is not None:
        if not isinstance(film, dict):
            errors.append("film must be an object with title, description and date")
        else:
            from src.editorial.sources import check_value
            clean = {}
            for k in ("title", "description", "date"):
                v = film.get(k, "")
                why = check_value(k, v)
                if why:
                    errors.append(f"film: {why}")
                else:
                    clean[k] = (v or "").strip()
            out["film"] = clean if len(clean) == 3 else None
    if errors:
        raise SetupError("setup.json cannot be applied:\n  " + "\n  ".join(errors))
    return out


@dataclass
class SetupReport:
    source: str = ""
    changes: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    diff: str = ""
    backup: Optional[Path] = None
    applied: bool = False
    dry_run: bool = False
    already: bool = False
    chapters: int = 0
    next_command: str = ""

    def summary(self) -> str:
        if self.already:
            return f"{self.source}: already applied, story.yaml is unchanged"
        if not self.changes:
            return f"{self.source}: story.yaml already matches the setup"
        lines = [f"{self.source}: {len(self.changes)} change(s)" + (" applied" if self.applied else " (dry run, nothing written)")]
        lines += ["  " + c for c in self.changes] + ["  note: " + n for n in self.notes]
        if self.backup:
            lines.append(f"  backup of the previous story.yaml: {self.backup}")
        if self.diff:
            lines.append(self.diff.rstrip())
        if self.applied and self.next_command:
            lines.append(f"  next: {self.next_command}")
        return "\n".join(lines)


def _rule(start: str, end: str) -> dict:
    return {"date": {"start": start, "end": end}}


def _renumber_kicker(old: Optional[str], position: int) -> str:
    return f"CHAPTER {position}" if not old or KICKER_RE.match(old) else old


def apply_to_story(story: dict, setup: dict, previous_excluded: Sequence[str] = ()) -> Tuple[dict, List[str], List[str], List[str]]:
    """Return ``(new story, change lines, notes, exclude globs added by this setup)``. Pure: nothing is read or written."""
    new = copy.deepcopy(story)
    changes: List[str] = []
    notes: List[str] = []
    added_exclude: List[str] = []

    chapters = setup.get("chapters")
    if chapters is not None:
        old_by_id = {c["id"]: c for c in new.get("chapters") or []}
        built = []
        for pos, ch in enumerate(chapters, 1):
            prev = old_by_id.get(ch["id"])
            origin_chs = [old_by_id[o] for o in ch["origin"] if o in old_by_id]
            base = copy.deepcopy(prev) if prev else {"id": ch["id"], "script": "", "map": {"from": "previous"}}
            old_name = (prev or {}).get("name")
            base["name"] = ch["name"]
            card = base.setdefault("card", {})
            if not card.get("title") or card.get("title") == old_name:
                card["title"] = ch["name"]
            card["kicker"] = _renumber_kicker(card.get("kicker"), pos)
            rule = _rule(ch["start"], ch["end"])
            cut = base.get("match") != rule
            if cut:
                base.pop("contact_sheet", None)   # the sheet shows the old membership
                if prev and prev.get("fallback_match") is not None:
                    notes.append(f"chapter {ch['id']} keeps its fallback_match; check it against the new range")
            base["match"] = rule
            if ch.get("center") and (cut or "center" not in base):   # a chapter nobody cut keeps the centre the draft computed
                base["center"] = {"lat": float(ch["center"]["lat"]), "lon": float(ch["center"]["lon"])}
            elif "center" not in base:
                base["center"] = copy.deepcopy((origin_chs or list(old_by_id.values()) or [{"center": {"lat": 0.0, "lon": 0.0}}])[0].get("center", {"lat": 0.0, "lon": 0.0}))
            scripts = [c.get("script") for c in origin_chs if c.get("script", "").strip()]
            if len(ch["origin"]) > 1 and len(scripts) > 1:
                base["script"] = "\n\n".join(scripts)
                notes.append(f"chapter {ch['id']}: the scripts of {', '.join(ch['origin'])} were joined; rewrite it as one chapter")
            elif prev is None and scripts:
                notes.append(f"chapter {ch['id']} is a new half of a split chapter and has no script yet")
            built.append(base)
        before = {c["id"]: c for c in new.get("chapters") or []}
        after = {c["id"]: c for c in built}
        changes += [f"chapter {i} renamed {before[i].get('name')!r} -> {after[i]['name']!r}" for i in after if i in before and before[i].get("name") != after[i]["name"]]
        if [i for i in before if i not in after]:
            changes.append("chapters removed: " + ", ".join(i for i in before if i not in after))
        if [i for i in after if i not in before]:
            changes.append("chapters added: " + ", ".join(i for i in after if i not in before))
        if [i for i in before if i in after] != [i for i in after if i in before]:
            changes.append("chapter order changed")
        moved = [i for i in after if i in before and before[i].get("match") != after[i]["match"]]
        if moved:
            changes.append("chapter range changed (merge, split or drop): " + ", ".join(moved))
        new["chapters"] = built
        id_map: Dict[str, List[str]] = {}
        for ch in chapters:
            for o in ch["origin"]:
                id_map.setdefault(o, []).append(ch["id"])
        music = new.get("music") or {}
        mv = []
        for m in music.get("movements") or []:
            ids = []
            for cid in m.get("chapters") or []:
                ids += [nid for nid in id_map.get(cid, []) if nid not in ids]
            if ids:
                mv.append({**m, "chapters": ids})
            else:
                notes.append(f"music movement {m.get('key')} lost all its chapters and was removed")
        if music.get("movements") is not None and mv != music.get("movements"):
            music["movements"] = mv
            new["music"] = music
            changes.append("music movements follow the new chapter ids")
        excl = [e for e in (new.get("exclude") or []) if e not in set(previous_excluded)]
        for d in setup.get("dropped") or []:
            for aid in d["assets"]:
                g = _glob.escape(aid)
                if g not in excl:
                    excl.append(g)
                    added_exclude.append(g)
        if excl != (new.get("exclude") or []):
            changes.append(f"exclude: {len(added_exclude)} dropped asset(s) kept out of the film" if added_exclude else "exclude: earlier dropped assets are back")
            new["exclude"] = excl

    cams = setup.get("cameras") or {}
    if cams:
        people = dict(new.get("people") or {})
        cast = list(new.get("cast") or [])
        for model, name in cams.items():
            if name:
                if people.get(model) != name:
                    changes.append(f"people: {model} -> {name}")
                people[model] = name
                if name not in cast:
                    cast.append(name)
                    changes.append(f"cast: added {name}")
            elif model in people:
                changes.append(f"people: {model} no longer mapped (was {people[model]})")
                people.pop(model)
        new["people"], new["cast"] = people, cast

    voice = setup.get("voice")
    if voice:
        cur = dict(new.get("voice") or {})
        nxt = {**cur, "reference": voice["reference"], "ref_start": voice["ref_start"], "ref_end": voice["ref_end"]}
        if nxt != cur:
            changes.append(f"voice: reference {voice['reference']} from {voice['ref_start']:g} s to {voice['ref_end']:g} s")
            new["voice"] = nxt

    film = setup.get("film")
    if film:
        old_title = new.get("title")
        if film["title"] != old_title:
            changes.append(f"title: {old_title!r} -> {film['title']!r}")
            new["title"] = film["title"]
            oc = new.get("opening_card")
            if isinstance(oc, dict) and oc.get("title") == old_title:   # the draft's opening card carries the title: it follows
                oc["title"] = film["title"]
                changes.append("opening card title follows the film title")
        for key in ("description", "date"):
            cur = new.get(key)
            cur = cur.isoformat() if hasattr(cur, "isoformat") else cur
            if film[key] != (cur or ""):
                changes.append(f"{key}: " + (f"set ({len(film[key])} characters)" if key == "description" and film[key] else (film[key] or "removed")))
                if film[key]:
                    new[key] = film[key]
                else:
                    new.pop(key, None)

    rt = setup.get("runtime")
    if rt:
        t = rt["target_duration_sec"]
        if new.get("target_duration_sec") != t:
            changes.append(f"target_duration_sec: {new.get('target_duration_sec')} -> {t:g}")
            new["target_duration_sec"] = t
        ed = dict(new.get("editorial") or {})
        lo, hi = ed.get("runtime_range") or [420.0, 840.0]
        if t < lo or t > hi:
            ed["runtime_range"] = [min(lo, t), max(hi, t)]
            new["editorial"] = ed
            changes.append(f"editorial.runtime_range widened to {ed['runtime_range'][0]:g} to {ed['runtime_range'][1]:g} s so the planner can reach the target")
    return new, changes, notes, added_exclude


def setup_paths(project_root: Union[str, Path]) -> Dict[str, Path]:
    root = Path(project_root)
    if root.is_file():
        root = root.parent
    rv = root / "review"
    return {"root": root, "story": root / "story.yaml", "setup": rv / SETUP_FILE, "applied": rv / APPLIED_FILE, "backups": rv / "backups"}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_applied(project_root: Union[str, Path]) -> Optional[dict]:
    try:
        return json.loads(setup_paths(project_root)["applied"].read_text(encoding="utf-8"))
    except Exception:
        return None


def pending_setup(project_root: Union[str, Path], allow_draft: bool = False) -> Optional[Path]:
    """The project's setup.json when it has not been applied yet (or was saved again since)."""
    p = setup_paths(project_root)
    if not p["setup"].is_file():
        return None
    raw = p["setup"].read_bytes()
    try:
        state = json.loads(raw.decode("utf-8")).get("state")
    except Exception:
        return p["setup"]   # unreadable: let apply say so
    if state != "final" and not allow_draft:
        return None
    ap = read_applied(project_root)
    return None if ap and ap.get("setup_sha256") == _sha(raw) else p["setup"]


def apply_setup(project_root: Union[str, Path], file: Optional[Union[str, Path]] = None, dry_run: bool = False, allow_draft: bool = False,
                allow_reformat: bool = False, voice_dir: Optional[Path] = None, now: Optional[datetime] = None) -> SetupReport:
    """Validate ``review/setup.json`` and write ``story.yaml``: all or nothing, the previous file kept in ``review/backups/``.

    Applying the same setup.json twice does nothing. Raises ``SetupError`` for an invalid file and ``FileNotFoundError`` when
    there is none."""
    p = setup_paths(project_root)
    path = Path(file) if file else p["setup"]
    rep = SetupReport(source=str(path), dry_run=dry_run)
    if not path.is_file():
        raise FileNotFoundError(f"no setup file at {path}: finish the setup in the page first (it saves review/setup.json)")
    if not p["story"].is_file():
        raise FileNotFoundError(f"no story.yaml in {p['root']}: run `movie-maker init` first")
    raw = path.read_bytes()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except Exception as e:
        raise SetupError(f"{path} is not valid JSON: {e}")
    text = p["story"].read_text(encoding="utf-8")
    story = yaml.safe_load(text) or {}
    ap = read_applied(p["root"])
    if ap and ap.get("setup_sha256") == _sha(raw) and not dry_run:
        rep.already = True
        return rep
    if voice_dir is None:
        from src.core.config import VOICE_SAMPLE_DIR as voice_dir
    setup = validate_setup(doc, story, voice_dir, allow_draft)
    new, rep.changes, rep.notes, added = apply_to_story(story, setup, (ap or {}).get("excluded_by_setup") or [])
    if rep.changes and not canonical(text) and not allow_reformat:
        raise SetupError("story.yaml has comments or a layout PyYAML would rewrite, so applying would change more than the setup. "
                         "Re-run with --allow-reformat to accept that (a backup is kept), or edit the file by hand.")
    try:
        ProjectManifest.model_validate(new)
    except Exception as ex:
        msgs = [m.strip() for m in str(ex).splitlines() if m.strip() and not m.startswith("For further")]
        raise SetupError("the resulting story.yaml is not a valid manifest: " + "; ".join(msgs[:5]))
    new_text = yaml.safe_dump(new, **DUMP)
    rep.chapters = len(new.get("chapters") or [])
    rep.next_command = f"movie-maker iterate --plan-only --project {p['root']}"
    if new_text == text:
        rep.changes = []
    else:
        rep.diff = "".join(difflib.unified_diff(text.splitlines(True), new_text.splitlines(True), "story.yaml", "story.yaml (after setup)", n=1))
    if dry_run:
        return rep
    if rep.changes:
        stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
        p["backups"].mkdir(parents=True, exist_ok=True)
        rep.backup = p["backups"] / f"story-{stamp}.yaml"
        n = 1
        while rep.backup.exists():
            n += 1
            rep.backup = p["backups"] / f"story-{stamp}-{n}.yaml"
        shutil.copy2(p["story"], rep.backup)
        tmp = p["story"].with_name(p["story"].name + ".tmp")
        tmp.write_text(new_text, encoding="utf-8")
        tmp.replace(p["story"])
        rep.applied = True
    marker = {"schema": APPLIED_SCHEMA, "version": VERSION, "applied_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
              "setup_sha256": _sha(raw), "story_sha256": _sha(new_text.encode("utf-8")), "chapters": rep.chapters, "changes": len(rep.changes),
              "backup": str(rep.backup) if rep.backup else None,
              "excluded_by_setup": added if setup.get("chapters") is not None else ((ap or {}).get("excluded_by_setup") or []), "next": rep.next_command}
    p["applied"].parent.mkdir(parents=True, exist_ok=True)
    p["applied"].write_text(json.dumps(marker, indent=1), encoding="utf-8")
    return rep
