"""Chapters and container metadata for the master (O7), plus the YouTube description.

One list of marks drives everything: the MP4 chapter atoms, the ``<stem>.youtube.txt`` timestamps and the
``youtube_description`` stored in the storyboard. Marks follow the film's layout (``src/director/layout.py``):

    cold open + title card  ->  "Opening" at 0:00
    each chapter            ->  its card title, from its map scene (or first shot when it has none)
    reprise montage         ->  "Reprise"
    end card                ->  the end card's title

Everything is written into the MP4 at the final stream-copy mux through one FFMETADATA1 file
(``-map_metadata`` and ``-map_chapters``), so a re-render and ``movie-maker metadata`` on an existing master
produce the same container. Tags carried: ``title``, ``date``, ``creation_time``, ``location`` (ISO 6709 from
the median GPS of the shots used), ``description`` and ``provenance`` (compact JSON, a custom key that
survives only with ``-movflags use_metadata_tags``).

YouTube rules enforced by ``youtube_chapters``: the first chapter is at 0:00, at least three chapters, each at
least 10 seconds long. A chapter under 10 seconds is folded into its neighbour. With fewer than three left the
description carries no timestamps and a warning says so (YouTube would ignore the list).
"""

from __future__ import annotations

import json
import logging
import shutil
import statistics
import subprocess
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from src.core.models import MediaAsset, NarrativeStoryboard
from src.director import layout as L

logger = logging.getLogger(__name__)

YOUTUBE_MIN_CHAPTER_SEC = 10.0
YOUTUBE_MIN_CHAPTERS = 3
MOVFLAGS = "+faststart+use_metadata_tags"


@dataclass(frozen=True)
class ChapterMark:
    title: str
    start_sec: float
    end_sec: float

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


# ------------------------------------------------------------------ chapter marks

def chapter_marks(sb: NarrativeStoryboard, total: Optional[float] = None, starts: Optional[Dict[str, float]] = None,
                  policy: L.LayoutPolicy = L.DEFAULT_POLICY) -> List[ChapterMark]:
    """Contiguous marks from the film's layout, the first at 0.0 and the last ending at ``total``.

    ``starts`` is the symbolic segment start map the renderer already holds; it is recomputed from the
    storyboard when absent (an existing master)."""
    if starts is None:
        segs, _, st, tot = L.layout(sb, policy)
        starts = {s.path: t for s, t in zip(segs, st)}
        total = total if total is not None else tot
    if total is None:
        total = float(sb.actual_duration_sec)

    pts: List[Tuple[str, float]] = []
    for chap in sb.chapters:
        if not chap.clips:
            continue
        key = f"map:{chap.chapter_id}" if chap.map_scene else f"clip:{chap.clips[0].clip_id}"
        t = starts[key]
        pts.append((chap.card_title or chap.title, t))
    if not pts:
        return [ChapterMark(sb.title or "Film", 0.0, float(total))]
    if sb.cold_open or sb.opening_card or pts[0][1] > 0.0:
        pts.insert(0, ("Opening", 0.0))
    if sb.reprise:
        pts.append(("Reprise", starts[f"clip:{sb.reprise[0].clip_id}"]))
    if sb.end_card and "end" in starts:
        pts.append(((sb.end_card.get("title") or "").strip() or "End", starts["end"]))
    pts.sort(key=lambda p: p[1])
    out = []
    for i, (title, t) in enumerate(pts):
        end = pts[i + 1][1] if i + 1 < len(pts) else float(total)
        out.append(ChapterMark(title, round(t, 3), round(end, 3)))
    return out


def _fmt_ts(sec: float) -> str:
    s = int(sec)
    h, m, s = s // 3600, (s % 3600) // 60, s % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def youtube_chapters(marks: Sequence[ChapterMark], min_sec: float = YOUTUBE_MIN_CHAPTER_SEC) -> Tuple[List[ChapterMark], List[str]]:
    """Marks YouTube accepts: first at 0:00, each at least ``min_sec`` long (measured on the whole seconds it will show).

    A short chapter is folded into the previous one, the first into the one after it. Returns (marks, warnings);
    the marks are empty when fewer than three remain, because YouTube then ignores the list."""
    warnings: List[str] = []
    ms = [ChapterMark(m.title, float(int(m.start_sec)), m.end_sec) for m in marks]
    if ms:
        ms[0] = ChapterMark(ms[0].title, 0.0, ms[0].end_sec)

    def dur(i: int) -> float:
        return (ms[i + 1].start_sec if i + 1 < len(ms) else ms[i].end_sec) - ms[i].start_sec

    changed = True
    while changed and len(ms) > 1:
        changed = False
        for i in range(len(ms)):
            if dur(i) >= min_sec:
                continue
            short_title, short = ms[i].title, dur(i)
            gone, keep = (1, 0) if i == 0 else (i, i - 1)   # the first chapter keeps 0:00 and absorbs the next one
            dropped = ms.pop(gone)
            ms[keep] = replace(ms[keep], end_sec=dropped.end_sec)
            warnings.append(f'"{short_title}" is {short:.0f}s, under {min_sec:.0f}s: marker "{dropped.title}" dropped, '
                            f'"{ms[keep].title}" now runs to {_fmt_ts(dropped.end_sec)}')
            changed = True
            break
    if len(ms) < YOUTUBE_MIN_CHAPTERS:
        warnings.append(f"only {len(ms)} chapters of at least {min_sec:.0f}s: no timestamps written (YouTube needs {YOUTUBE_MIN_CHAPTERS})")
        return [], warnings
    return ms, warnings


def youtube_description(title: str, summary: Optional[str], marks: Sequence[ChapterMark]) -> Tuple[str, List[str]]:
    """Title line, a one-paragraph summary when there is one, then ``0:00 Title`` lines. Returns (text, warnings)."""
    yt, warnings = youtube_chapters(marks)
    parts = [title.strip()]
    if summary and summary.strip():
        parts.append(" ".join(summary.split()))
    if yt:
        parts.append("\n".join(f"{_fmt_ts(m.start_sec)} {m.title}" for m in yt))
    return "\n\n".join(parts) + "\n", warnings


# ------------------------------------------------------------------ date and place

def capture_info(assets: Iterable[MediaAsset]) -> dict:
    """Earliest capture time and median GPS of the assets used. Real GPS fixes win over inferred ones."""
    a = list(assets)
    times = [x.created_at for x in a if x.created_at is not None]
    fixes = [x for x in a if x.gps_lat is not None and x.gps_lon is not None]
    real = [x for x in fixes if not x.gps_inferred]
    use = real or fixes
    return {
        "first_capture": min(times) if times else None,
        "lat": statistics.median(x.gps_lat for x in use) if use else None,
        "lon": statistics.median(x.gps_lon for x in use) if use else None,
    }


def iso6709(lat: float, lon: float) -> str:
    """ISO 6709 point as iPhones write it, e.g. ``+32.7412-016.6756/``."""
    return f"{lat:+08.4f}{lon:+09.4f}/"


def assets_from_scan_cache(ids: Iterable[str], cache_dir: Path) -> List[MediaAsset]:
    """Assets by id from the scan cache, read only (nothing is probed or written). Empty when the cache is missing."""
    p = Path(cache_dir) / "scan_manifest.json"
    if not p.is_file():
        return []
    want = set(ids)
    try:
        raw = json.loads(p.read_text())
        return [MediaAsset.model_validate(d) for d in raw if d.get("id") in want]
    except (ValueError, OSError) as e:
        logger.warning("scan cache unreadable (%s)", e)
        return []


def used_asset_ids(sb: NarrativeStoryboard) -> List[str]:
    return sorted({c.asset_id for c in L.all_clips(sb)})


# ------------------------------------------------------------------ container metadata

def container_tags(manifest, sb: NarrativeStoryboard, assets: Iterable[MediaAsset], provenance_json: Optional[str]) -> Dict[str, str]:
    """Tags for the container; keys whose value cannot be determined are left out."""
    info = capture_info(assets)
    tags: Dict[str, str] = {"title": (getattr(manifest, "title", None) or sb.title or "").strip()}
    day = getattr(manifest, "date", None)
    first = info["first_capture"]
    if not day and first is not None:
        day = first.date().isoformat()
    if day:
        day = str(day)
        tags["date"] = day
        tags["creation_time"] = f"{day[:10]}T12:00:00Z"   # noon UTC of the day: no timezone can move the date
    if info["lat"] is not None:
        tags["location"] = iso6709(info["lat"], info["lon"])
    desc = getattr(manifest, "description", None)
    if desc and desc.strip():
        tags["description"] = " ".join(desc.split())
    if provenance_json:
        tags["provenance"] = provenance_json
    return {k: v for k, v in tags.items() if v}


def _esc(s: str) -> str:
    """FFMETADATA1 escaping: backslash, '=', ';', '#' and newlines."""
    return (s.replace("\\", "\\\\").replace("=", "\\=").replace(";", "\\;").replace("#", "\\#").replace("\n", "\\\n"))


def ffmetadata_text(tags: Dict[str, str], marks: Sequence[ChapterMark]) -> str:
    lines = [";FFMETADATA1"]
    lines += [f"{k}={_esc(v)}" for k, v in tags.items()]
    for m in marks:
        lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={int(round(m.start_sec * 1000))}", f"END={int(round(m.end_sec * 1000))}",
                  f"title={_esc(m.title)}"]
    return "\n".join(lines) + "\n"


def write_ffmetadata(path: Path, tags: Dict[str, str], marks: Sequence[ChapterMark]) -> Path:
    Path(path).write_text(ffmetadata_text(tags, marks), encoding="utf-8")
    return Path(path)


def mux_metadata_args(meta_input_index: int) -> List[str]:
    """ffmpeg output options that take global tags and chapters from the FFMETADATA input."""
    return ["-map_metadata", str(meta_input_index), "-map_chapters", str(meta_input_index), "-movflags", MOVFLAGS]


def remux(master: Path, meta: Path, out: Path) -> Path:
    """Stream-copy ``master`` to ``out`` with chapters and tags from ``meta``. Never writes over the master."""
    master, out = Path(master), Path(out)
    if master.resolve() == out.resolve():
        raise ValueError("output must differ from the master: a remux never overwrites in place")
    tmp = out.with_name(out.stem + ".part" + out.suffix)
    subprocess.run(["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(master), "-i", str(meta),
                    "-map", "0", "-c", "copy", *mux_metadata_args(1), str(tmp)], check=True, capture_output=True, text=True)
    tmp.replace(out)
    return out


def probe_metadata(path: Path) -> dict:
    """What ffprobe reads back: ``{"tags": {...}, "chapters": [{"start": s, "end": s, "title": ...}]}``."""
    exe = shutil.which("ffprobe") or "ffprobe"
    r = subprocess.run([exe, "-v", "error", "-show_format", "-show_chapters", "-of", "json", str(path)],
                       capture_output=True, text=True, check=True)
    d = json.loads(r.stdout)
    return {"tags": d.get("format", {}).get("tags", {}),
            "chapters": [{"start": float(c["start_time"]), "end": float(c["end_time"]), "title": (c.get("tags") or {}).get("title", "")}
                         for c in d.get("chapters", [])]}


def write_youtube_file(out_dir: Path, stem: str, manifest, sb: NarrativeStoryboard, marks: Sequence[ChapterMark]) -> Tuple[Path, List[str]]:
    text, warnings = youtube_description(getattr(manifest, "title", None) or sb.title, getattr(manifest, "description", None), marks)
    p = Path(out_dir) / f"{stem}.youtube.txt"
    p.write_text(text, encoding="utf-8")
    return p, warnings


def prepare_metadata(manifest, sb: NarrativeStoryboard, assets: Iterable[MediaAsset], provenance: Optional[dict],
                     work_dir: Path, stem: str, total: Optional[float] = None, starts: Optional[Dict[str, float]] = None
                     ) -> Tuple[Path, List[ChapterMark]]:
    """Build marks and tags and write the FFMETADATA file. Returns (file, marks)."""
    from src.render.provenance import to_compact_json

    marks = chapter_marks(sb, total, starts)
    tags = container_tags(manifest, sb, assets, to_compact_json(provenance) if provenance else None)
    return write_ffmetadata(Path(work_dir) / f"{stem}.ffmetadata.txt", tags, marks), marks


# ------------------------------------------------------------------ existing masters

def _duration(path: Path) -> float:
    exe = shutil.which("ffprobe") or "ffprobe"
    r = subprocess.run([exe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def apply_to_master(manifest, master: Path, out: Optional[Path] = None, storyboard: Optional[Path] = None,
                    render: Optional[Path] = None, cache_dir: Optional[Path] = None, force: bool = False) -> dict:
    """Stream-copy an existing master into a new file with chapters, tags and provenance (nothing is re-encoded).

    Reads ``<stem>.storyboard.json`` (layout, chapter cards) and ``<stem>.render.json`` (its ``provenance``, if the
    render recorded one) from beside the master. A render that predates provenance gets a record built now and marked
    ``reconstructed``. The master and the render JSON are never modified; the default output is ``<stem>.meta.mp4``.
    Also writes ``<stem>.youtube.txt`` beside the output."""
    from src.core.config import CACHE_DIR
    from src.render.provenance import build_provenance, to_compact_json

    master = Path(master)
    if not master.is_file():
        raise FileNotFoundError(f"master not found: {master}")
    stem = master.stem
    sb_path = Path(storyboard) if storyboard else master.with_suffix(".storyboard.json")
    rj_path = Path(render) if render else master.with_suffix(".render.json")
    if not sb_path.is_file():
        raise FileNotFoundError(f"storyboard not found: {sb_path} (pass --storyboard)")
    out = Path(out) if out else master.with_name(f"{stem}.meta{master.suffix}")
    if out.resolve() == master.resolve():
        raise ValueError("output must differ from the master: a remux never overwrites in place")
    if out.exists() and not force:
        raise FileExistsError(f"{out} exists (pass --force to replace it)")

    sb = NarrativeStoryboard.model_validate_json(sb_path.read_text(encoding="utf-8"))
    warnings: List[str] = []
    dur = _duration(master)
    marks = chapter_marks(sb, total=dur)
    if abs(dur - sb.actual_duration_sec) > 0.5:
        warnings.append(f"master is {dur:.2f}s but the storyboard says {sb.actual_duration_sec:.2f}s: chapter times may be off")

    prov = None
    if rj_path.is_file():
        try:
            prov = json.loads(rj_path.read_text(encoding="utf-8")).get("provenance")
        except ValueError:
            prov = None
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if prov:
        prov = {**prov, "remuxed": now}
    else:
        prov = build_provenance(manifest, options={"command": "metadata", "master": master.name}, score=None)
        prov["reconstructed"] = "built at remux time from the current code and project files; the render recorded no provenance"
    assets = assets_from_scan_cache(used_asset_ids(sb), Path(cache_dir) if cache_dir else CACHE_DIR)
    if not assets:
        warnings.append("scan cache not available: no capture date or location tags")
    tags = container_tags(manifest, sb, assets, to_compact_json(prov))

    out.parent.mkdir(parents=True, exist_ok=True)
    meta = write_ffmetadata(out.with_name(out.stem + ".ffmetadata.txt"), tags, marks)
    try:
        remux(master, meta, out)
    finally:
        meta.unlink(missing_ok=True)
    yt_path, yt_warnings = write_youtube_file(out.parent, stem, manifest, sb, marks)
    return {"output": str(out), "youtube_file": str(yt_path), "chapters": marks,
            "tags": {k: v for k, v in tags.items() if k != "provenance"},
            "provenance_bytes": len(tags.get("provenance", "").encode("utf-8")), "warnings": warnings + yt_warnings}
