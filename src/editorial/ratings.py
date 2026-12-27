"""Star ratings as standard metadata (plan E4).

Read: ``xmp:Rating`` / EXIF ``Rating`` from the original (HEIC, JPEG, DNG, MOV) and from a sibling
``<name>.xmp`` sidecar that Lightroom, Apple Photos exports or the user's own tools may have written.
Sources are tried in this order, first hit wins: exiftool (if installed), macOS ImageIO, a raw scan of
the embedded XMP packet, ffprobe container tags. ``-1`` (Lightroom's "rejected") is reported as
``rejected=True``; ``0`` means unrated.

Write: XMP sidecars only, never the originals. By default they go to ``projects/<name>/sidecars/``;
``next_to_media=True`` (opt-in) writes ``<media stem>.xmp`` beside the original and refuses to touch a
sidecar this tool did not create. ``xmp:Rating`` carries the human rating only (so other tools never
show an agent guess as the owner's opinion); the agent's rating, the decision and the source live in
the ``mm:`` namespace.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union
from xml.sax.saxutils import quoteattr

from src.core import safety
from src.editorial.db import jdump, jload, now_iso

logger = logging.getLogger(__name__)

MM_NS = "https://movie-maker.local/ns/1.0/"
GENERATOR = "movie-maker-review"
_PERCENT_TO_STARS = [(1, 1), (25, 2), (50, 3), (75, 4), (99, 5)]


@dataclass
class FileRating:
    stars: Optional[int]      # 1..5, None when unrated
    rejected: bool
    source: str               # 'exiftool' | 'imageio' | 'xmp' | 'sidecar' | 'ffprobe'


def _to_rating(value, source: str, percent: bool = False) -> Optional[FileRating]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if percent:
        v = next((s for p, s in reversed(_PERCENT_TO_STARS) if v >= p), 0)
    if v < 0:
        return FileRating(None, True, source)
    if v == 0:
        return None
    return FileRating(max(1, min(5, int(round(v)))), False, source)


_XMP_ATTR = re.compile(rb"xmp:Rating\s*=\s*[\"'](-?\d+)[\"']")
_XMP_ELEM = re.compile(rb"<xmp:Rating>\s*(-?\d+)\s*</xmp:Rating>")


def _from_xmp_bytes(data: bytes, source: str) -> Optional[FileRating]:
    m = _XMP_ATTR.search(data) or _XMP_ELEM.search(data)
    return _to_rating(m.group(1).decode(), source) if m else None


def _sidecar_candidates(path: Path) -> List[Path]:
    return [path.with_suffix(".xmp"), path.with_suffix(".XMP"), Path(str(path) + ".xmp")]


def _read_sidecar(path: Path) -> Optional[FileRating]:
    for sc in _sidecar_candidates(path):
        if sc.exists():
            data = sc.read_bytes()
            if GENERATOR.encode() in data:  # our own file: the rating is a decision, not a prior
                continue
            r = _from_xmp_bytes(data, "sidecar")
            if r:
                return r
    return None


def _read_exiftool(path: Path) -> Optional[FileRating]:
    exe = shutil.which("exiftool")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "-j", "-n", "-XMP:Rating", "-EXIF:Rating", "-EXIF:RatingPercent", str(path)],
                             capture_output=True, text=True, timeout=30).stdout
        d = (json.loads(out) or [{}])[0]
    except Exception:
        return None
    for key, pct in (("Rating", False), ("RatingPercent", True)):
        if d.get(key) is not None:
            r = _to_rating(d[key], "exiftool", percent=pct)
            if r or d.get(key) in (0, -1):
                return r
    return None


def _read_imageio(path: Path) -> Optional[FileRating]:
    try:
        import Quartz
        from Foundation import NSURL
    except ImportError:
        return None
    try:
        src = Quartz.CGImageSourceCreateWithURL(NSURL.fileURLWithPath_(str(path)), None)
        if src is None:
            return None
        md = Quartz.CGImageSourceCopyMetadataAtIndex(src, 0, None)
        if md is not None:
            tag = Quartz.CGImageMetadataCopyTagWithPath(md, None, "xmp:Rating")
            if tag is not None:
                return _to_rating(Quartz.CGImageMetadataTagCopyValue(tag), "imageio")
    except Exception as e:
        logger.debug("imageio rating failed for %s: %s", path, e)
    return None


def _read_embedded_xmp(path: Path, head: int = 4 << 20, tail: int = 1 << 20) -> Optional[FileRating]:
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            chunk = f.read(head)
            r = _from_xmp_bytes(chunk, "xmp")
            if r or size <= head:
                return r
            f.seek(max(head, size - tail))
            return _from_xmp_bytes(f.read(tail), "xmp")
    except OSError:
        return None


def _read_ffprobe(path: Path) -> Optional[FileRating]:
    try:
        out = subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(path)],
                             capture_output=True, text=True, timeout=30).stdout
        d = json.loads(out or "{}")
    except Exception:
        return None
    tag_sets = [d.get("format", {}).get("tags", {})] + [s.get("tags", {}) for s in d.get("streams", [])]
    for tags in tag_sets:
        for k, v in (tags or {}).items():
            if "rating" in k.lower():
                r = _to_rating(v, "ffprobe")
                if r:
                    return r
    return None


def read_file_rating(path: Union[str, Path]) -> Optional[FileRating]:
    """The rating stored in or beside an original, or None. Never writes anything."""
    p = Path(path)
    if not p.exists():
        return None
    r = _read_sidecar(p)
    if r:
        return r
    is_video = p.suffix.lower() in (".mov", ".mp4", ".m4v")
    steps = (_read_exiftool, _read_embedded_xmp, _read_ffprobe) if is_video else (_read_exiftool, _read_imageio, _read_embedded_xmp)
    for fn in steps:
        r = fn(p)
        if r:
            return r
    return None


def scan_file_ratings(paths: Dict[str, Union[str, Path]], workers: int = 8) -> Dict[str, FileRating]:
    """{asset_id: FileRating} for every asset that carries a rating."""
    def one(item):
        aid, p = item
        try:
            return aid, read_file_rating(p)
        except Exception as e:  # a bad file never blocks the scan
            logger.warning("rating read failed for %s: %s", p, e)
            return aid, None
    with ThreadPoolExecutor(workers) as ex:
        return {aid: r for aid, r in ex.map(one, paths.items()) if r}


# ------------------------------------------------------------------ database

def refresh_human_stars(conn) -> int:
    """Effective human rating per asset: a review decision wins over the file rating. Returns rows changed."""
    decided = {r["target_id"]: jload(r["value"]) for r in
               conn.execute("SELECT target_id, value FROM decisions WHERE target_kind='asset' AND field='stars'")}
    n = 0
    conn.execute("BEGIN")
    try:
        for r in conn.execute("SELECT asset_id, file_rating, file_rating_source, human_stars, rating_source FROM assets").fetchall():
            stars, src = None, None
            d = decided.get(r["asset_id"])
            if d is not None:
                stars, src = int(d), "review"
            elif r["file_rating"] is not None:
                stars, src = r["file_rating"], r["file_rating_source"]
            if (stars, src) != (r["human_stars"], r["rating_source"]):
                conn.execute("UPDATE assets SET human_stars=?, rating_source=?, updated_at=? WHERE asset_id=?", (stars, src, now_iso(), r["asset_id"]))
                n += 1
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return n


def read_ratings_into_db(conn, workers: int = 8) -> Dict[str, int]:
    """(Re)read the file ratings of every asset in the database. Returns counts by source."""
    paths = {r["asset_id"]: r["path"] for r in conn.execute("SELECT asset_id, path FROM assets WHERE COALESCE(media_type, '') != 'other'")}
    found = scan_file_ratings(paths, workers)
    conn.execute("BEGIN")
    try:
        for aid in paths:
            fr = found.get(aid)
            conn.execute("UPDATE assets SET file_rating=?, file_rating_source=? WHERE asset_id=?",
                         (fr.stars if fr else None, fr.source if fr else None, aid))
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    refresh_human_stars(conn)
    counts: Dict[str, int] = {}
    for fr in found.values():
        counts[fr.source] = counts.get(fr.source, 0) + 1
    return counts


# ------------------------------------------------------------------- sidecars

def sidecar_xml(asset_id: str, agent_stars: Optional[float], human_stars: Optional[int], source: Optional[str],
                must: bool = False, never: bool = False) -> str:
    attrs = []
    if human_stars is not None:
        attrs.append(f"xmp:Rating={quoteattr(str(int(human_stars)))}")
    if agent_stars is not None:
        attrs.append(f"mm:AgentRating={quoteattr(f'{agent_stars:.1f}')}")
    if source:
        attrs.append(f"mm:RatingSource={quoteattr(source)}")
    if must:
        attrs.append('mm:MustUse="True"')
    if never:
        attrs.append('mm:NeverUse="True"')
    attrs.append(f"mm:Generator={quoteattr(GENERATOR)}")
    attrs.append(f"mm:AssetId={quoteattr(asset_id)}")
    body = "\n    ".join(attrs)
    return (
        '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="movie-maker">\n'
        ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        '  <rdf:Description rdf:about=""\n'
        '    xmlns:xmp="http://ns.adobe.com/xap/1.0/"\n'
        f'    xmlns:mm="{MM_NS}"\n'
        f"    {body}/>\n"
        " </rdf:RDF>\n"
        "</x:xmpmeta>\n"
        '<?xpacket end="w"?>\n'
    )


def write_sidecars(conn, project_root: Union[str, Path], next_to_media: bool = False,
                   asset_ids: Optional[Iterable[str]] = None, only_decided: bool = False) -> Dict[str, List[str]]:
    """Write one XMP sidecar per asset. Returns {'written': [...], 'skipped_foreign': [...], 'unchanged': [...]}.

    ``only_decided`` limits the output to assets with a human rating or a must/never decision (the sensible
    choice with ``next_to_media``). Originals are never opened for writing."""
    root = Path(project_root)
    ids = set(asset_ids) if asset_ids is not None else None
    flags: Dict[str, Dict[str, bool]] = {}
    for r in conn.execute("SELECT target_id, field, value FROM decisions WHERE target_kind='asset' AND field IN ('must','never')"):
        flags.setdefault(r["target_id"], {})[r["field"]] = bool(jload(r["value"]))
    report: Dict[str, List[str]] = {"written": [], "skipped_foreign": [], "unchanged": []}
    for a in conn.execute("SELECT asset_id, path, agent_stars, human_stars, rating_source FROM assets WHERE COALESCE(media_type, '') != 'other'").fetchall():
        aid = a["asset_id"]
        if ids is not None and aid not in ids:
            continue
        f = flags.get(aid, {})
        src = a["rating_source"]
        # beside the media only decisions made in review are written; a rating that came from the file is already there
        stars = a["human_stars"] if (not next_to_media or src == "review") else None
        if only_decided and stars is None and not f.get("must") and not f.get("never"):
            continue
        xml = sidecar_xml(aid, a["agent_stars"], stars, src if stars is not None else None, f.get("must", False), f.get("never", False))
        if next_to_media:
            target = safety.assert_sidecar_beside_media(Path(a["path"]).with_suffix(".xmp"))
        else:
            target = safety.assert_not_in_media(root / "sidecars" / (Path(a["path"]).stem + ".xmp"))
        if target.exists():
            old = target.read_text(encoding="utf-8", errors="replace")
            if GENERATOR not in old:
                report["skipped_foreign"].append(str(target))
                continue
            if old == xml:
                report["unchanged"].append(str(target))
                continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(xml, encoding="utf-8")
        report["written"].append(str(target))
    return report
