"""Content tags per shot: what the picture shows, in words (V6).

Sources, cheapest first, all cached and all optional:

* Apple Vision classification labels and fast OCR from ``curate.dedupe`` (already computed for every asset)
* accurate OCR (Portuguese and English) on a 1600 px decode, run only where fast OCR saw text
* a local vision-language caption, read from ``data/cache/tags/captions.json`` when ``scripts/caption_assets.py``
  has produced it (one sentence per asset; never required)
* capture time (hour of day) and place from the asset

``ShotTags.text`` joins everything that is a word; the sync matcher scores sentences against it.
The module knows no places or people.
"""

from __future__ import annotations

import hashlib
import json
import logging
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from src.core.config import CACHE_DIR
from src.core.models import MediaAsset, MediaType

logger = logging.getLogger(__name__)

TAGS_DIR = Path(CACHE_DIR) / "tags"
CAPTIONS_FILE = TAGS_DIR / "captions.json"
OCR_CACHE_VERSION = 1
OCR_TRIGGER_CHARS = 6        # run accurate OCR when fast OCR read at least this many characters
OCR_MIN_CONF = 0.5
OCR_DECODE_PX = 1600
LABEL_MIN_CONF = 0.15        # labels weaker than this are not evidence

_lock = threading.Lock()


@dataclass
class ShotTags:
    asset_id: str
    labels: Dict[str, float] = field(default_factory=dict)  # Vision classification, confidence by label
    ocr: str = ""                                            # recognised text (accurate pass when available)
    caption: str = ""                                        # local VLM caption, may be empty
    hour: Optional[float] = None                             # capture hour of day, 0..24
    faces: int = 0
    principals: int = 0
    luma: float = 128.0
    video: bool = False

    @property
    def label_words(self) -> Dict[str, float]:
        """Label name (underscores to spaces) to confidence, strongest evidence only."""
        return {k.replace("_", " "): v for k, v in self.labels.items() if v >= LABEL_MIN_CONF}

    @property
    def text(self) -> str:
        return " ".join([self.caption, self.ocr, " ".join(self.label_words)]).strip()


# --------------------------------------------------------------------- captions

_captions: Optional[Dict[str, str]] = None


def captions() -> Dict[str, str]:
    global _captions
    with _lock:
        if _captions is None:
            try:
                _captions = json.loads(CAPTIONS_FILE.read_text()) if CAPTIONS_FILE.exists() else {}
            except Exception:
                _captions = {}
        return _captions


def reload_captions() -> None:
    global _captions
    with _lock:
        _captions = None


# -------------------------------------------------------------------------- OCR

def _ocr_key(asset: MediaAsset) -> str:
    p = Path(asset.file_path)
    try:
        st = p.stat()
        sig = f"{p}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        sig = f"{p}|missing"
    from src.ingest import raw
    if raw.is_raw(p):
        sig += f"|raw{raw.cache_signature(p)}"   # OCR reads a developed decode of the still
    return hashlib.sha1(f"ocr{OCR_CACHE_VERSION}|{sig}".encode()).hexdigest()[:20]


def _accurate_ocr(thumb_or_path: str) -> str:
    import Vision
    from Foundation import NSURL

    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(NSURL.fileURLWithPath_(thumb_or_path), None)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    req.setUsesLanguageCorrection_(True)
    try:
        req.setRecognitionLanguages_(["pt-PT", "en-US", "es-ES", "fr-FR"])
    except Exception:
        pass
    ok, err = handler.performRequests_error_([req], None)
    if not ok:
        raise RuntimeError(f"OCR failed: {err}")
    words = []
    for o in req.results() or []:
        c = o.topCandidates_(1)
        if c and c[0].confidence() >= OCR_MIN_CONF:
            words.append(str(c[0].string()))
    return " ".join(words)[:400]


def ocr_pending(asset: MediaAsset, info) -> bool:
    """True when ``ocr_text`` would run the accurate pass: fast OCR saw text and no result is cached yet."""
    if info is None or info.error or info.text_chars < OCR_TRIGGER_CHARS:
        return False
    return not (TAGS_DIR / f"ocr_{_ocr_key(asset)}.txt").exists()


def ocr_text(asset: MediaAsset, info=None) -> str:
    """Accurate OCR text of a still or a video's representative frame (cached). Empty when fast OCR saw almost nothing."""
    from src.curate.dedupe import analyze

    info = info or analyze(asset)
    if info.error or info.text_chars < OCR_TRIGGER_CHARS:
        return info.text_sample if not info.error else ""
    TAGS_DIR.mkdir(parents=True, exist_ok=True)
    f = TAGS_DIR / f"ocr_{_ocr_key(asset)}.txt"
    if f.exists():
        return f.read_text()
    import objc

    text = info.text_sample
    try:
        with objc.autorelease_pool():
            if asset.media_type == MediaType.VIDEO:
                text = _accurate_ocr(info.thumb_path)
            else:
                from src.curate.dedupe import _still_thumbnail
                with tempfile.TemporaryDirectory(prefix="ocr_") as td:
                    jpg = Path(td) / "x.jpg"
                    _still_thumbnail(asset.file_path, jpg, OCR_DECODE_PX)
                    text = _accurate_ocr(str(jpg))
    except Exception as e:
        logger.warning("tags: accurate OCR failed for %s: %s", asset.id, e)
    f.write_text(text)
    return text


# ------------------------------------------------------------------------- tags

def tags_for(asset: MediaAsset, principals=None, use_ocr: bool = True) -> ShotTags:
    from src.curate.dedupe import analyze

    info = analyze(asset)
    t = asset.created_at
    st = ShotTags(
        asset_id=asset.id, labels=dict(info.labels), ocr=(ocr_text(asset, info) if use_ocr else info.text_sample),
        caption=captions().get(asset.id, ""), hour=(t.hour + t.minute / 60.0) if isinstance(t, datetime) else None,
        faces=info.faces, luma=max(info.luma, 0.0), video=asset.media_type == MediaType.VIDEO)
    if principals is not None and info.faces > 0:
        try:
            st.principals = principals.presence(asset).principal_faces
        except Exception:
            pass
    return st


def tags_many(assets: Sequence[MediaAsset], principals=None, use_ocr: bool = True) -> Dict[str, ShotTags]:
    return {a.id: tags_for(a, principals, use_ocr) for a in assets}
