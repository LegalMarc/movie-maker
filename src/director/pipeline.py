"""Asset preparation shared by the CLI commands: scan -> score -> clock fix -> dedupe."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

from src.core import safety
from src.core.config import MEDIA_DIR
from src.core.manifest import ProjectManifest
from src.core.models import MediaAsset
from src.curate.dedupe import CurationReport, filter_assets
from src.curate.scorer import MediaScorer
from src.geo.gps import apply_camera_offsets
from src.ingest.scanner import MediaScanner

logger = logging.getLogger(__name__)


def resolve_media_dir(manifest: Optional[ProjectManifest], media_dir: Optional[Path]) -> Path:
    """Explicit argument wins, then the manifest (relative to the repo root), then the default."""
    if media_dir:
        p = Path(media_dir)
    elif manifest and manifest.media_dir:
        p = Path(manifest.media_dir)
        p = p if p.is_absolute() else Path(__file__).resolve().parents[2] / p
    else:
        p = Path(MEDIA_DIR)
    safety.register_media_root(p)
    return p


def scan_and_score(media_dir: Path, manifest: Optional[ProjectManifest] = None) -> List[MediaAsset]:
    assets = MediaScorer().score_assets(MediaScanner(media_dir).scan())
    if manifest and manifest.camera_offsets:
        n = apply_camera_offsets(assets, manifest.camera_offsets)
        logger.info("applied camera offsets to %d assets", n)
    return assets


def prepare_assets(
    media_dir: Path, manifest: Optional[ProjectManifest] = None
) -> Tuple[List[MediaAsset], CurationReport]:
    """Scan, score, apply per-camera clock offsets, then drop junk and near-duplicates."""
    assets = scan_and_score(media_dir, manifest)
    if manifest and manifest.exclude:
        assets = [a for a in assets if not manifest.is_excluded(a.id)]
    return filter_assets(assets)
