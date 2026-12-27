"""
Universal Ingestion and Fast Metadata Scanner for iPhone Media.
Detects HEIC photos, DNG raw files, Live Photo pairs (.HEIC + .MOV), and 4K HDR videos.
Extracts GPS, timestamps, orientation, and color space characteristics.
Includes manifest caching for high performance on large media sets (500+ files).
"""

import json
import logging
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import ExifTags, Image
import pillow_heif

from src.core import safety
from src.core.config import CACHE_DIR, PHOTO_EXTENSIONS, VIDEO_EXTENSIONS
from src.core.models import MediaAsset, MediaType

logger = logging.getLogger(__name__)


class MediaScanner:
    """Scans and extracts metadata from local iPhone media folders."""

    def __init__(self, media_dir: Path, cache_dir: Path = CACHE_DIR):
        self.media_dir = Path(media_dir)
        safety.register_media_root(self.media_dir)
        self.cache_dir = safety.assert_not_in_media(Path(cache_dir))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_cache_file = self.cache_dir / "scan_manifest.json"

    def scan(self, force_refresh: bool = False) -> List[MediaAsset]:
        """Scans directory, links Live Photos, and populates MediaAsset items with caching."""
        if not self.media_dir.exists():
            logger.warning(f"Media directory does not exist: {self.media_dir}")
            return []

        # Load existing cache if available
        cached_assets: Dict[str, dict] = {}
        if not force_refresh and self.manifest_cache_file.exists():
            try:
                with open(self.manifest_cache_file, "r") as f:
                    raw_data = json.load(f)
                    cached_assets = {item["id"]: item for item in raw_data}
            except Exception:
                cached_assets = {}

        all_files = [p for p in self.media_dir.rglob("*") if p.is_file() and not p.name.startswith(".")]
        photo_files = {p.stem.lower(): p for p in all_files if p.suffix.lower() in PHOTO_EXTENSIONS}
        video_files = {p.stem.lower(): p for p in all_files if p.suffix.lower() in VIDEO_EXTENSIONS}

        assets: List[MediaAsset] = []
        consumed_videos = set()
        manifest_updated = False

        # 1. Process Photos and identify Live Photo pairs
        for stem, photo_path in photo_files.items():
            companion_video = video_files.get(stem)
            is_live_photo = False
            companion_path_str = None

            if companion_video:
                is_live_photo = True
                companion_path_str = str(companion_video)
                consumed_videos.add(companion_video)

            # Check cache
            if photo_path.name in cached_assets and "camera_model" in cached_assets[photo_path.name]:
                asset_data = cached_assets[photo_path.name]
                if companion_path_str and not asset_data.get("companion_video_path"):
                    asset_data["companion_video_path"] = companion_path_str
                    asset_data["media_type"] = MediaType.LIVE_PHOTO.value
                assets.append(MediaAsset.model_validate(asset_data))
                continue

            photo_meta = self._probe_photo(photo_path)
            asset = MediaAsset(
                id=photo_path.name,
                file_path=str(photo_path),
                media_type=MediaType.LIVE_PHOTO if is_live_photo else MediaType.PHOTO,
                companion_video_path=companion_path_str,
                created_at=photo_meta.get("created_at"),
                gps_lat=photo_meta.get("gps_lat"),
                gps_lon=photo_meta.get("gps_lon"),
                altitude_m=photo_meta.get("altitude"),
                width=photo_meta.get("width", 1920),
                height=photo_meta.get("height", 1080),
                orientation=photo_meta.get("orientation", 1),
                duration_sec=0.0,
                is_hdr=photo_meta.get("is_hdr", False),
                color_space=photo_meta.get("color_space"),
                camera_model=photo_meta.get("camera_model"),
            )
            assets.append(asset)
            cached_assets[asset.id] = asset.model_dump(mode="json")
            manifest_updated = True

        # 2. Process standalone videos
        for stem, video_path in video_files.items():
            if video_path in consumed_videos:
                continue

            # Check cache
            if video_path.name in cached_assets and "camera_model" in cached_assets[video_path.name]:
                assets.append(MediaAsset.model_validate(cached_assets[video_path.name]))
                continue

            vid_meta = self._probe_video(video_path)
            asset = MediaAsset(
                id=video_path.name,
                file_path=str(video_path),
                media_type=MediaType.VIDEO,
                created_at=vid_meta.get("created_at"),
                gps_lat=vid_meta.get("gps_lat"),
                gps_lon=vid_meta.get("gps_lon"),
                altitude_m=vid_meta.get("altitude"),
                width=vid_meta.get("width", 1920),
                height=vid_meta.get("height", 1080),
                duration_sec=vid_meta.get("duration", 0.0),
                is_hdr=vid_meta.get("is_hdr", False),
                color_space=vid_meta.get("color_space"),
                camera_model=vid_meta.get("camera_model"),
                best_subclip_in=0.0,
                best_subclip_out=min(vid_meta.get("duration", 0.0), 4.0),
            )
            assets.append(asset)
            cached_assets[asset.id] = asset.model_dump(mode="json")
            manifest_updated = True

        # Save manifest cache if newly probed
        if manifest_updated:
            try:
                with open(self.manifest_cache_file, "w") as f:
                    json.dump([a.model_dump(mode="json") for a in assets], f, indent=2)
            except Exception as e:
                logger.warning(f"Could not write manifest cache: {e}")

        # Sort assets chronologically
        assets.sort(key=lambda a: a.created_at or datetime.min)
        return assets

    def _probe_photo(self, file_path: Path) -> Dict:
        """Fast header extraction for HEIC, JPG, PNG, DNG."""
        meta = {
            "width": 1920,
            "height": 1080,
            "created_at": None,
            "gps_lat": None,
            "gps_lon": None,
            "altitude": None,
            "orientation": 1,
            "is_hdr": False,
            "color_space": "srgb",
        }

        ext = file_path.suffix.lower()
        if ext == ".heic":
            try:
                heif_info = pillow_heif.open_heif(file_path)
                meta["width"], meta["height"] = heif_info.size
                exif_bytes = heif_info.info.get("exif")
                if exif_bytes:
                    img = Image.new("RGB", (1, 1))
                    img._exif = Image.Exif()
                    img._exif.load(exif_bytes)
                    self._extract_exif_dict(img._exif, meta)
                return meta
            except Exception:
                pass

        # Standard image fallback (JPG, PNG, DNG)
        try:
            with Image.open(file_path) as img:
                meta["width"], meta["height"] = img.size
                exif = img.getexif()
                if exif:
                    self._extract_exif_dict(exif, meta)
        except Exception:
            pass

        return meta

    def _extract_exif_dict(self, exif: Image.Exif, meta: dict):
        """Extracts date, orientation, and GPS from PIL Exif object."""
        if 272 in exif:
            meta["camera_model"] = str(exif[272]).strip() or None
        # Orientation
        if 274 in exif:
            meta["orientation"] = int(exif[274])

        # Date original
        date_str = exif.get(306) or exif.get(36867) or exif.get(36868)
        if date_str:
            meta["created_at"] = self._parse_iso_date(str(date_str))

        # GPS Info IFD (34853)
        try:
            gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
            if gps_ifd:
                lat_ref = gps_ifd.get(1, "N")
                lat_dms = gps_ifd.get(2)
                lon_ref = gps_ifd.get(3, "W")
                lon_dms = gps_ifd.get(4)
                alt = gps_ifd.get(6)

                if lat_dms and lon_dms:
                    meta["gps_lat"] = self._dms_to_dd(lat_dms, lat_ref)
                    meta["gps_lon"] = self._dms_to_dd(lon_dms, lon_ref)
                if alt:
                    meta["altitude"] = float(alt)
        except Exception:
            pass

    @staticmethod
    def _dms_to_dd(dms: Tuple, ref: str) -> float:
        """Converts degrees/minutes/seconds tuple to decimal degrees."""
        d, m, s = float(dms[0]), float(dms[1]), float(dms[2])
        dd = d + m / 60.0 + s / 3600.0
        if ref.upper() in ("S", "W"):
            dd = -dd
        return round(dd, 5)

    def _probe_video(self, file_path: Path) -> Dict:
        """Runs ffprobe on video to extract duration, color space, and GPS tags."""
        cmd = [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(file_path),
        ]
        meta = {
            "width": 1920,
            "height": 1080,
            "duration": 0.0,
            "created_at": None,
            "gps_lat": None,
            "gps_lon": None,
            "altitude": None,
            "orientation": 1,
            "is_hdr": False,
            "color_space": None,
        }

        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            data = json.loads(res.stdout)
        except Exception:
            return meta

        format_data = data.get("format", {})
        tags = format_data.get("tags", {})

        # the QuickTime creationdate is capture time in local wall time; creation_time can be an export time
        date_str = tags.get("com.apple.quicktime.creationdate") or tags.get("creation_time") or tags.get("date")
        if date_str:
            meta["created_at"] = self._parse_iso_date(date_str)

        model = tags.get("com.apple.quicktime.model")
        if model:
            meta["camera_model"] = str(model).strip()

        loc_str = tags.get("location") or tags.get("com.apple.quicktime.location.ISO6709")
        if loc_str:
            lat, lon, alt = self._parse_iso6709(loc_str)
            if lat is not None:
                meta["gps_lat"] = lat
                meta["gps_lon"] = lon
                meta["altitude"] = alt

        for s in data.get("streams", []):
            if s.get("codec_type") == "video":
                meta["width"] = int(s.get("width", 1920))
                meta["height"] = int(s.get("height", 1080))
                if "duration" in s:
                    try:
                        meta["duration"] = float(s["duration"])
                    except ValueError:
                        pass
                color_transfer = s.get("color_transfer", "")
                color_primaries = s.get("color_primaries", "")
                meta["color_space"] = color_primaries
                if "arib-std-b67" in color_transfer or "smpte2084" in color_transfer or "bt2020" in color_primaries:
                    meta["is_hdr"] = True
                break

        if meta["duration"] == 0.0 and "duration" in format_data:
            try:
                meta["duration"] = float(format_data["duration"])
            except ValueError:
                pass

        return meta

    @staticmethod
    def _parse_iso_date(date_str: str) -> Optional[datetime]:
        """Parses common ISO or QuickTime timestamp formats."""
        if not date_str:
            return None
        # Try native Python 3.11+ fromisoformat
        clean_str = date_str.strip().replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(clean_str)
            return dt.replace(tzinfo=None)
        except Exception:
            pass

        for fmt in (
            "%Y-%m-%dT%H:%M:%S.%fZ",
            "%Y-%m-%dT%H:%M:%SZ",
            "%Y-%m-%d %H:%M:%S",
            "%Y:%m:%d %H:%M:%S",
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%d %H:%M:%S%z",
        ):
            try:
                dt = datetime.strptime(date_str, fmt)
                return dt.replace(tzinfo=None)
            except Exception:
                continue
        return None

    @staticmethod
    def _parse_iso6709(loc_str: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """Parses ISO 6709 string format (+32.7000-016.7000+010.000/)."""
        match = re.match(r"([+-]\d+\.?\d*)([+-]\d+\.?\d*)([+-]\d+\.?\d*)?", loc_str)
        if match:
            lat = float(match.group(1))
            lon = float(match.group(2))
            alt = float(match.group(3)) if match.group(3) else None
            return round(lat, 5), round(lon, 5), alt
        return None, None, None
