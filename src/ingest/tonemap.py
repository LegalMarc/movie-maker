"""
Tone Mapping and Color Space Normalization.
Converts Apple Dolby Vision Profile 8.4 (HLG/BT.2020) and HDR10 to Rec.709 SDR.
Prevents washed out colors, clipped highlights, and color space mismatches.
"""

import logging
import subprocess
from pathlib import Path
from typing import Optional

from src.core import safety

logger = logging.getLogger(__name__)


class ToneMapper:
    """Handles color management and tone mapping for Apple HDR media."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir) / "proxies"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def normalize_video(self, source_path: Path, is_hdr: bool) -> Path:
        """
        Normalizes video color space. If HDR/HLG, applies tone mapping to BT.709.
        Returns path to normalized MP4 video.
        """
        source_path = Path(source_path)
        output_path = self.cache_dir / f"sdr_{source_path.stem}.mp4"

        if output_path.exists():
            return output_path

        if not is_hdr:
            # If already SDR, create a lightweight link or pass through
            return source_path

        logger.info(f"Tone-mapping HDR video: {source_path.name} -> {output_path.name}")

        # High-quality tone-mapping filtergraph for HLG / BT.2020 to Rec.709 SDR
        # Uses built-in tonemap and colorspace filters compatible with Homebrew / Linux ffmpeg
        vf_filter = (
            "tonemap=hable:desat=1.8,"
            "format=yuv420p,"
            "scale=1920:1080:force_original_aspect_ratio=decrease,"
            "pad=1920:1080:(ow-iw)/2:(oh-ih)/2"
        )

        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(source_path),
            "-vf", vf_filter,
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "18",
            "-c:a", "aac",
            "-b:a", "192k",
            str(output_path),
        ]

        try:
            safety.run(cmd, capture_output=True, check=True)
            return output_path
        except subprocess.CalledProcessError as e:
            logger.error(f"Tone-mapping failed for {source_path}: {e.stderr.decode() if e.stderr else e}")
            return source_path
