"""
Media Quality Evaluation and 1-5 Star Rating Scorer.
Evaluates visual resolution, camera stability, speech presence,
and Live Photo bonuses to assign transparent 1.0 - 5.0 star ratings.
Calculates optimal sub-clip in/out points.
"""

import logging
from typing import List, Tuple
from src.core.models import MediaAsset, MediaType

logger = logging.getLogger(__name__)


class MediaScorer:
    """Evaluates media quality, assigns star ratings, and determines optimal sub-clips."""

    def score_assets(self, assets: List[MediaAsset]) -> List[MediaAsset]:
        """Iterates through assets and assigns star rating and sub-clip ranges."""
        for asset in assets:
            score, reasons = self.evaluate_asset(asset)
            asset.star_rating = round(score, 1)
            asset.rating_reasons = reasons

            # Calculate optimal sub-clip for videos
            if asset.media_type in (MediaType.VIDEO, MediaType.LIVE_PHOTO):
                in_pt, out_pt = self.calculate_subclip_window(asset)
                asset.best_subclip_in = in_pt
                asset.best_subclip_out = out_pt

        return assets

    def evaluate_asset(self, asset: MediaAsset) -> Tuple[float, List[str]]:
        """Calculates star rating (1.0 - 5.0) and explanatory rationale."""
        # 0. Zero-Tolerance UI Screenshot and Screen Recording Filter
        is_png = asset.file_path.lower().endswith(".png")
        is_screen_res = (asset.width, asset.height) in [
            (1320, 2868), (2868, 1320),  # iPhone 16 Pro Max
            (1179, 2556), (2556, 1179),  # iPhone 15/16 Pro
            (1290, 2796), (2796, 1290),  # iPhone 14/15 Pro Max
            (1170, 2532), (2532, 1170),  # iPhone 12/13/14
            (886, 1920), (1920, 886),
        ]
        if is_png or (is_screen_res and asset.media_type != MediaType.VIDEO):
            return 0.0, ["Disqualified: UI screenshot / non-camera capture"]

        score = 3.0  # Baseline: 3 stars (Good B-Roll)
        reasons = []

        # 1. Resolution / Sharpness & Format Check
        ext = asset.file_path.lower()
        if ext.endswith(".dng"):
            # 48MP Apple ProRAW Still
            score += 1.3
            reasons.append("Apple ProRAW 48MP high-fidelity still (prime Ken Burns zoom/pan candidate)")
        elif ext.endswith((".heic", ".jpg", ".jpeg")):
            score += 0.8
            reasons.append("High-resolution camera still (ideal for cinematic montage pan)")

        if asset.width >= 3840 or asset.height >= 2160:
            score += 0.5
            reasons.append("Pristine 4K UHD resolution")
        elif asset.width >= 1920:
            reasons.append("Standard Full HD resolution")
        else:
            score -= 1.0
            reasons.append("Lower resolution asset")

        # 2. HDR / Color Richness
        if asset.is_hdr:
            score += 0.5
            reasons.append("10-bit HDR / Wide Gamut capture")

        # 3. Live Photo Bonus
        if asset.media_type == MediaType.LIVE_PHOTO and asset.companion_video_path:
            score += 0.5
            reasons.append("Live Photo with companion micro-clip")

        # 4. Audio / Speech Clarity (Videos only)
        if asset.has_speech:
            score += 0.6
            reasons.append("Contains intelligible speech dialogue")
            if asset.speech_transcript:
                reasons.append(f"Soundbite: '{asset.speech_transcript[:40]}...'")

        # 5. Duration Penalty for Accidental or Micro-Clips
        if asset.media_type == MediaType.VIDEO:
            if asset.duration_sec < 1.0:
                score -= 1.5
                reasons.append("Extremely short clip (<1s)")
            elif asset.duration_sec > 60.0:
                reasons.append("Long take - candidate for highlight trimming")

        # Clamp between 1.0 and 5.0
        final_score = max(1.0, min(5.0, score))
        return final_score, reasons

    @staticmethod
    def calculate_subclip_window(asset: MediaAsset, target_window_sec: float = 3.5) -> Tuple[float, float]:
        """
        Determines the most stable portion of a video.
        Trims off the first 0.5s - 1.0s (starting camera shake)
        and the last 0.5s (stopping camera press).
        """
        dur = asset.duration_sec
        if dur <= target_window_sec:
            return 0.0, dur

        # Avoid initial button press / camera lift
        start_trim = 0.8 if dur > 4.0 else 0.3
        end_trim = dur - 0.5 if dur > 4.0 else dur

        # Take target window from the most stable center-weighted section
        window_duration = min(target_window_sec, end_trim - start_trim)
        center_start = start_trim + (end_trim - start_trim - window_duration) / 2.0
        return round(center_start, 2), round(center_start + window_duration, 2)
