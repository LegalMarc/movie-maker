"""
Spatio-temporal clustering of media into narrative chapters.

With a :class:`~src.core.manifest.ProjectManifest` the chapters, their order and the
rules that claim assets come from the manifest (first matching chapter wins). Without
one, assets are grouped generically by time gap and distance and given automatic names
("Day 3 · 32.84°, -16.76°") and empty scripts, ready to be written out as a draft
manifest by ``movie-maker init``.
"""

import math
from datetime import datetime
from typing import Dict, List, Optional, Sequence

from src.core.manifest import ProjectManifest, haversine_km
from src.core.models import LocationCluster, MediaAsset
from src.geo.gps import infer_gps


class GeoClusterer:
    """Clusters media by space and time into documentary chapters."""

    def __init__(self, max_distance_km: float = 8.0, max_time_gap_hours: float = 12.0, min_cluster_assets: int = 4):
        self.max_distance_km = max_distance_km
        self.max_time_gap_hours = max_time_gap_hours
        self.min_cluster_assets = min_cluster_assets

    # ------------------------------------------------------------------ API
    def cluster(self, assets: List[MediaAsset], manifest: Optional[ProjectManifest] = None) -> List[LocationCluster]:
        sorted_assets = sorted(assets, key=lambda a: a.created_at or datetime.min)
        infer_gps(sorted_assets)
        if manifest is None:
            return self._cluster_generic(sorted_assets)
        return self._cluster_manifest(sorted_assets, manifest)

    # ------------------------------------------------------- manifest driven
    def _cluster_manifest(self, sorted_assets: List[MediaAsset], manifest: ProjectManifest) -> List[LocationCluster]:
        region = manifest.region
        pool = [a for a in sorted_assets
                if (region is None or region.contains(a)) and not manifest.is_excluded(a.id)]

        clusters: List[LocationCluster] = []
        claimed = set()
        for ch in manifest.chapters:
            ids: List[str] = []
            for a in pool:
                if a.id not in claimed and ch.match.matches(a):
                    ids.append(a.id)
                    claimed.add(a.id)
            if len(ids) < ch.min_assets and ch.fallback_match is not None:
                for a in pool:
                    if a.id not in claimed and ch.fallback_match.matches(a):
                        ids.append(a.id)
                        claimed.add(a.id)

            idset = set(ids)
            timed = [a.created_at for a in pool if a.id in idset and a.created_at]
            clusters.append(LocationCluster(
                cluster_id=ch.id,
                name=ch.name,
                lat=ch.center.lat,
                lon=ch.center.lon,
                start_time=min(timed) if timed else None,
                end_time=max(timed) if timed else None,
                script=ch.script,
                ambience_hint=ch.ambience_hint,
                prefer=list(ch.prefer),
                media_ids=ids,
                card_kicker=ch.card.kicker,
                card_title=ch.card.title or None,
                card_subtitle=ch.card.subtitle,
            ))
        return clusters

    # ---------------------------------------------------------------- generic
    def _cluster_generic(self, sorted_assets: List[MediaAsset]) -> List[LocationCluster]:
        """Time-gap and distance clustering. Tiny clusters merge into their predecessor."""
        groups: List[List[MediaAsset]] = []
        cur: List[MediaAsset] = []
        for a in sorted_assets:
            if cur and self._starts_new(cur, a):
                groups.append(cur)
                cur = []
            cur.append(a)
        if cur:
            groups.append(cur)

        merged: List[List[MediaAsset]] = []
        for g in groups:
            if merged and len(g) < self.min_cluster_assets:
                merged[-1].extend(g)
            else:
                merged.append(g)
        if len(merged) > 1 and len(merged[0]) < self.min_cluster_assets:
            merged[1] = merged[0] + merged[1]
            merged.pop(0)

        first_day = next((a.created_at.date() for a in sorted_assets if a.created_at), None)
        out: List[LocationCluster] = []
        for i, g in enumerate(merged, start=1):
            lat, lon = self.centroid(g)
            lat, lon = (lat or 0.0), (lon or 0.0)
            timed = [a.created_at for a in g if a.created_at]
            start = min(timed) if timed else None
            end = max(timed) if timed else None
            day_no = (start.date() - first_day).days + 1 if (start and first_day) else i
            name = f"Day {day_no} · {lat:.2f}°, {lon:.2f}°"
            out.append(LocationCluster(
                cluster_id=f"cluster_{i}",
                name=name,
                lat=lat, lon=lon,
                start_time=start, end_time=end,
                media_ids=[a.id for a in g],
                card_kicker=f"CHAPTER {i}",
                card_title=name,
            ))
        return out

    def _starts_new(self, cur: Sequence[MediaAsset], a: MediaAsset) -> bool:
        last = cur[-1]
        if a.created_at and last.created_at:
            if (a.created_at - last.created_at).total_seconds() > self.max_time_gap_hours * 3600:
                return True
        if a.gps_lat is not None:
            lat, lon = self.centroid(cur)
            if lat is not None and haversine_km(a.gps_lat, a.gps_lon, lat, lon) > self.max_distance_km:
                # a lone excursion shorter than the minimum does not split the chapter
                return True
        return False

    @staticmethod
    def centroid(assets: Sequence[MediaAsset]):
        pts = [(a.gps_lat, a.gps_lon) for a in assets if a.gps_lat is not None and a.gps_lon is not None]
        if not pts:
            return None, None
        return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)

    @staticmethod
    def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        return haversine_km(lat1, lon1, lat2, lon2)
