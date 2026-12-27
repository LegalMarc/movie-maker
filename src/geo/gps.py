"""GPS inference for media without a location fix.

Some exports strip GPS (a whole phone's photos in one batch, for example). Each
fix-less asset borrows a position from the geotagged assets nearest in capture time:
interpolating between the fix before and the fix after when both lie within the window
and are close in space, otherwise taking the nearer one. Inferred assets are flagged
``gps_inferred`` so later stages can tell a measured position from a borrowed one.
"""

from __future__ import annotations

from bisect import bisect_left
from datetime import datetime, timedelta
from typing import Dict, List, Sequence

from src.core.manifest import haversine_km
from src.core.models import MediaAsset

DEFAULT_WINDOW_SEC = 2 * 3600
DEFAULT_INTERP_KM = 3.0


def infer_gps(
    assets: Sequence[MediaAsset],
    window_sec: float = DEFAULT_WINDOW_SEC,
    interp_max_km: float = DEFAULT_INTERP_KM,
) -> int:
    """Fill gps_lat/gps_lon in place for fix-less timed assets. Returns how many were inferred."""
    fixes = sorted(
        (a for a in assets if a.gps_lat is not None and a.gps_lon is not None and a.created_at and not a.gps_inferred),
        key=lambda a: a.created_at,
    )
    if not fixes:
        return 0
    times: List[datetime] = [f.created_at for f in fixes]
    n = 0
    for a in assets:
        if a.gps_lat is not None or not a.created_at:
            continue
        i = bisect_left(times, a.created_at)
        before = fixes[i - 1] if i > 0 else None
        after = fixes[i] if i < len(fixes) else None
        db = (a.created_at - before.created_at).total_seconds() if before else None
        da = (after.created_at - a.created_at).total_seconds() if after else None
        b_ok = db is not None and db <= window_sec
        a_ok = da is not None and da <= window_sec
        if b_ok and a_ok:
            close = haversine_km(before.gps_lat, before.gps_lon, after.gps_lat, after.gps_lon) <= interp_max_km
            if close:
                span = db + da
                f = db / span if span > 0 else 0.0
                lat = before.gps_lat + (after.gps_lat - before.gps_lat) * f
                lon = before.gps_lon + (after.gps_lon - before.gps_lon) * f
            else:
                src = before if db <= da else after
                lat, lon = src.gps_lat, src.gps_lon
        elif b_ok:
            lat, lon = before.gps_lat, before.gps_lon
        elif a_ok:
            lat, lon = after.gps_lat, after.gps_lon
        else:
            continue
        a.gps_lat, a.gps_lon, a.gps_inferred = round(lat, 5), round(lon, 5), True
        n += 1
    return n


def apply_camera_offsets(assets: Sequence[MediaAsset], offsets: Dict[str, float]) -> int:
    """Shift capture times by a per-camera offset (seconds). Returns the number of shifted assets."""
    n = 0
    for a in assets:
        off = offsets.get(a.camera_model or "")
        if off and a.created_at:
            a.created_at = a.created_at + timedelta(seconds=off)
            n += 1
    return n
