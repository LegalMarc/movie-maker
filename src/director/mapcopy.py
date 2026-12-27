"""Editorial copy for map scenes (E11, E12).

The map scene carries the chapter card: kicker "CHAPTER III . BY ROAD" (or "BY AIR"), the place as the title, and
a subtitle that tells the viewer something: where the road starts and how far it is, or, when there is no
meaningful route, the trip day. No "Transit to" and no logistics banner.

Road distance comes from the OSRM route the map renderer caches (the summed length of its polyline); when the route
is not cached the great-circle distance times a road factor is used and rounded coarsely.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from src.core.manifest import haversine_km

FLIGHT_DEG = 2.0       # same rule as the map renderer: a leg of more than 2 degrees is flown
ROAD_FACTOR = 1.3      # great-circle to road distance when no route is cached
MIN_ROUTE_KM = 3.0     # nearer than this the route line says nothing: show the trip day


def is_flight(from_lat: float, from_lon: float, to_lat: float, to_lon: float) -> bool:
    return abs(from_lon - to_lon) > FLIGHT_DEG or abs(from_lat - to_lat) > FLIGHT_DEG


def cached_road_km(maps_cache: Optional[Path], from_lat: float, from_lon: float, to_lat: float, to_lon: float) -> Optional[float]:
    """Length of the cached OSRM polyline, or None."""
    if maps_cache is None:
        return None
    f = Path(maps_cache) / f"osrm_{from_lat:.4f}_{from_lon:.4f}_{to_lat:.4f}_{to_lon:.4f}.json"
    try:
        pts = json.loads(f.read_text(encoding="utf-8"))
        return sum(haversine_km(a[1], a[0], b[1], b[0]) for a, b in zip(pts, pts[1:]))
    except Exception:
        return None


def format_km(km: float, approx: bool = False) -> str:
    n = f"{km:.1f}" if km < 10 else f"{int(round(km))}"
    return f"{'about ' if approx else ''}{n} km"


def day_label(t: Optional[datetime], trip_start: Optional[datetime]) -> Optional[str]:
    if t is None:
        return None
    s = f"{t.day} {t.strftime('%B')}"
    if trip_start is not None:
        s = f"Day {(t.date() - trip_start.date()).days + 1} · {s}"
    return s


def map_copy(chapter_number: int, kicker_base: Optional[str], place: str, flight: bool, mode: str,
             origin_name: Optional[str], km: Optional[float], km_is_estimate: bool, when: Optional[datetime],
             trip_start: Optional[datetime], override_kicker: Optional[str] = None,
             override_subtitle: Optional[str] = None, hud_text: str = "") -> Tuple[str, str, str]:
    """(kicker, title, subtitle) for a map scene. ``mode``: auto | route | day | hud | none."""
    mode_word = "BY AIR" if flight else "BY ROAD"
    base = kicker_base or f"CHAPTER {chapter_number}"
    kicker = override_kicker if override_kicker is not None else f"{base} · {mode_word}"
    if override_subtitle is not None:
        return kicker, place, override_subtitle
    route = None
    if km is not None and origin_name and km >= MIN_ROUTE_KM:
        route = f"From {origin_name} · {format_km(km, km_is_estimate)}" + (" by air" if flight else " by road")
    day = day_label(when, trip_start)
    if mode == "none":
        sub = ""
    elif mode == "hud":
        sub = " · ".join(p.strip().title() for p in hud_text.replace("•", "·").split("·") if p.strip())
    elif mode == "route":
        sub = route or day or ""
    elif mode == "day":
        sub = day or route or ""
    else:  # auto: the road when it is worth saying, otherwise the day
        sub = (route if (route and not flight) else day) or route or ""
    return kicker, place, sub
