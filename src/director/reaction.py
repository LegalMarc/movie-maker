"""Reaction pairs (V8, E10): one camera photographs a scene, the other photographs that person taking it.

A pair is two shots from different cameras taken within seconds of each other (clock offsets already
applied), one of which shows a person in the act of shooting while the other is what they were shooting.
The pair is cut back to back, as an explicit exception to the one-moment rule (``planner.MAX_PER_MOMENT_CHAPTER``).

Evidence, all generic:

* time: the closer in time the better, up to ``window_sec``
* place: GPS closer than ``max_km`` when both have a fix
* a different viewpoint: not a near duplicate of each other
* the "reaction" shot shows a person who is not posing for the camera: no frontal face, or a pose with a hand
  raised in front of the chest or head (``curate.pose``), or someone stooping toward the subject
* the two frames share surroundings (feature print distance under ``max_scene_dist``): the shooter stands in what
  they photograph

The scene comes first and the shooter second (the reveal).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ReactionFrame:
    """What the detector needs to know about one shot (filled by the planner, plain values in tests)."""
    asset_id: str
    camera: Optional[str]
    t: Optional[datetime]
    lat: Optional[float] = None
    lon: Optional[float] = None
    vec: Optional[np.ndarray] = None
    humans: int = 0
    faces: int = 0
    shooting: float = 0.0       # curate.pose: 0..1
    bent_over: bool = False
    prominent: int = 0          # prominent bodies in the frame
    ok: bool = True             # passes the focus gate and the exclusions


@dataclass
class ReactionPair:
    scene_id: str
    shooter_id: str
    score: float
    dt_sec: float
    reasons: List[str] = field(default_factory=list)

    @property
    def pair_id(self) -> str:
        return f"rx_{self.scene_id}_{self.shooter_id}"


def _km(a: ReactionFrame, b: ReactionFrame) -> Optional[float]:
    if None in (a.lat, a.lon, b.lat, b.lon):
        return None
    from src.core.manifest import haversine_km
    return haversine_km(a.lat, a.lon, b.lat, b.lon)


def shooter_evidence(f: ReactionFrame) -> Tuple[float, str]:
    """0..1 that this frame shows someone shooting (not posing), with the reason."""
    if f.humans <= 0 and f.prominent <= 0:
        return 0.0, ""
    if f.shooting >= 0.5:
        return 0.55 + 0.45 * f.shooting, "a hand is raised in front of the chest or head"
    if f.prominent <= 0:
        return 0.0, ""     # a hand or an arm at the edge of a table is not a person shooting
    if f.bent_over and f.faces == 0:     # stooping toward something, not posing for the camera
        return 0.55, "stooping toward the subject"
    if f.shooting > 0.0:
        return 0.3, "a lifted hand"
    return 0.0, ""     # a person merely walking or standing in the scene is not a shooter


def score_pair(a: ReactionFrame, b: ReactionFrame, window_sec: float, max_km: float, max_scene_dist: float,
               dup_dist: float) -> Optional[ReactionPair]:
    """Score ``a`` and ``b`` as a reaction pair, or None. Which of them is the shooter follows from the evidence."""
    if not (a.ok and b.ok) or not a.camera or not b.camera or a.camera == b.camera or a.t is None or b.t is None:
        return None
    dt = abs((b.t - a.t).total_seconds())
    if dt > window_sec:
        return None
    km = _km(a, b)
    if km is not None and km > max_km:
        return None
    dist = float(np.linalg.norm(a.vec - b.vec)) if a.vec is not None and b.vec is not None else None
    if dist is not None and dist < dup_dist:
        return None   # the same view: a duplicate, not a different viewpoint
    ea, wa = shooter_evidence(a)
    eb, wb = shooter_evidence(b)
    if max(ea, eb) < 0.5:
        return None
    shooter, scene, ev, why = (a, b, ea, wa) if ea >= eb else (b, a, eb, wb)
    s = 0.45 * ev + 0.30 * (1.0 - dt / window_sec)
    reasons = [why, f"{dt:.0f} s apart, different cameras"]
    if dist is not None:
        near = float(np.clip((max_scene_dist - dist) / max(max_scene_dist - dup_dist, 1e-6), 0.0, 1.0))
        s += 0.25 * near
        if near > 0.3:
            reasons.append("same surroundings")
        elif dist > max_scene_dist * 1.25:
            return None
    if km is not None and km < max_km:
        s += 0.05
    # the scene first, then the reveal of the person who shot it
    return ReactionPair(scene.asset_id, shooter.asset_id, float(min(1.0, s)), dt, reasons)


def detect_pairs(frames: Sequence[ReactionFrame], window_sec: float = 75.0, max_km: float = 0.08,
                 max_scene_dist: float = 1.1, dup_dist: float = 0.42, min_score: float = 0.55) -> List[ReactionPair]:
    """Greedy best-first set of reaction pairs where each shot belongs to at most one pair."""
    items = sorted((f for f in frames if f.t is not None and f.ok), key=lambda f: f.t)
    cands: List[ReactionPair] = []
    for i, a in enumerate(items):
        for b in items[i + 1:]:
            if (b.t - a.t).total_seconds() > window_sec:
                break
            p = score_pair(a, b, window_sec, max_km, max_scene_dist, dup_dist)
            if p and p.score >= min_score:
                cands.append(p)
    cands.sort(key=lambda p: -p.score)
    used, out = set(), []
    for p in cands:
        if p.scene_id in used or p.shooter_id in used:
            continue
        used.update((p.scene_id, p.shooter_id))
        out.append(p)
    return out
