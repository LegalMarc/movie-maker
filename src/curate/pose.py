"""Body pose evidence for "this person is taking a picture" (V8 reaction pairs).

Apple Vision body pose on the cached analysis frame. ``shooting`` is 0..1: how much the most prominent person
looks like someone holding up a camera or phone: a hand lifted to chest or head height, close to the other
hand or to the head, with the arms bent. ``bent_over`` flags a person stooping toward something. Both are
weak signals, combined with timing and framing by ``director.reaction``. Cached under ``data/cache/pose``.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.core.config import CACHE_DIR
from src.core.models import MediaAsset

logger = logging.getLogger(__name__)

CACHE_VERSION = 1
_DIR = Path(CACHE_DIR) / "pose"
MIN_CONF = 0.2
MIN_BODY_FRAC = 0.10   # the person's torso-to-head extent as a fraction of the frame height to count as prominent


@dataclass
class PosePerson:
    joints: Dict[str, Tuple[float, float]] = field(default_factory=dict)   # name -> (x, y), bottom-left origin
    height: float = 0.0     # head-to-hip extent as a fraction of the frame height
    shooting: float = 0.0
    bent_over: bool = False


@dataclass
class PoseInfo:
    asset_id: str
    people: List[PosePerson] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def shooting(self) -> float:
        return max((p.shooting for p in self.people if p.height >= MIN_BODY_FRAC), default=0.0)

    @property
    def bent_over(self) -> bool:
        return any(p.bent_over for p in self.people if p.height >= MIN_BODY_FRAC)

    @property
    def prominent(self) -> int:
        return sum(1 for p in self.people if p.height >= MIN_BODY_FRAC)


def score_person(j: Dict[str, Tuple[float, float]]) -> Tuple[float, bool, float]:
    """(shooting, bent_over, torso length) from a joint dictionary (pure, testable).

    Shooting: a hand above the point 70 % of the way from hip to neck, within 1.3 torso lengths of the other hand
    or of the head (so a phone held up in front of the face or chest). Standing with arms down, hands on hips and
    waving all stay low."""
    neck, root = j.get("neck_1_joint"), j.get("root")
    if not neck or not root:
        return 0.0, False, 0.0
    torso = abs(neck[1] - root[1])
    full = float(np.hypot(neck[0] - root[0], neck[1] - root[1]))
    if full < 1e-3:
        return 0.0, False, 0.0
    # stooping: the hip-to-neck line lies well off the vertical (someone bent toward a flower or a view)
    inclined = torso < 0.75 * full
    if inclined:
        torso = full
    hands = [j[k] for k in ("left_hand_joint", "right_hand_joint") if k in j]
    head = j.get("head_joint") or j.get("nose_joint")
    raised = [h for h in hands if h[1] >= root[1] + 0.7 * torso]
    if not raised:
        return 0.0, inclined, torso
    s = 0.4
    if len(hands) == 2 and np.hypot(hands[0][0] - hands[1][0], hands[0][1] - hands[1][1]) <= 1.0 * torso:
        s += 0.35
    if head is not None and min(np.hypot(h[0] - head[0], h[1] - head[1]) for h in raised) <= 1.3 * torso:
        s += 0.25
    bent = inclined or bool(head is not None and head[1] - root[1] < 0.9 * torso)
    return float(min(1.0, s)), bent, torso


def _key(thumb: str) -> str:
    st = Path(thumb).stat()
    return hashlib.sha1(f"v{CACHE_VERSION}|{thumb}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()


def _detect(thumb: Path) -> List[PosePerson]:
    import Vision
    from Foundation import NSURL

    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(NSURL.fileURLWithPath_(str(thumb)), None)
    req = Vision.VNDetectHumanBodyPoseRequest.alloc().init()
    ok, err = handler.performRequests_error_([req], None)
    if not ok:
        raise RuntimeError(f"pose failed: {err}")
    people = []
    for o in req.results() or []:
        pts, _ = o.recognizedPointsForGroupKey_error_(Vision.VNHumanBodyPoseObservationJointsGroupNameAll, None)
        j = {str(k): (round(float(p.x()), 4), round(float(p.y()), 4)) for k, p in (pts or {}).items() if p.confidence() > MIN_CONF}
        s, bent, torso = score_person(j)
        ys = [v[1] for v in j.values()]
        height = (max(ys) - min(ys)) if ys else 0.0
        people.append(PosePerson(j, float(height), s, bent))
    return people


def is_cached(asset: MediaAsset) -> bool:
    """True when ``pose_of(asset)`` would be served from the cache. Never computes."""
    from src.curate.dedupe import cached_info

    info = cached_info(asset)
    return bool(info and not info.error and info.thumb_path and Path(info.thumb_path).exists()
                and (_DIR / f"{_key(info.thumb_path)}.json").exists())


def pose_of(asset: MediaAsset) -> PoseInfo:
    import objc
    from src.curate.dedupe import analyze

    info = analyze(asset)
    if info.error or not info.thumb_path:
        return PoseInfo(asset.id, error=info.error or "no thumbnail")
    _DIR.mkdir(parents=True, exist_ok=True)
    f = _DIR / f"{_key(info.thumb_path)}.json"
    if f.exists():
        try:
            d = json.loads(f.read_text())
            return PoseInfo(asset.id, [PosePerson(**{**p, "joints": {k: tuple(v) for k, v in p["joints"].items()}}) for p in d["people"]], d.get("error"))
        except Exception:
            pass
    try:
        with objc.autorelease_pool():
            res = PoseInfo(asset.id, _detect(Path(info.thumb_path)))
    except Exception as e:
        logger.warning("pose: cannot analyze %s: %s", asset.id, e)
        return PoseInfo(asset.id, error=str(e))
    f.write_text(json.dumps(asdict(res)))
    return res
