"""Human decisions as the planner sees them (V9 loop).

The review page writes ratings, must-use and never-use flags, a shot order, comments and pinned slices.
Stream B1 ships ``src.editorial.overrides.load_overrides(project_root)`` with this interface::

    must(asset_id) -> bool            never(asset_id) -> bool          rating(asset_id) -> Optional[float]
    shot_order() -> list of asset ids (or {chapter: [ids]})            comments() -> {asset_id: text}
    pinned_slices() -> list of {asset_id, in/out ...} or {asset_id: (in, out)}

``HumanDecisions`` wraps whatever it returns defensively and falls back to a no-op when the module or the
project's decision file does not exist, so planning never depends on the editor being there.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

logger = logging.getLogger(__name__)


@dataclass
class PinnedSlice:
    asset_id: str
    start: float
    end: float
    chapter: Optional[str] = None


def _slice_of(item: Any) -> Optional[PinnedSlice]:
    """Accept a mapping with asset_id and in/out (several spellings), a tuple, or an object with attributes."""
    try:
        if isinstance(item, PinnedSlice):
            return item
        if isinstance(item, (tuple, list)) and len(item) >= 3:
            return PinnedSlice(str(item[0]), float(item[1]), float(item[2]))
        get = (lambda k: item.get(k)) if isinstance(item, dict) else (lambda k: getattr(item, k, None))
        aid = get("asset_id") or get("asset") or get("id")
        a = next((get(k) for k in ("in", "in_sec", "start", "start_sec", "source_in", "source_in_sec") if get(k) is not None), None)
        b = next((get(k) for k in ("out", "out_sec", "end", "end_sec", "source_out", "source_out_sec") if get(k) is not None), None)
        if aid is None or a is None or b is None:
            return None
        return PinnedSlice(str(aid), float(a), float(b), get("chapter") or get("chapter_id"))
    except Exception:
        return None


@dataclass
class HumanDecisions:
    """Normalised view of the human's decisions. Empty by default (no-op)."""
    _must: set = field(default_factory=set)
    _never: set = field(default_factory=set)
    _ratings: Dict[str, float] = field(default_factory=dict)
    _order: List[str] = field(default_factory=list)
    _comments: Dict[str, str] = field(default_factory=dict)
    _pinned: List[PinnedSlice] = field(default_factory=list)
    source: str = "none"
    _swaps: Dict[str, str] = field(default_factory=dict)   # X -> Y: use asset Y in place of X
    _order_run: Optional[str] = None                        # the run (plan or render) the human's shot order was made on

    # ------------------------------------------------------------ queries
    def must(self, asset_id: str) -> bool:
        return asset_id in self._must

    def never(self, asset_id: str) -> bool:
        return asset_id in self._never

    def rating(self, asset_id: str) -> Optional[float]:
        return self._ratings.get(asset_id)

    def shot_order(self) -> List[str]:
        return list(self._order)

    def comments(self) -> Dict[str, str]:
        return dict(self._comments)

    def pinned_slices(self) -> List[PinnedSlice]:
        return list(self._pinned)

    def swaps(self) -> Dict[str, str]:
        return dict(self._swaps)

    def order_run(self) -> Optional[str]:
        return self._order_run

    def order_applies(self, lineage: Sequence[str]) -> bool:
        """A human shot order is a hard instruction only against the plan lineage it was made on. An order with no run id
        (older saves) is trusted; one made against another run (say a render of an earlier cut) is a soft preference."""
        return bool(self._order) and (self._order_run is None or self._order_run in set(lineage))

    def pinned_for(self, asset_id: str) -> Optional[PinnedSlice]:
        return next((p for p in self._pinned if p.asset_id == asset_id), None)

    @property
    def empty(self) -> bool:
        return not (self._must or self._never or self._ratings or self._order or self._comments or self._pinned or self._swaps)

    def must_ids(self) -> List[str]:
        return sorted(self._must)

    def never_ids(self) -> List[str]:
        return sorted(self._never)

    # ------------------------------------------------------------ ordering
    def order_key(self) -> Dict[str, int]:
        return {a: i for i, a in enumerate(self._order)}

    def apply_order(self, ordered_ids: Sequence[str]) -> List[str]:
        """Reorder ``ordered_ids`` so those named in the human's shot order follow that order, in the slots the
        named shots already occupy. Unnamed shots keep their places (the human order is respected where feasible)."""
        rank = self.order_key()
        named = [a for a in ordered_ids if a in rank]
        if len(named) < 2:
            return list(ordered_ids)
        named_sorted = iter(sorted(named, key=lambda a: rank[a]))
        return [next(named_sorted) if a in rank else a for a in ordered_ids]


def from_overrides(ov: Any) -> HumanDecisions:
    """Build a HumanDecisions from a B1 overrides object (or anything with the same methods)."""
    h = HumanDecisions(source=type(ov).__name__)
    for name, setter in (("must_ids", "_must"), ("never_ids", "_never")):  # optional bulk accessors
        f = getattr(ov, name, None)
        if callable(f):
            try:
                setattr(h, setter, set(f()))
            except Exception:
                pass
    if not h._must and not h._never:   # B1 has no bulk accessors: read the state it keeps (read only)
        try:
            for aid in list(getattr(ov, "_s", {}).get("assets", {})):
                if ov.never(aid):
                    h._never.add(aid)
                elif ov.must(aid):
                    h._must.add(aid)
        except Exception:
            pass
    try:
        so = ov.shot_order() if hasattr(ov, "shot_order") else []
        if isinstance(so, dict):
            so = [a for v in so.values() for a in v]
        h._order = [str(a) for a in (so or [])]
    except Exception as e:
        logger.warning("overrides: shot_order unreadable: %s", e)
    try:
        h._swaps = {str(k): str(v) for k, v in (ov.swaps() if hasattr(ov, "swaps") else {}).items()}
        h._order_run = (ov.shot_order_run() if hasattr(ov, "shot_order_run") else None) or None
    except Exception as e:
        logger.warning("overrides: swaps unreadable: %s", e)
    try:
        cm = ov.comments() if hasattr(ov, "comments") else {}
        if isinstance(cm, dict):
            h._comments = {str(k): str(v) for k, v in cm.items()}
        else:   # B1: a list of Comment(target_kind, target_id, text, ..., asset_id); keyed by the asset when there is one
            for c in cm or []:
                key = getattr(c, "asset_id", None) or getattr(c, "target_id", "")
                if key:
                    h._comments[str(key)] = (h._comments[str(key)] + " / " if str(key) in h._comments else "") + str(c.text)
    except Exception:
        pass
    try:
        ps = ov.pinned_slices() if hasattr(ov, "pinned_slices") else []
        items = ps.values() if isinstance(ps, dict) and ps and not isinstance(next(iter(ps.values())), (int, float)) else ps
        if isinstance(ps, dict):
            items = [{"asset_id": k, **(v if isinstance(v, dict) else {"in": v[0], "out": v[1]})} for k, v in ps.items()]
        h._pinned = [s for s in (_slice_of(i) for i in (items or [])) if s]
    except Exception as e:
        logger.warning("overrides: pinned_slices unreadable: %s", e)
    h._ov = ov  # type: ignore[attr-defined]  # kept for per-asset queries
    return h


def load(project_root: Optional[Union[str, Path]]) -> HumanDecisions:
    """Human decisions of a project, or a no-op when the editorial module or the decision file is missing."""
    if project_root is None:
        return HumanDecisions()
    try:
        from src.editorial.overrides import load_overrides  # stream B1
    except Exception:
        return HumanDecisions()
    try:
        ov = load_overrides(Path(project_root))
    except Exception as e:
        logger.warning("human decisions unreadable (%s): planning without them", e)
        return HumanDecisions()
    return _Bridge(ov)


class _Bridge(HumanDecisions):
    """HumanDecisions whose per-asset questions go to the B1 object (so any asset id works)."""

    def __init__(self, ov: Any):
        h = from_overrides(ov)
        super().__init__(h._must, h._never, h._ratings, h._order, h._comments, h._pinned, h.source, h._swaps, h._order_run)
        self._ov = ov

    def must(self, asset_id: str) -> bool:
        try:
            return bool(self._ov.must(asset_id)) or asset_id in self._must
        except Exception:
            return asset_id in self._must

    def never(self, asset_id: str) -> bool:
        try:
            return bool(self._ov.never(asset_id)) or asset_id in self._never
        except Exception:
            return asset_id in self._never

    def rating(self, asset_id: str) -> Optional[float]:
        try:
            r = self._ov.rating(asset_id)
            return float(r) if r else None
        except Exception:
            return None

    @property
    def empty(self) -> bool:
        try:
            return bool(self._ov.is_empty())
        except Exception:
            return False

    def moved_to(self, asset_id: str) -> Optional[str]:
        try:
            return self._ov.moved_to(asset_id)
        except Exception:
            return None
