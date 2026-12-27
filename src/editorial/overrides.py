"""Human decisions as the planner consumes them.

    ov = load_overrides(project_root)
    ov.must(asset_id) / ov.never(asset_id)      # never wins when both are set
    ov.rating(asset_id)                         # 1..5 or None: review decision, else the rating in the file's metadata
    ov.shot_order()                             # list of asset ids for the whole film, or None when never reordered
    ov.pinned_slices()                          # {asset_id: (in, out)} source slices the human adjusted
    ov.swaps()                                  # {asset_id: replacement asset id} the human chose from the planner's alternatives
    ov.moved_to(asset_id)                       # chapter id / 'cold_open' / 'reprise' the human dragged a shot into, or None
    ov.comments()                               # [Comment(target_kind, target_id, text, created_at, ...)]
    ov.lexicon_edits()                          # human pronunciation edits not yet applied to lexicon.yaml
    ov.edits()                                  # {path: {value, ts}} edits of story.yaml (script, cards, score) not yet applied

Sources, merged last-write-wins per field: the ``decisions`` / ``comments`` tables of
``projects/<name>/edit.sqlite`` (what ``review ingest`` has recorded) overlaid with
``projects/<name>/review/decisions.json`` (what the page saved, possibly not ingested yet), so a
save is honoured by the next plan without an extra command. Missing files mean "no decisions".
Read only: nothing here writes.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from src.editorial import decisions as D
from src.editorial.db import DB_NAME
from src.editorial.sources import picture_only

logger = logging.getLogger(__name__)

DECISIONS_FILE = Path("review") / "decisions.json"


@dataclass
class Comment:
    target_kind: str
    target_id: str
    text: str
    created_at: str
    author: str = ""
    asset_id: Optional[str] = None
    id: str = ""


class Overrides:
    def __init__(self, state: Optional[dict] = None, file_ratings: Optional[Dict[str, int]] = None,
                 lexicon: Optional[dict] = None):
        self._s = state or D.empty_state()
        self._file_ratings = file_ratings or {}
        self._lex = lexicon or {}

    def _get(self, asset_id: str, field: str):
        return (self._s["assets"].get(asset_id) or {}).get(field)

    def must(self, asset_id: str) -> bool:
        return bool(self._get(asset_id, "must")) and not self.never(asset_id)

    def never(self, asset_id: str) -> bool:
        return bool(self._get(asset_id, "never"))

    def rating(self, asset_id: str) -> Optional[int]:
        v = self._get(asset_id, "stars")
        if v is not None:
            return int(v)
        return self._file_ratings.get(asset_id)

    def shot_order(self) -> Optional[List[str]]:
        o = self._s.get("order")
        return list(o["shots"]) if o and o.get("shots") else None

    def shot_order_run(self) -> Optional[str]:
        """The run (render or plan) whose shot list the human reordered; the order only means something against that cut."""
        o = self._s.get("order")
        return (o or {}).get("run_id") or None

    def swaps(self) -> Dict[str, str]:
        return {aid: r["swap"] for aid, r in self._s["assets"].items() if r.get("swap")}

    def pinned_slices(self) -> Dict[str, Tuple[float, float]]:
        return {aid: (float(r["slice"][0]), float(r["slice"][1])) for aid, r in self._s["assets"].items() if r.get("slice")}

    @staticmethod
    def _plans(rec: dict) -> bool:
        """Whether an asset record is a decision the planner reads. A record that holds a manual grade or a camera match
        reference and nothing the planner reads is not: those only change the picture."""
        return not (any(f in rec for f in D.PICTURE_FIELDS) and not any(f in rec for f in D.PLAN_FIELDS))

    def grades(self) -> Dict[str, dict]:
        """{asset id: manual grade} (see ``render.correction.Grade``) of the shots that have one that is not all neutral."""
        from src.render.correction import Grade
        out = {}
        for aid, r in self._s["assets"].items():
            g = r.get("grade")
            if g:
                try:
                    full = Grade.model_validate(g)
                except ValueError:
                    continue
                if not full.is_neutral():
                    out[aid] = full.model_dump()
        return out

    def match_references(self) -> List[str]:
        """Asset ids a person marked as the colour reference of their chapter for the camera match (C2), sorted."""
        return sorted(aid for aid, r in self._s["assets"].items() if r.get("match_reference") is True)

    def moved_to(self, asset_id: str) -> Optional[str]:
        return self._get(asset_id, "group")

    def comments(self, include_deleted: bool = False) -> List[Comment]:
        out = [Comment(c["target_kind"], c["target_id"], c["text"], c["created_at"], c.get("author") or "", c.get("asset_id"), c["id"])
               for c in self._s["comments"].values() if include_deleted or not c.get("deleted")]
        return sorted(out, key=lambda c: c.created_at)

    def lexicon_edits(self) -> dict:
        return dict(self._lex)

    def asset_decision_count(self) -> int:
        """How many assets have a decision of any kind (stars, flags, slice, swap, group)."""
        return len(self._s["assets"])

    def edits(self) -> dict:
        """Edits of story.yaml the human made on the page, ``{path: {value, ts}}``, whether or not ``review ingest`` has applied
        them yet (the chapter preview applies them in memory, see ``editorial.sources.story_with_edits``)."""
        return {p: dict(e) for p, e in (self._s.get("edits") or {}).items()}

    def fingerprint(self) -> str:
        """sha256 (first 16 hex) of the decisions' effective values: what the planner consumed. Timestamps and authors are
        left out, so saving the same decisions again does not change it."""
        import hashlib
        s = self._s
        eff = {
            "assets": {aid: {f: r[f] for f in D.PLAN_FIELDS if f in r} for aid, r in sorted(s["assets"].items()) if self._plans(r)},
            "order": ({"shots": s["order"]["shots"], "run_id": s["order"].get("run_id", "")} if s.get("order") else None),
            "comments": sorted([c["id"], c["target_kind"], c["target_id"], c["text"]] for c in s["comments"].values() if not c.get("deleted")),
            "edits": {p: e["value"] for p, e in sorted(s.get("edits", {}).items()) if not picture_only(p)},   # a chapter's mood only changes the picture
            "lexicon": self._lex,
        }
        blob = json.dumps(eff, sort_keys=True, default=str, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def is_empty(self) -> bool:
        # a grade alone changes the picture only, so it does not count as a decision the planner consumed
        planned = any(self._plans(r) for r in self._s["assets"].values())
        return not (planned or self._s["order"] or self._s["comments"])


def load_overrides(project_root: Union[str, Path]) -> Overrides:
    root = Path(project_root)
    if root.is_file():
        root = root.parent
    state = D.empty_state()
    ratings: Dict[str, int] = {}
    dbp = root / DB_NAME
    if dbp.exists():
        try:
            conn = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            state = D.load_state(conn)
            ratings = {r["asset_id"]: r["file_rating"] for r in conn.execute("SELECT asset_id, file_rating FROM assets WHERE file_rating IS NOT NULL")}
            conn.close()
        except sqlite3.Error as e:  # an unreadable database never blocks planning
            logger.warning("cannot read %s: %s", dbp, e)
    lex = {}
    jp = root / DECISIONS_FILE
    if jp.exists():
        try:
            doc = json.loads(jp.read_text(encoding="utf-8"))
            state, _ = D.merge(state, doc)
            lex = doc.get("lexicon") or {}
        except (ValueError, D.DecisionsError) as e:
            logger.warning("ignoring %s: %s", jp, e)
    return Overrides(state, ratings, lex)
