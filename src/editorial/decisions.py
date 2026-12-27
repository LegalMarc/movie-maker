"""Human decisions: the ``decisions.json`` format, validation, and the merge into the database.

``projects/<name>/review/decisions.json`` is written by the review page (version 1)::

    {
      "schema": "movie-maker.review-decisions", "version": 1,
      "project": "sample_trip", "run_id": "...", "snapshot_id": "...", "saved_at": "ISO", "author": "owner",
      "assets":   {"IMG_1133.MOV": {"stars": 4, "must": true, "never": false, "slice": [1.0, 3.6],
                                    "group": "cluster_2", "ts": {"stars": "ISO", ...}}},
      "order":    {"shots": ["IMG_1165.MOV", ...], "ts": "ISO"},
      "comments": [{"id": "c_1", "target_kind": "shot|asset|chapter|sentence|word|film", "target_id": "...",
                    "asset_id": "...", "text": "...", "author": "owner", "created_at": "ISO",
                    "updated_at": "ISO", "deleted": false}],
      "lexicon":  {"lago azul": {"word": "Lago Azul", "language": "pt", "respelling": "...",
                                    "alternatives": [], "status": "approved", "notes": "", "ts": "ISO"}},
      "proposals": {"p_3fa9c1d2e0": {"status": "accepted", "kind": "trim", "notes": ["c:shot:clip_IMG_1133.MOV"], "ts": "ISO"}}
    }

Every field carries its own timestamp, and a merge keeps the newer side per field (last write wins),
so ingesting the same file twice changes nothing and two saves from different sessions combine.
``match_reference`` is true on the shot a person chose as its chapter's colour reference for the camera match (C2, see
``render.camera_match``), false or null to clear it; it only changes the picture and never re-plans.
``grade`` is a shot's manual grade, ``{exposure_ev, temperature, tint, saturation, look_strength, highlights, auto}`` (all optional, see
``render.correction.Grade``); it is applied on top of the automatic correction at render time and never re-plans.
``stars`` is 1..5 or null (cleared); ``slice`` pins a video's source in/out; ``group`` moves a shot to
another chapter (or ``cold_open`` / ``reprise``); ``swap`` is another asset id to use in place of this one
(chosen from the planner's alternatives); ``order`` is the shot (asset id) order of the whole film as seen in
the run named by ``order.run_id``. Decisions are keyed by asset id, so they carry over from one run to the next.
``proposals`` records what the owner did with each proposed edit of ``review/proposals.json`` (``src/editorial/proposals.py``):
``accepted`` (the edit was applied to ``assets`` / ``order`` / ``edits`` by the same page action as a hand edit), ``rejected``
or ``pending`` (offered again). It sits in the ``decisions`` table as ``target_kind='proposal'`` and never reaches the planner.
"""

from __future__ import annotations

import copy
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from src.editorial.db import jdump, jload, now_iso

SCHEMA_ID = "movie-maker.review-decisions"
VERSION = 1
ASSET_FIELDS = ("stars", "must", "never", "slice", "group", "swap", "grade", "match_reference")
PICTURE_FIELDS = ("grade", "match_reference")   # decisions that only change the picture (render.correction, render.camera_match)
PLAN_FIELDS = tuple(f for f in ASSET_FIELDS if f not in PICTURE_FIELDS)   # what the planner reads
PROPOSAL_STATUSES = ("accepted", "rejected", "pending")   # pending: offered again (a rejection or an acceptance that was undone)


class DecisionsError(ValueError):
    pass


def parse_ts(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    try:
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.astimezone()


def newer(a: Optional[str], b: Optional[str]) -> bool:
    """True when timestamp ``a`` is strictly later than ``b`` (an absent ``b`` is older than anything)."""
    da, db = parse_ts(a), parse_ts(b)
    if da is None:
        return False
    return db is None or da > db


def empty_doc(project: str = "", author: str = "owner") -> dict:
    return {"schema": SCHEMA_ID, "version": VERSION, "project": project, "run_id": "", "snapshot_id": "",
            "saved_at": now_iso(), "author": author, "assets": {}, "order": None, "comments": [], "lexicon": {}, "edits": {}, "proposals": {}}


def validate_doc(doc: Any) -> dict:
    """Raise :class:`DecisionsError` unless ``doc`` is a decisions document this code understands."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA_ID:
        raise DecisionsError("not a movie-maker review decisions file")
    v = doc.get("version")
    if not isinstance(v, int) or v < 1:
        raise DecisionsError("missing decisions version")
    if v > VERSION:
        raise DecisionsError(f"decisions file is version {v}, this movie-maker understands up to {VERSION}; update it")
    if not isinstance(doc.get("assets", {}), dict) or not isinstance(doc.get("comments", []), list):
        raise DecisionsError("malformed decisions: assets must be an object and comments a list")
    for aid, rec in doc.get("assets", {}).items():
        if not isinstance(rec, dict):
            raise DecisionsError(f"malformed decision for asset {aid}")
        st = rec.get("stars")
        if st is not None and (not isinstance(st, int) or isinstance(st, bool) or not 1 <= st <= 5):
            raise DecisionsError(f"{aid}: stars must be 1..5 or null")
        sl = rec.get("slice")
        if sl is not None and not (isinstance(sl, list) and len(sl) == 2 and all(isinstance(x, (int, float)) for x in sl) and sl[0] < sl[1]):
            raise DecisionsError(f"{aid}: slice must be [in, out] with in < out")
    for aid, rec in doc.get("assets", {}).items():
        sw = rec.get("swap")
        if sw is not None and not (isinstance(sw, str) and sw and sw != aid):
            raise DecisionsError(f"{aid}: swap must be a different asset id or null")
    for aid, rec in doc.get("assets", {}).items():
        gr = rec.get("grade")
        if gr is not None:
            from src.render.correction import Grade
            try:
                Grade.model_validate(gr)
            except ValueError as e:
                raise DecisionsError(f"{aid}: invalid grade: {e}") from e
    for aid, rec in doc.get("assets", {}).items():
        mr = rec.get("match_reference")
        if mr is not None and not isinstance(mr, bool):
            raise DecisionsError(f"{aid}: match_reference must be true, false or null")
    ed = doc.get("edits", {})
    if not isinstance(ed, dict) or not all(isinstance(k, str) and isinstance(v, dict) and "value" in v for k, v in ed.items()):
        raise DecisionsError("edits must be {path: {value, ts}}")
    order = doc.get("order")
    if order is not None and not (isinstance(order, dict) and isinstance(order.get("shots"), list)):
        raise DecisionsError("order must be {shots: [...], ts: ...} or null")
    pr = doc.get("proposals", {})
    if not isinstance(pr, dict) or not all(isinstance(k, str) and isinstance(v, dict) and v.get("status") in PROPOSAL_STATUSES for k, v in pr.items()):
        raise DecisionsError("proposals must be {proposal id: {status: accepted|rejected|pending, ts}}")
    return doc


# ------------------------------------------------------------------- state

def empty_state() -> dict:
    return {"assets": {}, "order": None, "comments": {}, "edits": {}, "proposals": {}}


def load_state(conn: sqlite3.Connection) -> dict:
    """The decisions currently in the database, in the same shape as a decisions document."""
    st = empty_state()
    for r in conn.execute("SELECT target_kind, target_id, field, value, author, updated_at FROM decisions"):
        v = jload(r["value"])
        if r["target_kind"] == "asset":
            rec = st["assets"].setdefault(r["target_id"], {"ts": {}, "by": {}})
            rec[r["field"]] = v
            rec["ts"][r["field"]] = r["updated_at"]
            rec["by"][r["field"]] = r["author"]
        elif r["target_kind"] == "source":
            st["edits"][r["target_id"]] = {"value": v, "ts": r["updated_at"], "by": r["author"]}
        elif r["target_kind"] == "proposal":
            st["proposals"][r["target_id"]] = {"value": v if isinstance(v, dict) else {"status": "pending"}, "ts": r["updated_at"], "by": r["author"]}
        elif r["target_kind"] == "film" and r["field"] == "shot_order":
            v = v if isinstance(v, dict) else {"shots": v or [], "run_id": ""}
            st["order"] = {"shots": v.get("shots") or [], "ts": r["updated_at"], "by": r["author"], "run_id": v.get("run_id", "")}
    for r in conn.execute("SELECT * FROM comments"):
        st["comments"][r["id"]] = {"id": r["id"], "target_kind": r["target_kind"], "target_id": r["target_id"], "asset_id": r["asset_id"],
                                   "text": r["text"], "author": r["author"], "created_at": r["created_at"],
                                   "updated_at": r["updated_at"], "deleted": bool(r["deleted"])}
    return st


@dataclass
class Change:
    kind: str           # asset | order | comment | source | proposal
    target: str
    field: str
    old: Any
    new: Any

    def line(self) -> str:
        def show(v):
            if isinstance(v, list) and len(v) > 4:
                return f"[{len(v)} items]"
            return "unset" if v is None else (str(v)[:70])
        return f"{self.kind} {self.target} {self.field}: {show(self.old)} -> {show(self.new)}"


def merge(state: dict, doc: dict) -> Tuple[dict, List[Change]]:
    """Merge a validated decisions document into ``state``. Returns (new state, changes). Pure."""
    validate_doc(doc)
    st = copy.deepcopy(state)
    changes: List[Change] = []
    author = doc.get("author") or "owner"
    saved = doc.get("saved_at")

    for aid, rec in doc.get("assets", {}).items():
        cur = st["assets"].setdefault(aid, {"ts": {}, "by": {}})
        for f in ASSET_FIELDS:
            if f not in rec:
                continue
            t = (rec.get("ts") or {}).get(f) or saved
            if not newer(t, cur["ts"].get(f)):
                continue
            old, new = cur.get(f), rec[f]
            cur[f], cur["ts"][f], cur["by"][f] = new, t, author
            if old != new:
                changes.append(Change("asset", aid, f, old, new))
    for path, e in (doc.get("edits") or {}).items():
        t = e.get("ts") or saved
        cur = st["edits"].get(path)
        if cur is None or newer(t, cur.get("ts")):
            if cur is None or cur["value"] != e["value"]:
                changes.append(Change("source", path, "value", None if cur is None else cur["value"], e["value"]))
            st["edits"][path] = {"value": e["value"], "ts": t, "by": author}
    for pid, rec in (doc.get("proposals") or {}).items():
        t = rec.get("ts") or saved
        cur = st.setdefault("proposals", {}).get(pid)
        if cur is None or newer(t, cur.get("ts")):
            new = {k: rec[k] for k in ("status", "kind", "notes") if k in rec}
            old_status = ((cur or {}).get("value") or {}).get("status", "pending")
            if new["status"] != old_status:
                changes.append(Change("proposal", pid, "status", old_status, new["status"]))
            st["proposals"][pid] = {"value": new, "ts": t, "by": author}
    order = doc.get("order")
    if order and order.get("shots") is not None:
        t = order.get("ts") or saved
        if newer(t, (st["order"] or {}).get("ts")):
            old = (st["order"] or {}).get("shots")
            st["order"] = {"shots": list(order["shots"]), "ts": t, "by": author, "run_id": order.get("run_id") or doc.get("run_id") or ""}
            if old != order["shots"]:
                changes.append(Change("order", "film", "shot_order", old, list(order["shots"])))
    for c in doc.get("comments", []):
        cid = c.get("id")
        if not cid or not c.get("text") and not c.get("deleted"):
            continue
        cur = st["comments"].get(cid)
        t = c.get("updated_at") or c.get("created_at") or saved
        if cur is None or newer(t, cur.get("updated_at")):
            new = {"id": cid, "target_kind": c.get("target_kind", "film"), "target_id": str(c.get("target_id", "main")),
                   "asset_id": c.get("asset_id"), "text": c.get("text", ""), "author": c.get("author") or author,
                   "created_at": c.get("created_at") or t, "updated_at": t, "deleted": bool(c.get("deleted"))}
            if cur is None:
                if not new["deleted"]:
                    changes.append(Change("comment", f'{new["target_kind"]}:{new["target_id"]}', "added", None, new["text"]))
            elif cur["text"] != new["text"] or cur["deleted"] != new["deleted"]:
                changes.append(Change("comment", f'{new["target_kind"]}:{new["target_id"]}', "deleted" if new["deleted"] else "edited", cur["text"], new["text"]))
            st["comments"][cid] = new
    return st, changes


def save_state(conn: sqlite3.Connection, state: dict, changes: List[Change], source: str = "ingest", author: str = "owner") -> None:
    """Write ``state`` into the decisions/comments tables and log ``changes``."""
    conn.execute("BEGIN")
    try:
        conn.execute("DELETE FROM decisions")
        for aid, rec in state["assets"].items():
            for f in ASSET_FIELDS:
                if f in rec:
                    conn.execute("INSERT INTO decisions(target_kind, target_id, field, value, author, updated_at) VALUES ('asset',?,?,?,?,?)",
                                 (aid, f, jdump(rec[f]), (rec.get("by") or {}).get(f) or author, rec["ts"].get(f) or now_iso()))
        if state["order"] is not None:
            conn.execute("INSERT INTO decisions(target_kind, target_id, field, value, author, updated_at) VALUES ('film','main','shot_order',?,?,?)",
                         (jdump({"shots": state["order"]["shots"], "run_id": state["order"].get("run_id", "")}), state["order"].get("by") or author, state["order"].get("ts") or now_iso()))
        for path, e in state.get("edits", {}).items():
            conn.execute("INSERT INTO decisions(target_kind, target_id, field, value, author, updated_at) VALUES ('source',?,'value',?,?,?)",
                         (path, jdump(e["value"]), e.get("by") or author, e.get("ts") or now_iso()))
        for pid, e in (state.get("proposals") or {}).items():
            conn.execute("INSERT INTO decisions(target_kind, target_id, field, value, author, updated_at) VALUES ('proposal',?,'status',?,?,?)",
                         (pid, jdump(e["value"]), e.get("by") or author, e.get("ts") or now_iso()))
        conn.execute("DELETE FROM comments")
        for c in state["comments"].values():
            conn.execute("INSERT INTO comments(id, target_kind, target_id, asset_id, text, author, created_at, updated_at, deleted) VALUES (?,?,?,?,?,?,?,?,?)",
                         (c["id"], c["target_kind"], c["target_id"], c.get("asset_id"), c["text"], c.get("author"),
                          c["created_at"], c["updated_at"], 1 if c.get("deleted") else 0))
        at = now_iso()
        for ch in changes:
            conn.execute("INSERT INTO decision_log(at, source, target_kind, target_id, field, old_value, new_value, author) VALUES (?,?,?,?,?,?,?,?)",
                         (at, source, ch.kind, ch.target, ch.field, jdump(ch.old), jdump(ch.new), author))
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def state_to_doc(state: dict, project: str = "", run_id: str = "", snapshot_id: str = "", author: str = "owner") -> dict:
    """Render a state as a decisions document (what the page loads as its starting point)."""
    doc = empty_doc(project, author)
    doc.update(run_id=run_id, snapshot_id=snapshot_id)
    for aid, rec in state["assets"].items():
        out = {f: rec[f] for f in ASSET_FIELDS if f in rec}
        out["ts"] = dict(rec.get("ts") or {})
        doc["assets"][aid] = out
    if state["order"] is not None:
        doc["order"] = {"shots": state["order"]["shots"], "ts": state["order"].get("ts"), "run_id": state["order"].get("run_id", "")}
    doc["edits"] = {p: {"value": e["value"], "ts": e.get("ts")} for p, e in state.get("edits", {}).items()}
    doc["proposals"] = {pid: {**e["value"], "ts": e.get("ts")} for pid, e in (state.get("proposals") or {}).items()}
    doc["comments"] = sorted(state["comments"].values(), key=lambda c: c["created_at"])
    return doc
