"""Human feedback as structured text for the agent: what the owner decided and said, with the shot context.

    movie-maker review brief --project projects/sample_trip [--json]

Reads the same merged state the planner reads (database plus an unsaved ``review/decisions.json``).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Union

from src.editorial.db import DB_NAME, current_run, jload
from src.editorial.overrides import load_overrides


def build_brief(project_root: Union[str, Path]) -> dict:
    root = Path(project_root)
    ov = load_overrides(root)
    out = {"project": root.name, "run_id": None, "film_notes": [], "chapter_notes": [], "shots": [], "order_changed": ov.shot_order() is not None,
           "pronunciation": ov.lexicon_edits()}
    shots, sents, chapters = {}, {}, {}
    dbp = root / DB_NAME
    if dbp.exists():
        conn = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        run = current_run(conn)
        if run is not None:
            out["run_id"] = run["run_id"]
            shots = {r["asset_id"]: dict(r) for r in conn.execute("SELECT * FROM shots WHERE run_id=?", (run["run_id"],))}
            chapters = {r["chapter_id"]: dict(r) for r in conn.execute("SELECT * FROM chapters WHERE run_id=?", (run["run_id"],))}
            for r in conn.execute("SELECT * FROM sentences WHERE run_id=? ORDER BY start", (run["run_id"],)):
                sents.setdefault(r["chapter_id"], []).append(dict(r))
        conn.close()
    by_asset: dict = {}
    for c in ov.comments():
        if c.target_kind == "film":
            out["film_notes"].append(c.text)
        elif c.target_kind == "chapter":
            out["chapter_notes"].append({"chapter": c.target_id, "title": (chapters.get(c.target_id) or {}).get("title"), "note": c.text})
        else:
            aid = c.asset_id or c.target_id.replace("clip_", "", 1)
            by_asset.setdefault(aid, []).append(c.text)
    ids = set(by_asset) | {a for a in shots if ov.must(a) or ov.never(a) or ov.rating(a) is not None or a in ov.pinned_slices() or ov.moved_to(a)}
    for aid in sorted(ids, key=lambda a: (shots.get(a) or {}).get("ord", 1e9)):
        s = shots.get(aid) or {}
        said = [x["text"] for x in sents.get(s.get("group_id"), []) if s and x["start"] < s["tl_out"] and x["end"] > s["tl_in"]]
        out["shots"].append({
            "asset_id": aid, "clip_id": s.get("clip_id"), "chapter": s.get("group_id"), "timeline_sec": s.get("tl_in"), "duration_sec": s.get("duration"),
            "must": ov.must(aid), "never": ov.never(aid), "stars": ov.rating(aid), "slice": ov.pinned_slices().get(aid), "moved_to": ov.moved_to(aid),
            "notes": by_asset.get(aid, []), "narration_over_shot": said, "agent_reasons": jload(s.get("reasons"), [])})
    return out


def brief_markdown(b: dict) -> str:
    L = [f"# Feedback on {b['project']} (run {b['run_id']})", ""]
    if b["film_notes"]:
        L += ["## About the film"] + [f"- {n}" for n in b["film_notes"]] + [""]
    if b["chapter_notes"]:
        L += ["## About chapters"] + [f"- {c['title'] or c['chapter']}: {c['note']}" for c in b["chapter_notes"]] + [""]
    if b["shots"]:
        L.append("## Shots")
        for s in b["shots"]:
            flags = [f for f, on in (("MUST USE", s["must"]), ("NEVER USE", s["never"])) if on]
            if s["stars"] is not None:
                flags.append(f"{s['stars']} stars")
            if s["slice"]:
                flags.append(f"slice {s['slice'][0]:.2f}-{s['slice'][1]:.2f}s")
            if s["moved_to"]:
                flags.append(f"moved to {s['moved_to']}")
            when = f" at {s['timeline_sec']:.1f}s in {s['chapter']}" if s["timeline_sec"] is not None else ""
            L.append(f"- {s['asset_id']}{when}: {', '.join(flags) or 'note only'}")
            for n in s["notes"]:
                L.append(f"    note: {n}")
            if s["narration_over_shot"]:
                L.append(f"    narration over it: {' '.join(s['narration_over_shot'])[:200]}")
        L.append("")
    if b["order_changed"]:
        L += ["Shot order was changed by hand (see overrides.shot_order()).", ""]
    if b["pronunciation"]:
        L += ["## Pronunciation"] + [f"- {e.get('word')}: {e.get('respelling') or '(none)'} [{e.get('status')}]" for e in b["pronunciation"].values()]
    return "\n".join(L).rstrip() + "\n"
