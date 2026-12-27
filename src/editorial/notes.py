"""The notes bundle: every note the owner wrote on the review page, with what it is attached to and what the agent may propose.

    movie-maker review notes --project projects/NAME [--json]

Writes ``projects/<name>/review/notes_bundle.json`` (schema ``movie-maker.review-notes-bundle``, version 1) and prints it.
The agent reads the bundle, writes ``review/proposals.json`` (see ``src/editorial/proposals.py``) and the owner accepts or
rejects each proposal in the page. Nothing here changes the cut: it only reads ``edit.sqlite`` and ``review/decisions.json``.

Notes come from the same merged state the planner reads (``load_overrides``: the database overlaid with an unsaved
``decisions.json``). A note is a comment on a shot (``c:shot:<clip id>``), a chapter, the whole film or a library asset.

For a shot note the bundle carries the shot (asset, chapter, timeline position, source range and the pinned slice,
ratings, the planner's reasons and scores) and ``candidates``: assets the agent may propose in its place, each with the
reason it is a candidate (``planner_alternative``, ``same_moment``, ``near_duplicate``, ``unused_in_chapter``), its
library status, ratings and whether it is already in the cut. Other takes of the same source file come as
``other_ranges``: the stretches of the clip the cut does not use.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from src.core.manifest import haversine_km
from src.editorial.db import DB_NAME, current_run, jload, now_iso
from src.editorial.overrides import load_overrides

BUNDLE_SCHEMA = "movie-maker.review-notes-bundle"
BUNDLE_VERSION = 1
BUNDLE_FILE = Path("review") / "notes_bundle.json"
PROPOSALS_FILE = Path("review") / "proposals.json"

# library statuses an asset can never be proposed from (curation or the manifest dropped it, or it is not media)
UNUSABLE = {"junk": "curation excluded it as junk", "excluded": "the manifest excludes it", "never": "you marked it never use", "out_of_focus": "the focus gate dropped it",
            "sidecar": "not media", "companion": "not media", "unsupported": "not a supported file"}
MIN_RANGE_SEC = 1.0
CAND_CAP = 12


def _limits() -> dict:
    try:
        from src.director import planner
        return {"min_shot_sec": float(planner.MIN_SHOT_SEC), "moment_sec": float(planner.MOMENT_SEC), "moment_km": float(planner.MOMENT_KM)}
    except Exception:
        return {"min_shot_sec": 1.6, "moment_sec": 180.0, "moment_km": 0.15}


def open_ro(root: Path) -> Optional[sqlite3.Connection]:
    dbp = Path(root) / DB_NAME
    if not dbp.exists():
        return None
    conn = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _t(s: Optional[str]) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(s) if s else None
    except ValueError:
        return None


class ProjectData:
    """What the bundle, the rules and the validator need to know about a project's current run, read once."""

    def __init__(self, root: Union[str, Path]):
        root = Path(root)
        self.root = root.parent if root.is_file() else root
        self.limits = _limits()
        self.ov = load_overrides(self.root)
        self.run: Optional[dict] = None
        self.assets: Dict[str, dict] = {}
        self.shots: List[dict] = []
        self.chapters: Dict[str, dict] = {}
        self.sentences: Dict[str, List[dict]] = {}
        self.library: Dict[str, dict] = {}
        self.by_clip: Dict[str, dict] = {}
        self.by_asset: Dict[str, dict] = {}
        self.cut_assets: set = set()
        conn = open_ro(self.root)
        if conn is None:
            return
        try:
            run = current_run(conn)
            self.assets = {r["asset_id"]: dict(r) for r in conn.execute("SELECT * FROM assets")}
            if run is None:
                return
            self.run = dict(run)
            rid = self.run["run_id"]
            for r in conn.execute("SELECT * FROM shots WHERE run_id=? ORDER BY ord", (rid,)):
                d = dict(r)
                d["extra"] = jload(d.get("extra"), {}) or {}
                d["reasons"] = jload(d.get("reasons"), []) or []
                d["scores"] = jload(d.get("scores"), {}) or {}
                d["alternatives"] = [a["asset_id"] if isinstance(a, dict) else str(a) for a in (jload(d.get("alternatives"), []) or [])]
                self.shots.append(d)
            for r in conn.execute("SELECT * FROM chapters WHERE run_id=? ORDER BY ord", (rid,)):
                self.chapters[r["chapter_id"]] = dict(r)
            for r in conn.execute("SELECT * FROM sentences WHERE run_id=? ORDER BY start", (rid,)):
                self.sentences.setdefault(r["chapter_id"], []).append(dict(r))
            try:
                self.library = {r["asset_id"]: dict(r) for r in conn.execute("SELECT * FROM library WHERE run_id=?", (rid,))}
            except sqlite3.Error:
                self.library = {}
        finally:
            conn.close()
        self.by_clip = {s["clip_id"]: s for s in self.shots}
        for s in self.shots:
            self.by_asset.setdefault(s["asset_id"], s)
        self.cut_assets = {s["asset_id"] for s in self.shots}

    # ---------------------------------------------------------------- lookups
    @property
    def run_id(self) -> str:
        return (self.run or {}).get("run_id", "")

    def speed(self, shot: dict) -> float:
        try:
            v = float((shot.get("extra") or {}).get("speed") or 1.0)
        except (TypeError, ValueError):
            v = 1.0
        return v if v > 0 else 1.0

    def planned_slice(self, shot: dict) -> Tuple[float, float]:
        return float(shot["src_in"] or 0.0), float(shot["src_out"] or 0.0)

    def effective_slice(self, shot: dict) -> Tuple[float, float]:
        p = self.ov.pinned_slices().get(shot["asset_id"])
        return (float(p[0]), float(p[1])) if p else self.planned_slice(shot)

    def rating(self, aid: str) -> Optional[float]:
        r = self.ov.rating(aid)
        if r is not None:
            return float(r)
        a = self.assets.get(aid) or {}
        return float(a["agent_stars"]) if a.get("agent_stars") is not None else None

    def status(self, aid: str) -> str:
        if aid in self.cut_assets:
            return "in_cut"
        return (self.library.get(aid) or {}).get("status") or ("unknown" if aid in self.assets else "missing")


# --------------------------------------------------------------------- candidates

def _asset_card(d: ProjectData, aid: str, relations: List[str], base: Optional[dict]) -> dict:
    a = d.assets.get(aid) or {}
    lib = d.library.get(aid) or {}
    status = d.status(aid)
    why_not = UNUSABLE.get(status) or ("you marked it never use" if d.ov.never(aid) else None)
    card = {"asset_id": aid, "relations": relations, "status": status, "library_reason": lib.get("reason"), "in_cut": aid in d.cut_assets,
            "media_type": a.get("media_type"), "camera": a.get("camera"), "captured_at": a.get("captured_at"), "duration_sec": a.get("duration_sec"),
            "stars": {"agent": a.get("agent_stars"), "human": d.ov.rating(aid)}, "sharpness": a.get("sharpness"), "faces": a.get("faces"),
            "usable": why_not is None and aid in d.assets, "why_not": why_not or (None if aid in d.assets else "not in the database")}
    if base is not None:
        ta, tb = _t(a.get("captured_at")), _t(base.get("captured_at"))
        card["seconds_apart"] = round(abs((ta - tb).total_seconds()), 1) if ta and tb else None
        if None not in (a.get("gps_lat"), a.get("gps_lon"), base.get("gps_lat"), base.get("gps_lon")):
            card["km_apart"] = round(haversine_km(a["gps_lat"], a["gps_lon"], base["gps_lat"], base["gps_lon"]), 3)
        else:
            card["km_apart"] = None
    return card


def _rank(c: dict, base_type: Optional[str]) -> tuple:
    stars = c["stars"]["human"] if c["stars"]["human"] is not None else c["stars"]["agent"]
    pri = {"planner_alternative": 0, "same_moment": 1, "near_duplicate": 1, "unused_in_chapter": 2}
    rel = min((pri.get(r, 3) for r in c["relations"]), default=3)
    return (not c["usable"], c["in_cut"], rel, c["media_type"] != base_type, -(stars if stars is not None else -1), -(c["sharpness"] or 0), c["asset_id"])


def candidates_for(d: ProjectData, shot: dict, cap: int = CAND_CAP) -> List[dict]:
    """Assets that could stand in for ``shot``, best first. Same moment uses the planner's own limits (180 s, 0.15 km)."""
    aid = shot["asset_id"]
    base = d.assets.get(aid) or {}
    rel: Dict[str, List[str]] = {}

    def add(x: str, r: str) -> None:
        if x != aid and x in d.assets:
            rel.setdefault(x, [])
            if r not in rel[x]:
                rel[x].append(r)
    for x in shot["alternatives"]:
        add(x, "planner_alternative")
    my_ref = (d.library.get(aid) or {}).get("ref_asset")
    for x, row in d.library.items():
        if row.get("status") == "near_duplicate" and (row.get("ref_asset") == aid or (my_ref and (row.get("ref_asset") == my_ref or x == my_ref))):
            add(x, "near_duplicate")
    if my_ref and (d.library.get(aid) or {}).get("status") == "near_duplicate":
        add(my_ref, "near_duplicate")
    t0 = _t(base.get("captured_at"))
    if t0 is not None:
        for x, a in d.assets.items():
            if x == aid or a.get("media_type") == "other":
                continue
            t1 = _t(a.get("captured_at"))
            if t1 is None or abs((t1 - t0).total_seconds()) > d.limits["moment_sec"]:
                continue
            if None not in (a.get("gps_lat"), a.get("gps_lon"), base.get("gps_lat"), base.get("gps_lon")) \
                    and haversine_km(a["gps_lat"], a["gps_lon"], base["gps_lat"], base["gps_lon"]) > d.limits["moment_km"]:
                continue
            add(x, "same_moment")
    for x, row in d.library.items():
        if row.get("status") == "unused" and row.get("chapter_id") == shot["group_id"]:
            add(x, "unused_in_chapter")
    cards = [_asset_card(d, x, r, base) for x, r in rel.items()]
    cards.sort(key=lambda c: _rank(c, shot.get("media_type")))
    return cards[:cap]


def other_ranges(d: ProjectData, shot: dict) -> List[List[float]]:
    """Stretches of the same video file the cut does not use (at least a second long): other takes of the same source."""
    if shot.get("media_type") != "video":
        return []
    dur = (d.assets.get(shot["asset_id"]) or {}).get("duration_sec") or 0.0
    if dur <= 0:
        return []
    used = sorted(d.effective_slice(s) for s in d.shots if s["asset_id"] == shot["asset_id"])
    out, cur = [], 0.0
    for a, b in used:
        if a - cur >= MIN_RANGE_SEC:
            out.append([round(cur, 2), round(a, 2)])
        cur = max(cur, b)
    if dur - cur >= MIN_RANGE_SEC:
        out.append([round(cur, 2), round(dur, 2)])
    return out


# --------------------------------------------------------------------- targets

def shot_target(d: ProjectData, shot: dict) -> dict:
    aid = shot["asset_id"]
    a = d.assets.get(aid) or {}
    ch = d.chapters.get(shot["group_id"]) or {}
    pin = d.ov.pinned_slices().get(aid)
    said = [s["text"] for s in d.sentences.get(shot["group_id"], []) if s["start"] is not None and s["start"] < shot["tl_out"] and s["end"] > shot["tl_in"]]
    return {"clip_id": shot["clip_id"], "asset_id": aid, "chapter": {"id": shot["group_id"], "title": ch.get("title")},
            "position": {"index": shot["ord"], "tl_in": shot["tl_in"], "tl_out": shot["tl_out"], "duration": shot["duration"]},
            "source": {"media_type": shot["media_type"], "in": shot["src_in"], "out": shot["src_out"], "duration": a.get("duration_sec"),
                       "pinned_slice": list(pin) if pin else None, "speed": d.speed(shot),
                       "interest": _interest_samples(a.get("path"), shot) if shot["media_type"] == "video" else None},
            "ratings": {"agent_stars": a.get("agent_stars"), "human_stars": d.ov.rating(aid), "file_rating": a.get("file_rating")},
            "flags": {"must": d.ov.must(aid), "never": d.ov.never(aid), "swap": d.ov.swaps().get(aid), "moved_to": d.ov.moved_to(aid)},
            "planner": {"reasons": shot["reasons"], "scores": shot["scores"], "alternatives": shot["alternatives"]},
            "narration_over_shot": said, "camera": a.get("camera"), "captured_at": a.get("captured_at")}


def _interest_samples(path: Optional[str], shot: dict, step: float = 0.25) -> Optional[List[List[float]]]:
    """``[[t, interest], ...]`` every ``step`` seconds across the shot's source slice, from the highlight analysis cache
    (``curate.highlights``), so a trim can keep the strongest part. None when the clip was never analysed: this never
    computes."""
    if not path:
        return None
    try:
        from src.curate import highlights as H
        if not H.is_cached(path):
            return None
        vi = H.analyze_video(path)
        if vi.error or not vi.n:
            return None
        curve = H.interest_curve(vi)
        a, b = float(shot["src_in"]), float(shot["src_out"])
        out, t = [], a
        while t <= b + 1e-9:
            i = min(int(round(t * vi.fps)), vi.n - 1)
            out.append([round(t, 3), round(float(curve.interest[i]), 4)])
            t += step
        return out
    except Exception:  # noqa: BLE001  the bundle is context, a missing curve only costs the trim its best window
        return None


def chapter_target(d: ProjectData, cid: str) -> Optional[dict]:
    ch = d.chapters.get(cid)
    if ch is None:
        return None
    shots = [s for s in d.shots if s["group_id"] == cid]
    return {"id": cid, "title": ch.get("title"), "kind": ch.get("kind"),
            "runtime": {"tl_start": ch.get("tl_start"), "tl_end": ch.get("tl_end"), "seconds": round((ch.get("tl_end") or 0) - (ch.get("tl_start") or 0), 2),
                        "shots_seconds": round(sum(s["duration"] or 0 for s in shots), 2)},
            "narration_seconds": ch.get("vo_dur"), "script": ch.get("script"),
            "shots": [{"clip_id": s["clip_id"], "asset_id": s["asset_id"], "tl_in": s["tl_in"], "duration": s["duration"], "media_type": s["media_type"],
                       "source_in": s["src_in"], "source_out": s["src_out"], "speed": d.speed(s), "stars": d.rating(s["asset_id"])} for s in shots]}


def resolve_note(d: ProjectData, c) -> Tuple[str, Optional[dict]]:
    """(kind, shot row or None) for a comment. Shot notes are keyed by clip id; a clip id from another run is matched by asset."""
    if c.target_kind == "shot":
        s = d.by_clip.get(c.target_id) or d.by_asset.get(c.asset_id or c.target_id.replace("clip_", "", 1))
        return "shot", s
    if c.target_kind == "asset":
        return "asset", d.by_asset.get(c.target_id)
    return c.target_kind, None


def live_notes(d: ProjectData) -> list:
    return [c for c in d.ov.comments() if (c.text or "").strip()]


def load_proposal_status(root: Path) -> Dict[str, dict]:
    """Proposal id -> {status, ts} the owner recorded (database plus an unsaved decisions.json)."""
    from src.editorial import decisions as D
    state = D.empty_state()
    conn = open_ro(root)
    if conn is not None:
        try:
            state = D.load_state(conn)
        finally:
            conn.close()
    jp = root / "review" / "decisions.json"
    if jp.exists():
        try:
            state, _ = D.merge(state, json.loads(jp.read_text(encoding="utf-8")))
        except (ValueError, D.DecisionsError):
            pass
    return {pid: {"status": (r.get("value") or {}).get("status", "pending"), "ts": r.get("ts")} for pid, r in (state.get("proposals") or {}).items()}


def build_bundle(project_root: Union[str, Path], d: Optional[ProjectData] = None) -> dict:
    d = d or ProjectData(project_root)
    root = d.root
    out: Dict[str, Any] = {"schema": BUNDLE_SCHEMA, "version": BUNDLE_VERSION, "project": root.name, "run_id": d.run_id, "generated_at": now_iso(),
                           "limits": d.limits, "film": None, "notes": []}
    if d.run is None:
        return out
    out["film"] = {"runtime_seconds": d.run.get("duration_sec"), "shots": len(d.shots),
                   "chapters": [{"id": cid, "title": c.get("title"), "seconds": round((c.get("tl_end") or 0) - (c.get("tl_start") or 0), 2)} for cid, c in d.chapters.items()]}
    decided = load_proposal_status(root)
    existing: Dict[str, List[str]] = {}
    pf = root / PROPOSALS_FILE
    if pf.exists():
        try:
            for p in (json.loads(pf.read_text(encoding="utf-8")).get("proposals") or []):
                for n in p.get("notes") or []:
                    existing.setdefault(n, []).append(p.get("id"))
        except (ValueError, AttributeError):
            pass
    for c in live_notes(d):
        kind, shot = resolve_note(d, c)
        note: Dict[str, Any] = {"id": c.id, "kind": kind, "text": c.text.strip(), "created_at": c.created_at, "author": c.author, "target": None}
        if shot is not None:
            note["target"] = shot_target(d, shot)
            note["candidates"] = candidates_for(d, shot)
            note["other_ranges"] = other_ranges(d, shot)
        elif kind == "chapter":
            note["target"] = chapter_target(d, c.target_id)
        elif kind == "asset":
            aid = c.target_id
            note["target"] = {"asset_id": aid, "status": d.status(aid), "library_reason": (d.library.get(aid) or {}).get("reason"),
                              "stars": {"agent": (d.assets.get(aid) or {}).get("agent_stars"), "human": d.ov.rating(aid)},
                              "flags": {"must": d.ov.must(aid), "never": d.ov.never(aid)}}
        if note["target"] is None and kind != "film":
            note["stale"] = True
            note["stale_reason"] = "the shot or chapter is not in the current run" if kind in ("shot", "chapter") else "not attached to anything in the current run"
        note["proposals"] = [{"id": pid, "status": (decided.get(pid) or {}).get("status", "pending")} for pid in existing.get(c.id, [])]
        out["notes"].append(note)
    return out


def write_bundle(project_root: Union[str, Path], bundle: Optional[dict] = None) -> Tuple[Path, dict]:
    root = Path(project_root)
    root = root.parent if root.is_file() else root
    bundle = bundle or build_bundle(root)
    path = root / BUNDLE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(bundle, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return path, bundle


def bundle_markdown(b: dict) -> str:
    L = [f"# Notes on {b['project']} (run {b['run_id']})", ""]
    if not b["notes"]:
        return "\n".join(L + ["No notes yet. Write notes on shots, chapters or the film in the review page, save, then run this again.", ""])
    for n in b["notes"]:
        t = n.get("target") or {}
        where = ""
        if n["kind"] == "shot" and t:
            pos = t["position"]
            where = f" on {t['asset_id']} ({t['chapter']['title'] or t['chapter']['id']}, {int(pos['tl_in'] // 60)}:{pos['tl_in'] % 60:04.1f}, {pos['duration']:.1f} s)"
        elif n["kind"] == "chapter" and t:
            where = f" on chapter {t['title']} ({t['runtime']['seconds']:.0f} s, {len(t['shots'])} shots)"
        elif n["kind"] == "asset" and t:
            where = f" on library asset {t['asset_id']} ({t['status']})"
        if n.get("stale"):
            where += f" [stale: {n['stale_reason']}]"
        L.append(f"- {n['id']}{where}: {n['text']}")
        for c in (n.get("candidates") or [])[:5]:
            st = c["stars"]["human"] if c["stars"]["human"] is not None else c["stars"]["agent"]
            L.append(f"    candidate {c['asset_id']} ({'/'.join(c['relations'])}, {c['status']}, {c['media_type']}, "
                     f"{'-' if st is None else f'{st:.1f} stars'}{'' if c['usable'] else ', not usable: ' + str(c['why_not'])})")
        if n.get("other_ranges"):
            L.append("    other ranges of the same file: " + ", ".join(f"{a:.1f}-{b:.1f} s" for a, b in n["other_ranges"]))
        for p in n.get("proposals") or []:
            L.append(f"    proposal {p['id']}: {p['status']}")
    return "\n".join(L) + "\n"
