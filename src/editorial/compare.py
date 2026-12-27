"""Compare two runs of the edit database: which shots were added, removed, moved or retrimmed, and why (Q4).

``compare_runs(conn, a_id, b_id)`` reads two runs (``a`` is the older cut, ``b`` the newer) and returns one JSON
document (``movie-maker.run-compare``): totals, one summary row per chapter, and the list of changes.

Matching. Shots are matched across the runs by asset id plus an overlapping source range, because the same asset
can appear twice in a cut. Within one asset the best overlap (intersection over union of the source ranges) wins,
then the same chapter, then the closest relative position in the film. A photo has no real source range (its
``src_out`` is the shot length), so two shots of the same photo always overlap. Whatever is left of one asset after
that, exactly one shot on each side with disjoint ranges, is paired as a retrim to another part of the same clip.
Anything unmatched is ``removed`` (in a only) or ``added`` (in b only).

Classes of a matched pair (a shot can be both moved and retrimmed; every class it has is counted):

* ``moved``: it changed chapter, or its place in the chapter's order changed. The order test is a longest common
  subsequence over the matched shots of each chapter, so one insertion or removal does not mark everything after
  it: only the shots outside the longest common order are reported as moves.
* ``retrimmed``: a video whose source in or out moved by more than ``TRIM_TOL`` seconds, or any shot whose length
  changed by more than that (slow motion, a held photo).
* ``unchanged``: neither.

Why. A reason is attached only where the data holds one, and says where it came from (``source``):

* ``planner``: the planner's own decision on the shot in run b (rating, focus, camera band, hold, pinned slice,
  reaction pair, dialogue, the sentence it sits under, human swap), kept as written.
* ``human``: a decision from decisions.json (must, never, stars, trim, group, swap), only when it was recorded
  before run b was built, so it can have been applied.
* ``library``: why the asset is or is not in run b (junk, near_duplicate, out_of_focus, excluded, moment, never),
  taken from run b's library table; for a rendered run, the focus gate and never list of the latest plan that
  came before it.
* ``narration``: the shot sat under a sentence that was removed from, or added to, the chapter's script.

Where nothing of that exists the reason is the literal text ``no recorded reason``. Nothing is guessed.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from src.editorial import decisions as D
from src.editorial import versions as VN
from src.editorial.db import jload

SCHEMA_ID = "movie-maker.run-compare"
VERSION = 1
TRIM_TOL = 0.25              # seconds: smaller differences in source in/out or in length are not a retrim
NO_REASON = "no recorded reason"
KINDS = ("added", "removed", "moved", "retrimmed")


# ------------------------------------------------------------------------ loading

def previous_run_id(conn, run_id: str, same_kind: bool = True) -> Optional[str]:
    """The run built just before ``run_id`` (None for the first). With ``same_kind`` a rendered run is compared with the render
    before it, skipping the plan it was made from, and a plan with the plan before it; when none of its kind came earlier, any earlier run."""
    row = conn.execute("SELECT built_at, kind FROM runs WHERE run_id=?", (run_id,)).fetchone()
    if row is None:
        return None
    sql = "SELECT run_id FROM runs WHERE (built_at < ? OR (built_at = ? AND run_id < ?)){} ORDER BY built_at DESC, run_id DESC LIMIT 1"
    args = (row["built_at"], row["built_at"], run_id)
    if same_kind:
        hit = conn.execute(sql.format(" AND COALESCE(kind, 'render') = ?"), args + (row["kind"] or "render",)).fetchone()
        if hit:
            return hit["run_id"]
    hit = conn.execute(sql.format(""), args).fetchone()
    return hit["run_id"] if hit else None


def resolve_run(conn, ref: Optional[str]) -> Optional[str]:
    """A run id from an id, an exact label, a version name ("v6 film") or an unambiguous suffix of an id ("v6")."""
    if ref is None:
        return None
    rows = [dict(r) for r in conn.execute("SELECT run_id, label, kind FROM runs ORDER BY built_at")]
    title = VN.project_title(conn)
    for r in rows:
        r["name"] = VN.display_name(r["run_id"], r["kind"], r["label"], title)    # "v6.1 plan", the name the page and `review runs` show
    for test in (lambda r: r["run_id"] == ref, lambda r: (r["label"] or "") == ref, lambda r: r["name"] == ref, lambda r: r["run_id"].endswith(ref),
                 lambda r: (r["label"] or "").lower() == ref.lower(), lambda r: r["name"].lower() == ref.lower()):
        hit = [r["run_id"] for r in rows if test(r)]
        if len(hit) == 1:
            return hit[0]
        if len(hit) > 1:
            raise KeyError(f"{ref!r} is ambiguous: {', '.join(hit)}")
    raise KeyError(f"unknown run {ref!r}; the database has: {', '.join(r['run_id'] for r in rows) or 'no runs'}")


def split_sentences(text: str) -> List[str]:
    """A script cut into sentences, for a run whose database has no sentence rows."""
    t = re.sub(r"\s+", " ", re.sub(r"\[[^\]]*\]", " ", text or ""))
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]


def load_run(conn, run_id: str) -> dict:
    row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
    if row is None:
        have = [r[0] for r in conn.execute("SELECT run_id FROM runs ORDER BY built_at")]
        raise KeyError(f"unknown run {run_id!r}; the database has: {', '.join(have) or 'no runs'}")
    chapters = [dict(r) for r in conn.execute("SELECT * FROM chapters WHERE run_id=? ORDER BY ord", (run_id,))]
    sents: Dict[str, List[str]] = defaultdict(list)
    for r in conn.execute("SELECT chapter_id, text FROM sentences WHERE run_id=? ORDER BY chapter_id, idx", (run_id,)):
        sents[r["chapter_id"]].append(r["text"])
    for c in chapters:
        if c["chapter_id"] not in sents and c.get("script"):
            sents[c["chapter_id"]] = split_sentences(c["script"])
    shots = []
    for r in conn.execute("SELECT * FROM shots WHERE run_id=? ORDER BY ord", (run_id,)):
        d = dict(r)
        d["decision"] = jload(d.pop("decision_json"), None)
        d["extra"] = jload(d.get("extra"), {}) or {}
        shots.append(d)
    library = {r["asset_id"]: dict(r) for r in conn.execute("SELECT * FROM library WHERE run_id=?", (run_id,))}
    return {"run": dict(row), "chapters": chapters, "sentences": dict(sents), "shots": shots, "library": library,
            "notes": jload(row["notes_json"], {}) or {}}


# ----------------------------------------------------------------------- matching

def _is_photo(s: dict) -> bool:
    return s.get("media_type") != "video" or (s.get("src_out") or 0) <= (s.get("src_in") or 0)


def source_overlap(a: dict, b: dict) -> float:
    """0 when the source ranges of two shots of one asset do not overlap, else a score in (0, 1] (intersection over union).
    A photo's range is meaningless (it is the shot length), so a photo always overlaps itself."""
    if _is_photo(a) or _is_photo(b):
        return 1.0
    lo, hi = max(a["src_in"], b["src_in"]), min(a["src_out"], b["src_out"])
    inter = hi - lo
    if inter <= 0:
        return 0.0
    union = max(a["src_out"], b["src_out"]) - min(a["src_in"], b["src_in"])
    return inter / union if union > 0 else 1.0


def match_shots(a_shots: List[dict], b_shots: List[dict]) -> Tuple[List[Tuple[int, int, bool]], List[int], List[int]]:
    """Pair shots of two runs. Returns ``(pairs, removed, added)``: pairs are ``(index in a, index in b, disjoint)`` where
    ``disjoint`` marks the second-pass retrim to another part of the clip; ``removed`` and ``added`` are unmatched indexes."""
    na, nb = max(1, len(a_shots)), max(1, len(b_shots))
    by_a: Dict[str, List[int]] = defaultdict(list)
    by_b: Dict[str, List[int]] = defaultdict(list)
    for i, s in enumerate(a_shots):
        by_a[s["asset_id"]].append(i)
    for j, s in enumerate(b_shots):
        by_b[s["asset_id"]].append(j)
    pairs: List[Tuple[int, int, bool]] = []
    for asset, ai in by_a.items():
        bj = by_b.get(asset)
        if not bj:
            continue
        cands = []
        for i in ai:
            for j in bj:
                ov = source_overlap(a_shots[i], b_shots[j])
                if ov > 0:
                    same_ch = a_shots[i]["group_id"] == b_shots[j]["group_id"]
                    cands.append((-round(ov, 3), 0 if same_ch else 1, abs(i / na - j / nb), i, j))
        cands.sort()
        used_a, used_b = set(), set()
        for _, _, _, i, j in cands:
            if i in used_a or j in used_b:
                continue
            used_a.add(i)
            used_b.add(j)
            pairs.append((i, j, False))
        left_a, left_b = [i for i in ai if i not in used_a], [j for j in bj if j not in used_b]
        if len(left_a) == 1 and len(left_b) == 1:      # the only two shots of this asset left: a retrim to another part of the clip
            pairs.append((left_a[0], left_b[0], True))
    matched_a, matched_b = {p[0] for p in pairs}, {p[1] for p in pairs}
    removed = [i for i in range(len(a_shots)) if i not in matched_a]
    added = [j for j in range(len(b_shots)) if j not in matched_b]
    pairs.sort()
    return pairs, removed, added


def lcs_align(seq_a: List[Any], seq_b: List[Any]) -> List[Tuple[int, int]]:
    """Index pairs ``(i, j)`` of one longest common subsequence of two sequences, in order. The tie-break is fixed (the page
    uses the same walk), so both sides report the same alignment."""
    n, m = len(seq_a), len(seq_b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            dp[i][j] = dp[i + 1][j + 1] + 1 if seq_a[i] == seq_b[j] else max(dp[i + 1][j], dp[i][j + 1])
    out, i, j = [], 0, 0
    while i < n and j < m:
        if seq_a[i] == seq_b[j]:
            out.append((i, j))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return out


def lcs_keep(seq_a: List[Any], seq_b: List[Any]) -> set:
    """The elements of the longest common subsequence (the shots that kept their relative order)."""
    return {seq_a[i] for i, _ in lcs_align(seq_a, seq_b)}


def _positions(shots: List[dict]) -> Dict[int, Tuple[int, int]]:
    """Shot index -> (1-based position in its chapter, shots in that chapter), in film order."""
    per: Dict[str, List[int]] = defaultdict(list)
    for i, s in sorted(enumerate(shots), key=lambda t: (t[1]["ord"], t[0])):
        per[s["group_id"]].append(i)
    out = {}
    for lst in per.values():
        for k, i in enumerate(lst, 1):
            out[i] = (k, len(lst))
    return out


def _retrim(a: dict, b: dict) -> List[str]:
    bits = []
    if not _is_photo(a) and not _is_photo(b) and (abs(a["src_in"] - b["src_in"]) > TRIM_TOL or abs(a["src_out"] - b["src_out"]) > TRIM_TOL):
        bits.append(f"source {a['src_in']:.1f} to {a['src_out']:.1f} s became {b['src_in']:.1f} to {b['src_out']:.1f} s")
    if abs((a["duration"] or 0) - (b["duration"] or 0)) > TRIM_TOL:
        bits.append(f"length {a['duration']:.1f} s became {b['duration']:.1f} s")
    return bits


# ------------------------------------------------------------------------ reasons

def _norm(s: Optional[str]) -> str:
    return re.sub(r" +", " ", re.sub(r"[^a-z0-9 ]+", "", re.sub(r"\s+", " ", (s or "").lower()))).strip()


def _fmt_at(ts: Optional[str]) -> str:
    return (ts or "")[:10]


def _human(asset: str, field: str, state: dict, as_of) -> Optional[Tuple[Any, str]]:
    """A human decision on ``asset`` recorded no later than ``as_of`` (a datetime, or None for any): (value, 'by author on date')."""
    rec = (state.get("assets") or {}).get(asset) or {}
    if field not in rec:
        return None
    ts = (rec.get("ts") or {}).get(field)
    t = D.parse_ts(ts)
    if as_of is not None and t is not None and t > as_of:
        return None
    return rec[field], f"{(rec.get('by') or {}).get(field) or 'you'}, {_fmt_at(ts)}".strip(", ")


PLANNER_CODES = (("share band", "camera_band"), ("slow motion", "pacing"), ("time lapse", "pacing"), ("held longer", "pacing"), ("pinned", "pinned"),
                 ("must-use", "must"), ("human", "human"), ("reaction pair", "pair"), ("dialogue:", "dialogue"), ("under “", "sync"),
                 ("in focus", "focus"), ("star rating", "rating"), ("added to fill", "fill"), ("focus", "focus"))
RETRIM_CODES = {"pacing", "pinned", "dialogue", "must", "human"}
SPEED_LABEL = {"slow_motion": "slow motion", "time_lapse": "time lapse"}


def _planner(shot: dict, only: Optional[set] = None) -> List[dict]:
    """The planner's recorded reasons on a shot, plus the structured decision fields that are not already in the text."""
    out: List[dict] = []
    dec, ex = shot.get("decision"), shot.get("extra") or {}
    if dec:
        for text in dec.get("reasons") or []:
            code = next((c for k, c in PLANNER_CODES if k in text), "planner")
            if only is None or code in only:
                out.append({"source": "planner", "code": code, "text": text})
        if dec.get("moment_exempt") and (only is None or "moment" in only):
            out.append({"source": "planner", "code": "moment", "text": "exempt from the per-moment cap (reaction pair, dialogue, must-use or a strong sentence match)"})
        if dec.get("pinned") and not any(r["code"] == "pinned" for r in out) and (only is None or "pinned" in only):
            out.append({"source": "planner", "code": "pinned", "text": "slice pinned by the human"})
    if ex.get("dialogue_feature") and (only is None or "dialogue" in only) and not any(r["code"] == "dialogue" for r in out):
        out.append({"source": "planner", "code": "dialogue", "text": f"dialogue feature: “{ex.get('dialogue_text') or ''}”".replace(": “”", "")})
    if ex.get("speed_kind") and (only is None or "pacing" in only) and not any("motion" in r["text"] or "lapse" in r["text"] for r in out):
        out.append({"source": "planner", "code": "pacing", "text": f"{SPEED_LABEL.get(ex['speed_kind'], ex['speed_kind'])}, speed {ex.get('speed', 1)}"})
    return out


STRUCTURE = {"cold_open": "now in the cold open: a hook from the best moments of the whole trip",
             "reprise": "now in the reprise: an echo of earlier moments"}


def _structure(shot: dict) -> List[dict]:
    t = STRUCTURE.get(shot["group_id"])
    return [{"source": "planner", "code": "structure", "text": t}] if t else []


def _removed_reasons(a_shot: dict, b: dict, ctx: dict) -> List[dict]:
    out: List[dict] = []
    aid = a_shot["asset_id"]
    nv = _human(aid, "never", ctx["state"], ctx["as_of"])
    if nv and nv[0]:
        out.append({"source": "human", "code": "never", "text": f"never use ({nv[1]})"})
    sw = _human(aid, "swap", ctx["state"], ctx["as_of"])
    if sw and sw[0]:
        out.append({"source": "human", "code": "swap", "text": f"swapped for {sw[0]} ({sw[1]})"})
    lib = b["library"].get(aid)
    if lib:
        out.append({"source": "library", "code": lib["status"], "text": lib["reason"] or lib["status"], "status": lib["status"]})
    if aid in ctx["plan_focus_out"] and not (lib and lib["status"] == "out_of_focus"):
        out.append({"source": "library", "code": "out_of_focus", "status": "out_of_focus",
                    "text": f"out of focus: dropped by the focus gate of the plan {ctx['plan_label']}"})
    if aid in ctx["plan_never"] and not any(r["code"] == "never" for r in out):
        out.append({"source": "library", "code": "never", "status": "never", "text": f"never use, honoured by the plan {ctx['plan_label']}"})
    sent = ((a_shot.get("decision") or {}).get("matched_sentence")) or (a_shot.get("extra") or {}).get("matched_sentence")
    if sent and _norm(sent) in ctx["removed_sentences"]:
        out.append({"source": "narration", "code": "sentence_removed", "text": f"the sentence it sat under was removed or reworded: “{sent}”"})
    return out


def _added_reasons(b_shot: dict, a: dict, ctx: dict) -> List[dict]:
    out: List[dict] = []
    aid = b_shot["asset_id"]
    mu = _human(aid, "must", ctx["state"], ctx["as_of"])
    if mu and mu[0]:
        out.append({"source": "human", "code": "must", "text": f"must use ({mu[1]})"})
    for who, st in ctx["state"].get("assets", {}).items():
        if st.get("swap") == aid:
            sw = _human(who, "swap", ctx["state"], ctx["as_of"])
            if sw and sw[0] == aid:
                out.append({"source": "human", "code": "swap", "text": f"used in place of {who} ({sw[1]})"})
    stars = _human(aid, "stars", ctx["state"], ctx["as_of"])
    if stars and stars[0] and not any("human rating" in r["text"] for r in _planner(b_shot)):
        out.append({"source": "human", "code": "stars", "text": f"your rating {stars[0]} stars ({stars[1]})"})
    out += _structure(b_shot) + _planner(b_shot)
    lib = a["library"].get(aid)
    if lib and lib["status"] not in ("in_cut", "unused"):
        out.append({"source": "library", "code": lib["status"], "status": lib["status"], "text": f"in the earlier cut it was out: {lib['reason'] or lib['status']}"})
    sent = ((b_shot.get("decision") or {}).get("matched_sentence")) or (b_shot.get("extra") or {}).get("matched_sentence")
    if sent and _norm(sent) in ctx["added_sentences"]:
        out.append({"source": "narration", "code": "sentence_added", "text": f"it sits under a sentence that is new in this chapter: “{sent}”"})
    return out


def _moved_reasons(a_shot: dict, b_shot: dict, chapter_changed: bool, ctx: dict) -> List[dict]:
    out: List[dict] = []
    aid = b_shot["asset_id"]
    if chapter_changed:
        g = _human(aid, "group", ctx["state"], ctx["as_of"])
        if g and g[0] == b_shot["group_id"]:
            out.append({"source": "human", "code": "group", "text": f"you moved it to this chapter ({g[1]})"})
    if chapter_changed:
        out += _structure(b_shot)
    out += _planner(b_shot, only={"sync", "pair", "dialogue", "must", "human", "fill"})
    return out


def _retrim_reasons(a_shot: dict, b_shot: dict, ctx: dict) -> List[dict]:
    out: List[dict] = []
    aid = b_shot["asset_id"]
    sl = _human(aid, "slice", ctx["state"], ctx["as_of"])
    if sl and sl[0] and abs(sl[0][0] - b_shot["src_in"]) <= TRIM_TOL and abs(sl[0][1] - b_shot["src_out"]) <= TRIM_TOL:
        out.append({"source": "human", "code": "slice", "text": f"your trim {sl[0][0]:.1f} to {sl[0][1]:.1f} s ({sl[1]})"})
    out += _planner(b_shot, only=RETRIM_CODES)
    sc = (b_shot.get("decision") or {}).get("scores") or {}
    if sc.get("hold") and not any(r["code"] == "pacing" for r in out):
        out.append({"source": "planner", "code": "pacing", "text": f"earned a longer hold (score {sc['hold']})"})
    return out


# ------------------------------------------------------------------------- diff

def narration_diff(a_sents: List[str], b_sents: List[str]) -> dict:
    """Sentence-level diff of one chapter's script: ``added``, ``removed``, ``changed`` (old, new) and the count that stayed.
    Sentences are aligned by a longest common subsequence; between two anchors the leftovers pair up in order as rewordings."""
    na, nb = [_norm(s) for s in a_sents], [_norm(s) for s in b_sents]
    added, removed, changed, same = [], [], [], 0
    pi = pj = 0
    for i, j in lcs_align(na, nb) + [(len(na), len(nb))]:
        rem, add = a_sents[pi:i], b_sents[pj:j]
        k = min(len(rem), len(add))
        changed += [[rem[t], add[t]] for t in range(k)]
        removed += rem[k:]
        added += add[k:]
        if i < len(na):
            same += 1
        pi, pj = i + 1, j + 1
    return {"added": added, "removed": removed, "changed": changed, "same": same}


def _plan_context(conn, b_run: dict) -> Tuple[set, set, str]:
    """For a rendered run (which stores no planner notes): the focus gate and never list of the latest plan built before it."""
    if b_run["notes"]:
        return set(), set(), ""
    row = conn.execute("SELECT run_id, label, notes_json FROM runs WHERE kind='plan' AND built_at <= ? AND run_id != ? AND notes_json IS NOT NULL ORDER BY built_at DESC LIMIT 1",
                       (b_run["run"]["built_at"], b_run["run"]["run_id"])).fetchone()
    if row is None:
        return set(), set(), ""
    notes = jload(row["notes_json"], {}) or {}
    return set(notes.get("focus_out") or []), set(notes.get("never") or []), row["label"] or row["run_id"]


def _side(s: Optional[dict], pos: Optional[Tuple[int, int]]) -> Optional[dict]:
    if s is None:
        return None
    return {"clip": s["clip_id"], "chapter": s["group_id"], "ord": s["ord"], "pos": pos[0] if pos else None, "of": pos[1] if pos else None,
            "src_in": s["src_in"], "src_out": s["src_out"], "dur": s["duration"], "tl_in": s["tl_in"]}


def diff_runs(a: dict, b: dict, conn=None, state: Optional[dict] = None) -> dict:
    """The diff of two loaded runs (see the module docstring). ``conn`` and ``state`` (decisions) add the reasons that live outside the runs."""
    state = state or {"assets": {}}
    as_of = D.parse_ts(b["run"].get("built_at"))
    plan_focus, plan_never, plan_label = _plan_context(conn, b) if conn is not None else (set(), set(), "")
    a_shots, b_shots = a["shots"], b["shots"]
    pairs, removed, added = match_shots(a_shots, b_shots)
    pa, pb = _positions(a_shots), _positions(b_shots)

    chap_order: List[str] = []
    chap_meta: Dict[str, dict] = {}
    for src, key in ((a, "a"), (b, "b")):
        for c in src["chapters"]:
            if c["chapter_id"] not in chap_meta:
                chap_order.append(c["chapter_id"])
                chap_meta[c["chapter_id"]] = {"id": c["chapter_id"], "ord": c["ord"], "kind": c["kind"], "title": c["title"]}
            m = chap_meta[c["chapter_id"]]
            m[key + "_start"], m[key + "_end"] = c["tl_start"], c["tl_end"]
            if key == "b":                   # the newer run names and orders the chapter
                m["ord"], m["kind"] = c["ord"], c["kind"]
            if key == "b" or not m["title"]:
                m["title"] = c["title"] or m["title"]
    for s in a_shots + b_shots:   # a chapter with shots but no chapter row
        if s["group_id"] not in chap_meta:
            chap_order.append(s["group_id"])
            chap_meta[s["group_id"]] = {"id": s["group_id"], "ord": 99, "kind": "chapter", "title": s["group_id"]}
    chap_order.sort(key=lambda cid: ((chap_meta[cid].get("ord") if "b_start" in chap_meta[cid] else 1000 + chap_meta[cid].get("ord", 0)), cid))

    # narration per chapter
    narr = {cid: narration_diff(a["sentences"].get(cid, []), b["sentences"].get(cid, [])) for cid in chap_order}
    removed_sent = {_norm(s) for n in narr.values() for s in n["removed"] + [x[0] for x in n["changed"]]}
    added_sent = {_norm(s) for n in narr.values() for s in n["added"] + [x[1] for x in n["changed"]]}
    ctx = {"state": state, "as_of": as_of, "plan_focus_out": plan_focus, "plan_never": plan_never, "plan_label": plan_label,
           "removed_sentences": removed_sent, "added_sentences": added_sent}

    # moves: chapter changes, and order changes by longest common subsequence inside each chapter
    moved_order: Dict[int, bool] = {}
    per_chapter: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for i, j, _ in pairs:
        if a_shots[i]["group_id"] == b_shots[j]["group_id"]:
            per_chapter[a_shots[i]["group_id"]].append((i, j))
    for cid, lst in per_chapter.items():
        in_a = [p for p in sorted(lst, key=lambda p: (a_shots[p[0]]["ord"], p[0]))]
        in_b = [p for p in sorted(lst, key=lambda p: (b_shots[p[1]]["ord"], p[1]))]
        keep = lcs_keep(in_a, in_b)
        for p in lst:
            if p not in keep:
                moved_order[p[0]] = True

    changes: List[dict] = []
    counts: Dict[str, Dict[str, int]] = {cid: {k: 0 for k in KINDS + ("unchanged", "moved_out", "a_shots", "b_shots")} for cid in chap_order}
    for s in a_shots:
        counts[s["group_id"]]["a_shots"] += 1
    for s in b_shots:
        counts[s["group_id"]]["b_shots"] += 1
    n_unchanged = 0
    for i, j, disjoint in pairs:
        sa, sb = a_shots[i], b_shots[j]
        kinds: List[str] = []
        detail: List[str] = []
        reasons: List[dict] = []
        chapter_changed = sa["group_id"] != sb["group_id"]
        if chapter_changed:
            kinds.append("moved")
            detail.append(f"chapter {chap_meta[sa['group_id']]['title'] or sa['group_id']} became {chap_meta[sb['group_id']]['title'] or sb['group_id']}")
        elif moved_order.get(i):
            kinds.append("moved")
            detail.append(f"place {pa[i][0]} of {pa[i][1]} became {pb[j][0]} of {pb[j][1]}")
        if "moved" in kinds:
            reasons += _moved_reasons(sa, sb, chapter_changed, ctx)
        rt = _retrim(sa, sb)
        if rt or disjoint:
            kinds.append("retrimmed")
            detail += (["a different part of the same clip"] if disjoint else []) + rt
            reasons += _retrim_reasons(sa, sb, ctx)
        if not kinds:
            n_unchanged += 1
            counts[sb["group_id"]]["unchanged"] += 1
            continue
        for k in kinds:
            counts[sb["group_id"]][k] += 1
        if chapter_changed:
            counts[sa["group_id"]]["moved_out"] += 1
        changes.append(_change(kinds[0], kinds, sb["asset_id"], sb["media_type"], sb["group_id"], _side(sa, pa[i]), _side(sb, pb[j]), "; ".join(detail), reasons))
    for i in removed:
        s = a_shots[i]
        counts[s["group_id"]]["removed"] += 1
        changes.append(_change("removed", ["removed"], s["asset_id"], s["media_type"], s["group_id"], _side(s, pa[i]), None,
                               f"{s['duration']:.1f} s in {chap_meta[s['group_id']]['title'] or s['group_id']}", _removed_reasons(s, b, ctx)))
    for j in added:
        s = b_shots[j]
        counts[s["group_id"]]["added"] += 1
        changes.append(_change("added", ["added"], s["asset_id"], s["media_type"], s["group_id"], None, _side(s, pb[j]),
                               f"{s['duration']:.1f} s in {chap_meta[s['group_id']]['title'] or s['group_id']}", _added_reasons(s, a, ctx)))
    order = {k: n for n, k in enumerate(("added", "removed", "moved", "retrimmed"))}
    chap_pos = {cid: n for n, cid in enumerate(chap_order)}
    changes.sort(key=lambda c: (chap_pos.get(c["chapter"], 99), order[c["kind"]], (c["b"] or c["a"])["ord"]))

    chapters = []
    for cid in chap_order:
        m, c = chap_meta[cid], counts[cid]
        a_dur = (m["a_end"] - m["a_start"]) if "a_start" in m else None
        b_dur = (m["b_end"] - m["b_start"]) if "b_start" in m else None
        chapters.append({"id": cid, "title": m["title"], "kind": m["kind"], "a_start": m.get("a_start"), "a_end": m.get("a_end"), "b_start": m.get("b_start"),
                         "b_end": m.get("b_end"), "a_dur": a_dur, "b_dur": b_dur, "delta": round(b_dur - a_dur, 3) if a_dur is not None and b_dur is not None else None,
                         **c, "narration": narr[cid]})
    totals = {k: sum(1 for c in changes if k in c["kinds"]) for k in KINDS}
    totals.update(unchanged=n_unchanged, a_shots=len(a_shots), b_shots=len(b_shots),
                  runtime_delta=round((b["run"]["duration_sec"] or 0) - (a["run"]["duration_sec"] or 0), 3))
    return {"schema": SCHEMA_ID, "version": VERSION, "a": _run_info(a), "b": _run_info(b), "totals": totals, "chapters": chapters, "changes": changes}


def _run_info(r: dict) -> dict:
    run = r["run"]
    return {"id": run["run_id"], "label": run["label"] or run["run_id"], "kind": run["kind"] or "render", "duration": run["duration_sec"], "shots": run["shot_count"],
            "built_at": run["built_at"]}


def _change(kind, kinds, asset, media_type, chapter, a_side, b_side, detail, reasons) -> dict:
    seen, uniq = set(), []
    for r in reasons:       # one line per distinct text
        if r["text"] not in seen:
            seen.add(r["text"])
            uniq.append(r)
    if not uniq:
        uniq = [{"source": "none", "code": "none", "text": NO_REASON}]
    return {"kind": kind, "kinds": kinds, "asset": asset, "type": media_type, "chapter": chapter, "a": a_side, "b": b_side, "detail": detail,
            "reasons": uniq, "why": "; ".join(r["text"] for r in uniq)}


def compare_runs(conn, a_id: str, b_id: str) -> dict:
    """Diff run ``a_id`` (older) against ``b_id`` (newer) with the reasons the database holds."""
    return diff_runs(load_run(conn, a_id), load_run(conn, b_id), conn=conn, state=D.load_state(conn))


# -------------------------------------------------------------------------- text

def _t(sec: Optional[float]) -> str:
    return "-" if sec is None else f"{int(sec // 60)}:{sec % 60:04.1f}"


def render_text(diff: dict, limit: Optional[int] = None) -> str:
    """The comparison as plain text: header, per-chapter table, then every change with its reason."""
    a, b, t = diff["a"], diff["b"], diff["totals"]
    lines = [f"{a['label']} ({a['kind']}, {_t(a['duration'])}, {t['a_shots']} shots)  ->  {b['label']} ({b['kind']}, {_t(b['duration'])}, {t['b_shots']} shots)",
             f"{t['added']} added, {t['removed']} removed, {t['moved']} moved, {t['retrimmed']} retrimmed, {t['unchanged']} unchanged; runtime {t['runtime_delta']:+.1f} s", "",
             f"{'chapter':34} {'A':>7} {'B':>7} {'delta':>7}  {'add':>4} {'rem':>4} {'mov':>4} {'trim':>4} {'same':>4}"]
    for c in diff["chapters"]:
        lines.append(f"{(c['title'] or c['id'])[:34]:34} {_t(c['a_dur']):>7} {_t(c['b_dur']):>7} {('%+.1f' % c['delta']) if c['delta'] is not None else '-':>7}  "
                     f"{c['added']:>4} {c['removed']:>4} {c['moved']:>4} {c['retrimmed']:>4} {c['unchanged']:>4}")
    ns = [(c, c["narration"]) for c in diff["chapters"] if c["narration"]["added"] or c["narration"]["removed"] or c["narration"]["changed"]]
    if ns:
        lines += ["", "narration changes:"]
        for c, n in ns:
            lines.append(f"  {c['title'] or c['id']}: {len(n['added'])} added, {len(n['removed'])} removed, {len(n['changed'])} reworded, {n['same']} unchanged")
    lines += ["", "changes:"]
    shown = diff["changes"] if limit is None else diff["changes"][:limit]
    cur = None
    titles = {c["id"]: c["title"] or c["id"] for c in diff["chapters"]}
    for ch in shown:
        if ch["chapter"] != cur:
            cur = ch["chapter"]
            lines.append(f" {titles.get(cur, cur)}")
        lines.append(f"  {'+'.join(ch['kinds']):<18} {ch['asset']}  {ch['detail']}")
        lines.append(f"    why: {ch['why']}")
    if limit is not None and len(diff["changes"]) > limit:
        lines.append(f"  ... {len(diff['changes']) - limit} more (use --json for all)")
    return "\n".join(lines)
