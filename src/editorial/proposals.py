"""Proposed edits: the owner's notes turned into decisions they accept or reject in the review page.

    movie-maker review notes     --project P              # the context bundle (src/editorial/notes.py)
    movie-maker review proposals draft    --project P     # the built-in rules write review/proposals.json
    movie-maker review proposals validate --project P     # check a proposals file (the agent runs this before handing it over)

``review/proposals.json`` (schema ``movie-maker.review-proposals``, version 1)::

    {"schema": "movie-maker.review-proposals", "version": 1, "project": "NAME", "run_id": "...", "generated_at": "ISO",
     "author": "built-in rules" | "agent",
     "proposals": [{"id": "p_3fa9c1d2e0", "notes": ["c:shot:clip_IMG_1133.MOV"], "kind": "trim",
                    "payload": {"assets": {"IMG_1133.MOV": {"slice": [1.0, 2.4]}}},
                    "rationale": "One sentence.", "confidence": 0.7, "source": "rule:too_long"}],
     "needs_agent": [{"note": "c:shot:clip_X", "text": "more of Sam here", "why": "no built-in rule matches this wording"}]}

``kind`` is one of ``trim``, ``swap``, ``must``, ``never``, ``stars``, ``move``, ``chapter_length``, ``script_edit``, ``other``.
``payload`` is a fragment of a decisions.json document in that file's own format: ``assets`` (``stars``, ``must``, ``never``,
``slice``, ``group``, ``swap`` per asset id), ``order`` (``{"shots": [asset ids]}``) and ``edits`` (``{"<story.yaml path>": {"value": ...}}``),
without timestamps. The page applies it with the same code as a hand edit, so undo, save and the history all work, then records
the id's status (``accepted`` or ``rejected``) in decisions.json. An id the owner already decided is not offered again, so a
changed proposal needs a new id. ``other`` may carry an empty payload (advice the agent carries out after the owner accepts).
``needs_agent`` lists the notes the rules could not parse.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from src.editorial import decisions as D
from src.editorial import sources as SRC
from src.editorial.db import now_iso
from src.editorial.notes import PROPOSALS_FILE, UNUSABLE, ProjectData, build_bundle, load_proposal_status

SCHEMA_ID = "movie-maker.review-proposals"
VERSION = 1
KINDS = ("trim", "swap", "must", "never", "stars", "move", "chapter_length", "script_edit", "other")
ID_RE = re.compile(r"^[A-Za-z0-9_.:\-]{1,64}$")
PAYLOAD_KEYS = ("assets", "order", "edits")
MIN_TRIM_SEC = 0.2          # the page's own minimum slice
TRIM_FRACTION = 0.7         # "too long" keeps this share of the planned slice (never below the planner's minimum shot)
CHAPTER_CUT = 0.15          # "chapter too long" without a number: save this share of the chapter's shot time
RULE_PREFIX = "rule:"


# ----------------------------------------------------------------------- building blocks

def canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def proposal_id(notes: List[str], kind: str, payload: Any) -> str:
    return "p_" + hashlib.sha1(("|".join(sorted(notes)) + "|" + kind + "|" + canonical(payload)).encode("utf-8")).hexdigest()[:10]


def make_proposal(notes: List[str], kind: str, payload: dict, rationale: str, confidence: float, source: str) -> dict:
    return {"id": proposal_id(notes, kind, payload), "notes": list(notes), "kind": kind, "payload": payload, "rationale": rationale,
            "confidence": round(confidence, 2), "source": source}


def read_proposals(root: Union[str, Path]) -> Optional[dict]:
    p = Path(root) / PROPOSALS_FILE
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def write_proposals(root: Union[str, Path], doc: dict) -> Path:
    p = Path(root) / PROPOSALS_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)
    return p


# ----------------------------------------------------------------------- built-in rules

def norm(text: str) -> str:
    """Lower case, apostrophes dropped ("isn't" -> "isnt"), every other symbol a space."""
    t = (text or "").lower().replace("’", "'").replace("'", "")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9/*]+", " ", t)).strip()


TOO_LONG = re.compile(r"\b(too long|a bit long|bit long|little long|way too long|much too long|drags?|dragging|goes on|lingers?|overstays?|shorter|shorten|too slow|tighten|trim it|trim this|cut it down|cut this down|cut it short)\b")
DIFFERENT = re.compile(r"\b(use the other|show the other|try the other|the other (one|shot|take|angle|clip|photo|picture|view)|different (shot|one|take|angle|clip|photo|picture|view)|"
                       r"another (shot|take|angle|clip|photo|picture|one)|swap|replace (this|it|the))\b")
BLURRY = re.compile(r"\b(blurry|blurred|blur|out of focus|unfocused|not in focus|not sharp|fuzzy|soft focus|too soft|motion blur)\b")
KEEP = re.compile(r"\b(love (this|it|that)|must (keep|use|stay|include|have)|favou?rite|dont (cut|remove|drop|lose|delete)|do not (cut|remove|drop|lose|delete))\b")
KEEP_WORD = re.compile(r"\bkeep( (this|it|that|them))?( (\w+))?")
KEEP_SHORT = {"short", "shorter", "brief", "quick", "tight", "tighter", "trimmed", "snappy"}
STAR_NUM = re.compile(r"\b([1-5]|one|two|three|four|five) ?(stars?|/ ?5|\*)")
STAR_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
STARS_HIGH = re.compile(r"\b(amazing|stunning|gorgeous|beautiful|excellent|perfect|best shot|hero shot)\b")
STARS_LOW = re.compile(r"\b(boring|weak|meh|forgettable|dull|bland|ugly)\b")
NEGATION = re.compile(r"\b(not|isnt|wasnt|arent|dont|never|without)\b(?: \w+){0,1}$")
AMOUNT = re.compile(r"(\d+(?:\.\d+)?) ?(seconds?|secs?|minutes?|mins?)\b")


def _hit(rx: "re.Pattern[str]", t: str) -> Optional["re.Match[str]"]:
    """First match that is not negated ("not too long", "isn't blurry")."""
    for m in rx.finditer(t):
        if not NEGATION.search(t[:m.start()].rstrip()):
            return m
    return None


def _keep_hit(t: str) -> bool:
    if _hit(KEEP, t):
        return True
    for m in KEEP_WORD.finditer(t):
        if m.group(4) in KEEP_SHORT or NEGATION.search(t[:m.start()].rstrip()):
            continue
        return True
    return False


def _stars_hit(t: str, raw: str) -> Optional[Tuple[int, str]]:
    m = STAR_NUM.search(t)
    if m and not NEGATION.search(t[:m.start()].rstrip()):
        v = m.group(1)
        return int(v) if v.isdigit() else STAR_WORDS[v], f"you wrote {m.group(0).strip()}"
    m = _hit(STARS_HIGH, t)
    if m:
        return 4, f"you called it {m.group(0)}"   # praise is 4 stars: 5 stars means always use, so only an explicit "5 stars" or "must use" note proposes it
    m = _hit(STARS_LOW, t)
    if m:
        return 2, f"you called it {m.group(0)}"
    return None


def _fmt(x: float) -> str:
    return f"{x:.1f}"


def _stars_of(c: dict) -> Optional[float]:
    s = c["stars"]
    return s["human"] if s["human"] is not None else s["agent"]


def _pick_swap(note: dict, allow_unused: bool = True) -> Optional[Tuple[dict, int]]:
    """The best-rated candidate and its tier: 1 same moment or near duplicate, 2 the planner's own alternative, 3 unused in the chapter.
    Never one that is unusable or already in the cut. A candidate of the same media type wins within a tier."""
    base = ((note.get("target") or {}).get("source") or {}).get("media_type")
    best: Optional[Tuple[tuple, dict, int]] = None
    for c in note.get("candidates") or []:
        if not c["usable"] or c["in_cut"]:
            continue
        rel = set(c["relations"])
        tier = 1 if rel & {"same_moment", "near_duplicate"} else 2 if "planner_alternative" in rel else 3 if "unused_in_chapter" in rel else 0
        if tier == 0 or (tier == 3 and not allow_unused):
            continue
        st = _stars_of(c)
        key = (tier, c["media_type"] != base, -(st if st is not None else -1), -(c.get("sharpness") or 0), c["asset_id"])
        if best is None or key < best[0]:
            best = (key, c, tier)
    return (best[1], best[2]) if best else None


def _trim_for_shot(note: dict, limits: dict) -> Tuple[Optional[dict], str]:
    t = note["target"]
    src = t["source"]
    if src["media_type"] != "video":
        return None, "a photo has no trim: its length follows the narration"
    sp = src.get("speed") or 1.0
    planned = float(src["out"] or 0) - float(src["in"] or 0)
    pin = src.get("pinned_slice")
    a, b = (float(pin[0]), float(pin[1])) if pin else (float(src["in"]), float(src["out"]))
    floor = limits["min_shot_sec"] * sp
    target = max(floor, TRIM_FRACTION * planned)
    if b - a <= target + 0.05:
        return None, f"the shot is already {_fmt((b - a) / sp)} s, at or under the target of {_fmt(target / sp)} s (the minimum is {_fmt(limits['min_shot_sec'])} s)"
    start, how = best_window_start(src.get("interest"), a, b, target)
    new = [round(start, 3), round(start + target, 3)]
    cut = " (the planner's minimum)" if target <= floor + 1e-9 else ""
    return {"payload": {"assets": {t["asset_id"]: {"slice": new}}},
            "rationale": f"Shortens {t['asset_id']} from {_fmt((b - a) / sp)} s to {_fmt(target / sp)} s{cut}, keeping {how}.", "confidence": 0.7}, ""


def best_window_start(interest: Optional[list], a: float, b: float, length: float) -> Tuple[float, str]:
    """Where a ``length`` window inside ``[a, b]`` should start: the highest mean interest when the clip's interest curve is
    in the bundle (``[[t, score], ...]``), else the middle of the slice. Returns (start, how it was chosen, for the rationale)."""
    room = (b - a) - length
    if room <= 0:
        return a, "all of it"
    pts = [(float(t), float(v)) for t, v in (interest or []) if a - 1e-6 <= float(t) <= b + 1e-6]
    if len(pts) >= 3:
        best, best_mean = a, -1.0
        steps = max(1, int(room / 0.25))
        for k in range(steps + 1):
            s0 = a + room * k / steps
            inside = [v for t, v in pts if s0 - 1e-6 <= t <= s0 + length + 1e-6]
            if inside and sum(inside) / len(inside) > best_mean:
                best, best_mean = s0, sum(inside) / len(inside)
        return best, "its strongest part by the highlight analysis"
    return a + room / 2, "its middle"


def _chapter_length(note: dict, limits: dict, text: str) -> Tuple[Optional[dict], str]:
    t = note["target"]
    shots_sec = t["runtime"]["shots_seconds"] or 0.0
    m = AMOUNT.search(text)
    if m:
        want = float(m.group(1)) * (60.0 if m.group(2).startswith("min") else 1.0)
        how = f"the {_fmt(want)} s you asked for"
    else:
        want = CHAPTER_CUT * shots_sec
        how = f"{int(CHAPTER_CUT * 100)} percent of its shot time"
    assets: Dict[str, dict] = {}
    saved = 0.0
    for s in sorted((x for x in t["shots"] if x["media_type"] == "video"), key=lambda x: -(x["duration"] or 0)):
        if saved >= want:
            break
        sp = s.get("speed") or 1.0
        planned = float(s["source_out"] or 0) - float(s["source_in"] or 0)
        target = max(limits["min_shot_sec"] * sp, TRIM_FRACTION * planned)
        if planned - target < 0.5 or s["asset_id"] in assets:
            continue
        a = float(s["source_in"])
        start, _ = best_window_start(s.get("interest"), a, a + planned, target)
        assets[s["asset_id"]] = {"slice": [round(start, 3), round(start + target, 3)]}
        saved += (planned - target) / sp
    if not assets:
        return None, "no video shot in this chapter can be shortened without going under the planner's minimum"
    short = "" if saved >= want - 1e-6 else f" ({_fmt(want - saved)} s short of that)"
    return {"payload": {"assets": assets},
            "rationale": f"Shortens {len(assets)} long video shot{'s' if len(assets) != 1 else ''} in {t['title'] or t['id']} by {_fmt(saved)} s in total, aiming at {how}{short}.",
            "confidence": 0.5}, ""


def draft_proposals(bundle: dict) -> Tuple[List[dict], List[dict]]:
    """(proposals, needs_agent) from the built-in rules, using only the bundle (what the agent sees too)."""
    limits = bundle["limits"]
    out: List[dict] = []
    needs: List[dict] = []

    def ask(n: dict, why: str) -> None:
        needs.append({"note": n["id"], "text": n["text"], "why": why})

    for n in bundle["notes"]:
        t = norm(n["text"])
        tgt = n.get("target")
        kind = n["kind"]
        if n.get("stale"):
            ask(n, n.get("stale_reason") or "not attached to anything in the current run")
            continue
        made: List[dict] = []
        why: List[str] = []
        ids = [n["id"]]
        if kind == "film":
            if _hit(TOO_LONG, t):
                why.append("film-level length needs a choice of what to cut: propose a chapter_length per chapter")
        elif kind == "chapter":
            if _hit(TOO_LONG, t):
                r, w = _chapter_length(n, limits, t)
                if r:
                    made.append(make_proposal(ids, "chapter_length", r["payload"], r["rationale"], r["confidence"], RULE_PREFIX + "chapter_too_long"))
                else:
                    why.append(w)
        elif kind in ("shot", "asset"):
            asset = tgt["asset_id"]
            in_cut = bool(tgt.get("clip_id"))
            blurry, keep, diff, long_ = _hit(BLURRY, t), _keep_hit(t), _hit(DIFFERENT, t), _hit(TOO_LONG, t)
            stars = _stars_hit(t, n["text"])
            if keep and (blurry or diff):
                why.append("the note both keeps the shot and asks to drop or replace it")
                blurry = diff = None
                keep = False
            if blurry:
                made.append(make_proposal(ids, "never", {"assets": {asset: {"never": True}}}, f"Never uses {asset}: you called it {blurry.group(0)}.", 0.75, RULE_PREFIX + "blurry"))
                pick = _pick_swap(n, allow_unused=False) if in_cut else None
                if pick:
                    c, tier = pick
                    made.append(make_proposal(ids, "swap", {"assets": {asset: {"swap": c["asset_id"]}}}, _swap_text(asset, c, n, f"you called it {blurry.group(0)}"), 0.7 if tier == 1 else 0.55, RULE_PREFIX + "blurry"))
                elif in_cut:
                    why.append("blurry: no same-moment alternative in the library to put in its place (the never-use proposal still stands)")
            if diff and long_:
                why.append("also says the shot is too long: left until the replacement is chosen")
            if diff and not blurry:
                pick = _pick_swap(n) if in_cut else None
                if pick:
                    c, tier = pick
                    mine, theirs = _stars_of({"stars": {"human": (tgt.get("ratings") or {}).get("human_stars"), "agent": (tgt.get("ratings") or {}).get("agent_stars")}}), _stars_of(c)
                    conf = {1: 0.75, 2: 0.6, 3: 0.35}[tier] - (0.15 if (theirs is not None and mine is not None and theirs < mine) else 0.0)
                    made.append(make_proposal(ids, "swap", {"assets": {asset: {"swap": c["asset_id"]}}}, _swap_text(asset, c, n, "you asked for a different shot"), conf, RULE_PREFIX + "different_shot"))
                else:
                    why.append("asks for a different shot, but the library has no usable alternative of this moment or chapter" if in_cut else "asks for a different shot of a file that is not in the cut")
            if long_ and not blurry and not diff:
                if in_cut:
                    r, w = _trim_for_shot(n, limits)
                    if r:
                        made.append(make_proposal(ids, "trim", r["payload"], r["rationale"], r["confidence"], RULE_PREFIX + "too_long"))
                    else:
                        why.append(w)
                else:
                    why.append("too long, but the file is not in the cut")
            if keep:
                made.append(make_proposal(ids, "must", {"assets": {asset: {"must": True, "never": False}}}, f"Marks {asset} must use: your note keeps it.", 0.8, RULE_PREFIX + "keep"))
            if stars and not blurry:
                made.append(make_proposal(ids, "stars", {"assets": {asset: {"stars": stars[0]}}}, f"Rates {asset} {stars[0]} star{'s' if stars[0] != 1 else ''}: {stars[1]}.",
                                          0.8 if "stars" in stars[1] or "/" in stars[1] else 0.5, RULE_PREFIX + "stars"))
        if made:
            out.extend(made)
            for w in why:       # a partly handled note still tells the agent what is left
                ask(n, w)
        else:
            ask(n, why[0] if why else "no built-in rule matches this wording")
    return out, needs


def _swap_text(asset: str, c: dict, n: dict, because: str) -> str:
    rel = "the same moment" if set(c["relations"]) & {"same_moment", "near_duplicate"} else "the planner's alternatives" if "planner_alternative" in c["relations"] else "unused footage of the chapter"
    st = _stars_of(c)
    near = f", {int(c['seconds_apart'])} s apart" if c.get("seconds_apart") is not None and "same_moment" in c["relations"] else ""
    return f"Uses {c['asset_id']} instead of {asset} ({because}): it is from {rel}{near}" + (f" and rated {st:.1f} stars." if st is not None else ".")


def draft_file(root: Union[str, Path], d: Optional[ProjectData] = None) -> Tuple[dict, dict]:
    """Build proposals.json content from the built-in rules, keeping any proposal the agent wrote. Returns (doc, bundle)."""
    d = d or ProjectData(root)
    bundle = build_bundle(d.root, d)
    rules, needs = draft_proposals(bundle)
    old = None
    try:
        old = read_proposals(d.root)
    except ValueError:
        pass
    keep = [p for p in (old or {}).get("proposals", []) if isinstance(p, dict) and not str(p.get("source", "")).startswith(RULE_PREFIX)]
    answered = {n for p in keep for n in p.get("notes", [])}
    doc = {"schema": SCHEMA_ID, "version": VERSION, "project": d.root.name, "run_id": d.run_id, "generated_at": now_iso(),
           "author": "built-in rules" + (" and agent" if keep else ""), "proposals": keep + rules,
           "needs_agent": [x for x in needs if x["note"] not in answered]}
    return doc, bundle


# ----------------------------------------------------------------------- validation

@dataclass
class Report:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def text(self, n: int = 0) -> str:
        lines = [f"error: {e}" for e in self.errors] + [f"warning: {w}" for w in self.warnings]
        lines.append(f"{n} proposal(s): " + ("valid" if self.ok else f"{len(self.errors)} error(s)") + (f", {len(self.warnings)} warning(s)" if self.warnings else ""))
        return "\n".join(lines)


def _payload_shape(kind: str, payload: dict, err) -> None:
    if not isinstance(payload, dict):
        err("payload must be an object")
        return
    extra = set(payload) - set(PAYLOAD_KEYS)
    if extra:
        err(f"payload has unknown key(s) {sorted(extra)}; use assets, order, edits")
    assets = payload.get("assets") or {}
    if not isinstance(assets, dict):
        err("payload.assets must be an object")
        return
    for aid, rec in assets.items():
        if not isinstance(rec, dict):
            err(f"payload.assets.{aid} must be an object")
            continue
        bad = set(rec) - set(D.ASSET_FIELDS)
        if bad:
            err(f"{aid}: unknown field(s) {sorted(bad)} (no timestamps: the page adds them)")
        for f in ("must", "never"):
            if f in rec and not isinstance(rec[f], bool):
                err(f"{aid}: {f} must be true or false")
        if "group" in rec and rec["group"] is not None and not isinstance(rec["group"], str):
            err(f"{aid}: group must be a chapter id or null")
    if kind == "other":
        for aid, rec in assets.items():
            if "stars" in rec and (rec.get("must") or rec.get("never")):
                err(f"{aid}: stars cannot go with must or never in one proposal, because 1 star is never use and 5 stars is must use (accepting a stars proposal sets that flag itself): "
                    "propose the stars alone, or must or never alone")
        return
    if not (assets or payload.get("order") or payload.get("edits")):
        err(f"a {kind} proposal needs a payload")
        return
    want = {"trim": ("slice",), "swap": ("swap",), "must": ("must",), "never": ("never",), "stars": ("stars",), "move": ("group",), "chapter_length": ("slice",)}.get(kind)
    if kind in ("script_edit",):
        if assets or payload.get("order"):
            err("a script_edit proposal changes edits only")
        if not payload.get("edits"):
            err("a script_edit proposal needs payload.edits")
    elif want:
        for aid, rec in assets.items():
            if not any(k in rec for k in want):
                err(f"{aid}: a {kind} proposal sets {want[0]}")
            extra_f = set(rec) - set(want) - ({"never"} if kind == "must" else {"must"} if kind == "never" else set())
            if extra_f:
                err(f"{aid}: a {kind} proposal sets only {want[0]}, not {sorted(extra_f)}")
        if kind in ("trim", "swap", "must", "never", "stars", "move") and not assets:
            err(f"a {kind} proposal needs payload.assets")
        if kind == "trim" and (payload.get("order") or payload.get("edits")):
            err("a trim proposal changes slices only")
        if kind == "chapter_length" and payload.get("order"):
            err("a chapter_length proposal changes slices or the script, not the order")
    if kind == "move" and payload.get("order") is not None and not (isinstance(payload["order"], dict) and isinstance(payload["order"].get("shots"), list)):
        err("payload.order must be {\"shots\": [asset ids]}")


def validate_proposals(doc: Any, d: ProjectData, decided: Optional[Dict[str, dict]] = None) -> Report:
    """Check a proposals document against the schema and against the project (assets exist, trims inside the source, swaps to library assets)."""
    rep = Report()
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA_ID:
        rep.errors.append(f"not a proposals file (schema must be {SCHEMA_ID!r})")
        return rep
    if not isinstance(doc.get("version"), int) or doc["version"] < 1:
        rep.errors.append("missing proposals version")
        return rep
    if doc["version"] > VERSION:
        rep.errors.append(f"proposals file is version {doc['version']}, this movie-maker understands up to {VERSION}")
        return rep
    props = doc.get("proposals")
    if not isinstance(props, list):
        rep.errors.append("proposals must be a list")
        return rep
    if d.run is None:
        rep.errors.append("the project has no run in its database: run `movie-maker review build` first")
        return rep
    if doc.get("project") and doc["project"] != d.root.name:
        rep.warnings.append(f"the file is for project {doc['project']!r}, this is {d.root.name!r}")
    if doc.get("run_id") and doc["run_id"] != d.run_id:
        rep.warnings.append(f"made against run {doc['run_id']}, the current run is {d.run_id}: shots and chapters are checked against the current one")
    notes = {c.id: c for c in d.ov.comments(include_deleted=True)}
    live = {c.id for c in d.ov.comments()}
    decided = decided or {}
    seen: set = set()
    setters: Dict[Tuple[str, str], List[Tuple[str, Any]]] = {}
    for i, p in enumerate(props):
        pid = p.get("id") if isinstance(p, dict) else None
        tag = pid if isinstance(pid, str) and pid else f"proposal #{i + 1}"

        def err(m: str, tag=tag) -> None:
            rep.errors.append(f"{tag}: {m}")

        def warn(m: str, tag=tag) -> None:
            rep.warnings.append(f"{tag}: {m}")
        if not isinstance(p, dict):
            rep.errors.append(f"{tag}: must be an object")
            continue
        if not isinstance(pid, str) or not ID_RE.match(pid):
            err("id must be 1 to 64 letters, digits or _ . : -")
        elif pid in seen:
            err("duplicate id")
        seen.add(pid)
        if pid in decided and decided[pid].get("status") in ("accepted", "rejected"):
            warn(f"already {decided[pid]['status']} on the page, so it will not be offered again; a changed proposal needs a new id")
        ns = p.get("notes")
        if not isinstance(ns, list) or not ns or not all(isinstance(x, str) for x in ns):
            err("notes must list the id(s) of the note(s) it answers")
        else:
            for x in ns:
                if x not in notes:
                    err(f"answers note {x!r}, which does not exist")
                elif x not in live:
                    warn(f"answers note {x!r}, which was deleted")
        kind = p.get("kind")
        if kind not in KINDS:
            err(f"kind must be one of {', '.join(KINDS)}")
            continue
        c = p.get("confidence")
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not 0 <= c <= 1:
            err("confidence must be a number from 0 to 1")
        r = p.get("rationale")
        if not isinstance(r, str) or not r.strip():
            err("rationale must be one sentence")
        elif len(r) > 240 or "\n" in r:
            warn("rationale should be one short sentence")
        payload = p.get("payload", {})
        n_err = len(rep.errors)
        _payload_shape(kind, payload, err)
        if len(rep.errors) > n_err:
            continue
        doc2 = {"schema": D.SCHEMA_ID, "version": D.VERSION, "assets": payload.get("assets") or {}, "edits": payload.get("edits") or {}, "order": payload.get("order")}
        try:
            D.validate_doc(doc2)
        except D.DecisionsError as e:
            err(str(e))
            continue
        _check_project(kind, payload, d, err, warn)
        for aid, rec in (payload.get("assets") or {}).items():
            for f, v in rec.items():
                setters.setdefault((aid, f), []).append((tag, v))
    for (aid, f), lst in setters.items():
        if len({canonical(v) for _, v in lst}) > 1:
            rep.warnings.append(f"{aid} {f} is set differently by {', '.join(t for t, _ in lst)}: accepting more than one makes the last one win")
    for i, x in enumerate(doc.get("needs_agent") or []):
        if not isinstance(x, dict) or "note" not in x:
            rep.errors.append(f"needs_agent #{i + 1}: must be an object with a note id")
    return rep


def _check_project(kind: str, payload: dict, d: ProjectData, err, warn) -> None:
    for aid, rec in (payload.get("assets") or {}).items():
        a = d.assets.get(aid)
        if a is None:
            err(f"asset {aid!r} is not in the project")
            continue
        shot = d.by_asset.get(aid)
        if shot is None and kind != "other":
            warn(f"{aid} is not in the current cut")
        if rec.get("slice") is not None:
            lo, hi = rec["slice"]
            if a.get("media_type") != "video":
                err(f"{aid} is a photo: it has no slice to trim")
            else:
                dur = a.get("duration_sec") or 0.0
                if lo < 0:
                    err(f"{aid}: slice starts before 0")
                elif dur > 0 and hi > dur + 0.05:
                    err(f"{aid}: slice {lo:g} to {hi:g} s is outside the source, which is {dur:g} s long")
                elif hi - lo < MIN_TRIM_SEC - 1e-9:
                    err(f"{aid}: slice {lo:g} to {hi:g} s is shorter than {MIN_TRIM_SEC} s")
                else:
                    sp = d.speed(shot) if shot else 1.0
                    if (hi - lo) / sp < d.limits["min_shot_sec"] - 1e-6:
                        warn(f"{aid}: the trimmed shot lasts {(hi - lo) / sp:.1f} s, under the planner's minimum of {d.limits['min_shot_sec']} s")
                    if shot and tuple(round(x, 2) for x in d.effective_slice(shot)) == (round(lo, 2), round(hi, 2)):
                        warn(f"{aid}: the slice is the one already in use")
        sw = rec.get("swap")
        if sw:
            t = d.assets.get(sw)
            if t is None:
                err(f"swap target {sw!r} is not in the project")
            elif sw not in d.library:
                err(f"swap target {sw!r} is not in the library of run {d.run_id}")
            else:
                st = d.status(sw)
                if st in UNUSABLE:
                    err(f"swap target {sw} cannot be used: {UNUSABLE[st]}")
                elif d.ov.never(sw):
                    err(f"swap target {sw} cannot be used: you marked it never use")
                elif st == "in_cut":
                    warn(f"swap target {sw} is already in the cut: the swap moves it to this shot")
        if rec.get("group") is not None and rec["group"] not in d.chapters:
            err(f"group {rec['group']!r} is not a chapter of run {d.run_id} (chapters: {', '.join(d.chapters)})")
        if rec.get("stars") is not None and rec["stars"] == d.rating(aid):
            warn(f"{aid} already has {rec['stars']} stars")
    order = payload.get("order")
    if order:
        bad = [x for x in order["shots"] if x not in d.assets]
        if bad:
            err(f"order lists assets that are not in the project: {', '.join(map(str, bad[:5]))}")
        elif set(order["shots"]) != d.cut_assets:
            warn("order is not the same set of assets as the current cut")
    for path, e in (payload.get("edits") or {}).items():
        if not SRC.allowed(path):
            err(f"edit path {path!r} is not editable")
            continue
        why = SRC.check_value(path, e.get("value"))
        if why:
            err(f"{path}: {why}")
        parts = [x for x in path.split("/") if x]
        if parts and parts[0] == "chapters" and len(parts) > 1 and parts[1] not in d.chapters:
            err(f"{path}: no chapter {parts[1]!r} in run {d.run_id}")


def validate_file(root: Union[str, Path], file: Optional[Union[str, Path]] = None) -> Tuple[Report, int]:
    """Validate ``review/proposals.json`` (or ``file``) against the project. Returns (report, number of proposals)."""
    d = ProjectData(root)
    path = Path(file) if file else d.root / PROPOSALS_FILE
    rep = Report()
    if not path.exists():
        rep.errors.append(f"no proposals file at {path}")
        return rep, 0
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        rep.errors.append(f"{path.name} is not valid JSON: {e}")
        return rep, 0
    rep = validate_proposals(doc, d, load_proposal_status(d.root))
    return rep, len(doc.get("proposals") or []) if isinstance(doc, dict) else 0
