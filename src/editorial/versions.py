"""Version names for the runs of the edit database, and which of them the owner should look at.

A *run* is one storyboard in the database: a rendered film (it has a render JSON and, normally, a master file) or a
plan (a storyboard nothing was rendered from). The page shows them as versions: ``v6 film``, ``v6.1 plan``.

The naming rule, in one place (the review page only displays what this module works out):

* The **version** comes from the output stem, which is how every cut is named. ``..._v6`` is ``v6``, ``..._v6_1`` is
  ``v6.1`` (the planner's lineage rule uses the same stem: a plan is ``<stem>_plan``, so a trailing ``_plan`` is not
  part of the version). A round tag after the version (``_r10``, ``_voiced``, ``_review``) is kept as a word:
  ``v6 r10``.
* A label can make the version more specific, and only in one case: the whole label is a version name (``v5.1``,
  ``v5.1 film``) whose major number equals the stem's and which adds a minor to a stem that has none. That is how a
  film whose stem is ``..._v5`` becomes ``v5.1``: the label (set with ``review runs --rename``) says so. A label that
  merely mentions a version in prose ("keep the v5 ending") never changes it, and a version name for another major
  (``v5`` on a ``_v6`` stem) is ignored. Nothing else is guessed, so a run that only says ``v5`` is ``v5``.
* A **lineage** is a cut: the stem without its version and round tag, and without the project id ("directors_cut",
  "short"). Runs of different lineages are different films and are never ranked against each other. A lineage with
  no film of its own whose stem is just the project id (a bare ``<project>_v6_plan``) is a plan of the main cut: the
  one the project's ``output_filename`` names (the database's current lineage only when there is no manifest).
* The **name** is the version plus a plain word: ``film`` for a rendered run, ``plan`` for an unrendered one.
  A stored label the program made up (the film's title, anything with ``(iterate ...)`` in it) or that is only a version
  name ("v6 render") is replaced by that name. A label somebody wrote in prose is shown as written.

Within one lineage, which runs are *superseded* (shown under "older" in the page): a plan is superseded when

* its version has been rendered since (a film of the same version made at or after it),
* a newer plan of the same or a later version exists, or
* it is for an older version than the newest film.

The **current film** is the newest rendered version (the highest, then the latest made) that still exists as a file;
the **latest plan** is the newest plan that is not superseded. The page opens on the latest plan when it is newer than
the current film, since that is the cut waiting for a review, and otherwise on the current film. With several
lineages it looks only at the lineage of the database's current run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

FILM, PLAN = "film", "plan"

_STEM_VER = re.compile(r"(?:^|_)v(?P<major>\d+)(?:[_.](?P<minor>\d+))?(?:_(?P<tag>r\d+|voiced|review))?$", re.I)
_WHOLE_VER = re.compile(r"^\s*v(?P<major>\d+)(?:\.(?P<minor>\d+))?(?:\s+(?:film|plan|render))?\s*$", re.I)   # the whole label is a version name
_ITERATE = re.compile(r"\(iterate\b", re.I)


@dataclass(frozen=True)
class Version:
    major: int
    minor: int = 0
    tag: str = ""

    @property
    def key(self) -> Tuple[int, int]:
        return (self.major, self.minor)

    @property
    def text(self) -> str:
        return f"v{self.major}" + (f".{self.minor}" if self.minor else "") + (f" {self.tag}" if self.tag else "")


def stem_of(run_id: str) -> str:
    """The output stem a run id is built from: the id without a trailing ``_plan`` (the plan of a stem is ``<stem>_plan``)."""
    s = re.sub(r"\.storyboard$", "", run_id or "")
    return re.sub(r"_plan$", "", s)


def parse_stem(run_id: str) -> Optional[Version]:
    m = _STEM_VER.search(stem_of(run_id))
    if not m:
        return None
    return Version(int(m["major"]), int(m["minor"] or 0), (m["tag"] or "").lower())


def is_version_label(label: Optional[str]) -> bool:
    """The whole label is a version name ("v6", "v5.1 film", the old "v6 render"), so the program can word it itself."""
    return bool(_WHOLE_VER.match(label or ""))


def run_version(run_id: str, label: Optional[str] = None) -> Optional[Version]:
    """The stem's version. A label overrides it only when the whole label is a version name with the stem's major number
    that adds a minor to a stem without one (v5 -> v5.1). Prose that mentions a version changes nothing."""
    st, m = parse_stem(run_id), _WHOLE_VER.match(label or "")
    if st is None or m is None or not int(m["minor"] or 0) or int(m["major"]) != st.major or st.minor:
        return st
    return Version(st.major, int(m["minor"]), st.tag)


def ignored_version_reason(run_id: str, label: Optional[str]) -> Optional[str]:
    """When the label is a whole version name that does not set the run's version, why the stem's version wins (else None)."""
    m = _WHOLE_VER.match(label or "")
    if m is None:
        return None
    st = parse_stem(run_id)
    shown = f"v{int(m['major'])}" + (f".{int(m['minor'])}" if m["minor"] else "")
    if st is None:
        return f"the run id has no version, so the label {shown} does not set one"
    if int(m["major"]) != st.major:
        return f"the run id says {st.text}: a label cannot change the major number, so the version stays {st.text}"
    if m["minor"] and int(m["minor"]) and st.minor and int(m["minor"]) != st.minor:
        return f"the run id already says {st.text}: a label can only add a minor to a stem that has none, so the version stays {st.text}"
    return None


def kind_word(kind: Optional[str]) -> str:
    return PLAN if kind == "plan" else FILM


def default_label(run_id: str, kind: Optional[str], title: Optional[str] = None) -> str:
    """The clean label stored when a run is built: ``v6 film``, ``v6.1 plan``; without a version in the stem, ``<title> film``."""
    v = parse_stem(run_id)
    return f"{v.text if v else (title or stem_of(run_id))} {kind_word(kind)}"


def is_auto_label(label: Optional[str], title: Optional[str] = None) -> bool:
    """A label the program made up: empty, the film's title, or an iterate run's (which carries its timestamp)."""
    lab = (label or "").strip()
    if not lab or _ITERATE.search(lab):
        return True
    if title:
        t = title.strip().lower()
        return lab.lower() in (t, f"{t} plan", f"{t} film", f"{t} render")
    return False


def display_name(run_id: str, kind: Optional[str], label: Optional[str], title: Optional[str] = None) -> str:
    """What the page, the compare tab and `review runs` call the run. A label somebody wrote in prose is shown as written."""
    if is_auto_label(label, title) or is_version_label(label):
        v = run_version(run_id, label)
        return f"{v.text if v else (title or stem_of(run_id))} {kind_word(kind)}"
    return label.strip()


def project_title(conn) -> Optional[str]:
    """The film's title from the story.yaml next to the database (a label equal to it was made up by the program)."""
    try:
        file = next(r["file"] for r in conn.execute("PRAGMA database_list") if r["name"] == "main")
        from src.core.manifest import ProjectManifest
        return ProjectManifest.load(Path(file).parent).title
    except Exception:
        return None


# ------------------------------------------------------------------ classification

def _when(s: Optional[str]) -> float:
    try:
        d = datetime.fromisoformat(s) if s else None
    except ValueError:
        d = None
    if d is None:
        return 0.0
    return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp()


def _file_exists(output_path: Optional[str]) -> bool:
    if not output_path:
        return False
    p = Path(output_path)
    if not p.is_absolute():
        from src.core.config import WORKSPACE_ROOT
        p = WORKSPACE_ROOT / p
    return p.exists()


def lineage_key(run_id: str, project_id: Optional[str] = None) -> str:
    """The cut a run belongs to: its stem without the version, the round tag and the project id (empty for a bare ``<project>_v6``)."""
    s = _STEM_VER.sub("", stem_of(run_id), count=1)
    if project_id and (s == project_id or s.startswith(project_id + "_")):
        s = s[len(project_id):].lstrip("_")
    return s


def lineage_label(key: str) -> str:
    return key.replace("_", " ") if key else "main"


def project_ident(conn) -> Optional[str]:
    """The project id (the folder name) of the database's project."""
    try:
        return Path(next(r["file"] for r in conn.execute("PRAGMA database_list") if r["name"] == "main")).parent.name or None
    except Exception:
        return None


def project_main_stem(conn) -> Optional[str]:
    """The output stem the project's story.yaml names (its main cut), or None without a readable manifest."""
    try:
        file = next(r["file"] for r in conn.execute("PRAGMA database_list") if r["name"] == "main")
        from src.core.manifest import ProjectManifest
        return Path(ProjectManifest.load(Path(file).parent).output_filename).stem
    except Exception:
        return None


def classify(runs: Sequence[dict], title: Optional[str] = None, exists: Callable[[Optional[str]], bool] = _file_exists,
             project_id: Optional[str] = None, main_stem: Optional[str] = None) -> List[dict]:
    """Version facts for every run, in the order given. ``runs`` are rows of the ``runs`` table (dicts); each result keeps
    ``run_id`` and adds: ``version`` (text), ``name``, ``group`` (film or plan), ``file`` (a film whose master exists),
    ``order`` (created time), ``lineage`` (the cut's name), ``superseded`` (a plan: bool) with ``superseded_why``,
    ``current_film``, ``latest_plan`` (each decided within the run's lineage), ``db_current``."""
    out: List[dict] = []
    for r in runs:
        v = run_version(r["run_id"], r.get("label"))
        kind = PLAN if r.get("kind") == "plan" else FILM
        out.append({"run_id": r["run_id"], "kind": kind, "version": v.text if v else "", "key": v.key if v else (0, 0),
                    "name": display_name(r["run_id"], r.get("kind"), r.get("label"), title), "group": kind,
                    "file": kind == FILM and exists(r.get("output_path")), "order": _when(r.get("created_at") or r.get("built_at")),
                    "built": _when(r.get("built_at")), "duration": r.get("duration_sec"), "created_at": r.get("created_at"),
                    "lineage_key": lineage_key(r["run_id"], project_id), "db_current": bool(r.get("is_current")),
                    "superseded": False, "superseded_why": "", "current_film": False, "latest_plan": False})
    # a bare <project>_vN plan with no film of its own is a plan of the main cut (the manifest's output stem), so its folding
    # does not depend on which run happens to be the database's current one; without a manifest, of the current run's cut
    main = lineage_key(main_stem, project_id) if main_stem else None
    if main is None or main not in {c["lineage_key"] for c in out}:     # no manifest, or none of its cut is in the database
        cur_run = next((c for c in out if c["db_current"]), None)
        main = cur_run["lineage_key"] if cur_run is not None else None
    has_film = {c["lineage_key"] for c in out if c["kind"] == FILM}
    for c in out:
        if project_id and c["lineage_key"] == "" and "" not in has_film and main:
            c["lineage_key"] = main
    for c in out:
        c["lineage"] = lineage_label(c["lineage_key"])
    for key in {c["lineage_key"] for c in out}:
        _rank([c for c in out if c["lineage_key"] == key])
    return out


def _rank(out: List[dict]) -> None:
    """Current film, latest plan and superseded plans within the runs of one lineage."""
    films = [c for c in out if c["kind"] == FILM]
    on_disk = [c for c in films if c["file"]] or films
    cur = max(on_disk, key=lambda c: (c["key"], c["order"], c["built"])) if on_disk else None
    if cur:
        cur["current_film"] = True
    top = max((c["key"] for c in films), default=None)
    for p in (c for c in out if c["kind"] == PLAN):
        why = ""
        done = next((f for f in films if f["key"] == p["key"] and f["order"] >= p["order"]), None)
        newer = next((q for q in out if q["kind"] == PLAN and q is not p and q["key"] >= p["key"]
                      and (q["order"], q["built"], q["run_id"]) > (p["order"], p["built"], p["run_id"])), None)
        if done:
            why = f"{done['name']} was rendered after it"
        elif newer:
            why = f"a newer plan exists: {newer['name']}"
        elif top is not None and p["key"] < top:
            why = "it is for an older version than the newest film"
        p["superseded"], p["superseded_why"] = bool(why), why
    live = [c for c in out if c["kind"] == PLAN and not c["superseded"]]
    if live:
        max(live, key=lambda c: (c["order"], c["built"], c["run_id"]))["latest_plan"] = True


def default_view(classified: Sequence[dict]) -> Optional[Dict[str, str]]:
    """The run the page opens on and why: in the lineage of the database's current run (else the last run built), the latest
    plan when it is newer than the current film, else the current film."""
    if not classified:
        return None
    anchor = next((c for c in classified if c["db_current"]), None) or max(classified, key=lambda c: (c["built"], c["order"]))
    own = [c for c in classified if c["lineage_key"] == anchor["lineage_key"]]
    cur = next((c for c in own if c["current_film"]), None)
    plan = next((c for c in own if c["latest_plan"]), None)
    of = "" if len({c["lineage_key"] for c in classified}) < 2 else f" of the {anchor['lineage']} cut"
    if plan and (cur is None or (plan["order"], plan["built"]) > (cur["order"], cur["built"])):
        if cur is None:
            return {"run": plan["run_id"], "why": f"Opened on the {plan['name']}{of}: nothing has been rendered yet."}
        return {"run": plan["run_id"], "why": f"Opened on the {plan['name']}{of} because it is newer than the {cur['name']}, the film you can watch. That is the cut to review."}
    if cur:
        return {"run": cur["run_id"], "why": f"Opened on the {cur['name']}{of}, the newest film" + (". There is no newer plan." if not plan else ", which is newer than the latest plan.")}
    return {"run": anchor["run_id"], "why": "Opened on the last run built."}


def previous_film(classified: Sequence[dict], run_id: str) -> Optional[dict]:
    """The nearest film of the same lineage made before ``run_id``, for the one-line summary."""
    me = next((c for c in classified if c["run_id"] == run_id), None)
    if me is None:
        return None
    films = [c for c in classified if c["kind"] == FILM and c is not me and c["lineage_key"] == me["lineage_key"]]
    before = [c for c in films if (c["order"], c["built"]) < (me["order"], me["built"])]
    return max(before, key=lambda c: (c["order"], c["built"])) if before else None


def summarize_diff(diff: dict, against_id: str, against_name: str) -> dict:
    """The numbers of a Q4 comparison that the one-line summary shows."""
    t = diff["totals"]
    return {"against": against_id, "against_name": against_name, "added": t["added"], "removed": t["removed"], "moved": t["moved"],
            "retrimmed": t["retrimmed"], "unchanged": t["unchanged"], "runtime_delta": t["runtime_delta"], "a_shots": t["a_shots"], "b_shots": t["b_shots"]}


# ------------------------------------------------------------------ run table commands

def decision_run_refs(conn, project_root: Optional[Path] = None) -> Dict[str, List[str]]:
    """Run ids that a decision names, with where: the saved shot order in the database, and the run id and shot order in review/decisions.json."""
    import json

    from src.editorial.db import jload

    refs: Dict[str, List[str]] = {}
    for r in conn.execute("SELECT value FROM decisions WHERE target_kind='film' AND field='shot_order'"):
        v = jload(r["value"])
        if isinstance(v, dict) and v.get("run_id"):
            refs.setdefault(v["run_id"], []).append("the saved shot order (edit database)")
    if project_root is not None:
        f = Path(project_root) / "review" / "decisions.json"
        try:
            doc = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        except (OSError, ValueError):
            doc = {}
        if isinstance(doc, dict):
            if doc.get("run_id"):
                refs.setdefault(doc["run_id"], []).append("the run review/decisions.json was saved against")
            order = doc.get("order")
            if isinstance(order, dict) and order.get("run_id"):
                refs.setdefault(order["run_id"], []).append("the saved shot order (review/decisions.json)")
    return refs


def describe(conn, title: Optional[str] = None, exists: Callable[[Optional[str]], bool] = _file_exists) -> Dict[str, Any]:
    """Every run with its version facts and the stored label, plus the run the page opens on: what `review runs` prints."""
    rows = [dict(r) for r in conn.execute("SELECT * FROM runs ORDER BY created_at, built_at, run_id")]
    cl = classify(rows, title, exists, project_ident(conn), project_main_stem(conn))
    for c, r in zip(cl, rows):
        c.update(stored_label=r.get("label") or "", shots=r.get("shot_count"), built_at=r.get("built_at"))
    return {"runs": cl, "default": default_view(cl), "lineages": sorted({c["lineage"] for c in cl})}


def tidy_labels(conn, title: Optional[str] = None) -> List[Tuple[str, str, str]]:
    """Replace every label the program made up (the title, an iterate timestamp) or that is only a version name ("v6 render")
    with the clean one ("v6 film"). A label somebody wrote in prose stays, and so does a version name that is already clean
    (so "v5.1 film" on a v5 stem is kept)."""
    changed = []
    for r in conn.execute("SELECT run_id, label, kind FROM runs").fetchall():
        if is_auto_label(r["label"], title) or is_version_label(r["label"]):
            v = run_version(r["run_id"], r["label"])
            new = f"{v.text} {kind_word(r['kind'])}" if v else default_label(r["run_id"], r["kind"], title)
            if new != r["label"]:
                conn.execute("UPDATE runs SET label=? WHERE run_id=?", (new, r["run_id"]))
                changed.append((r["run_id"], r["label"] or "", new))
    return changed


class RunsError(Exception):
    pass


def resolve_exact(conn, ref: str, title: Optional[str] = None) -> str:
    """A run id from its exact id or its exact version name. No suffix or label guessing: used by --forget."""
    rows = [dict(r) for r in conn.execute("SELECT run_id, label, kind FROM runs")]
    for test in (lambda r: r["run_id"] == ref, lambda r: display_name(r["run_id"], r["kind"], r["label"], title) == ref):
        hit = [r["run_id"] for r in rows if test(r)]
        if len(hit) == 1:
            return hit[0]
        if len(hit) > 1:
            raise RunsError(f"{ref!r} names more than one run ({', '.join(hit)}): give the exact run id")
    raise RunsError(f"no run has the exact id or version name {ref!r}; the database has: {', '.join(r['run_id'] for r in rows) or 'no runs'}")


def rename_run(conn, run_id: str, label: str) -> str:
    label = " ".join((label or "").split())
    if not label:
        raise RunsError("the label is empty")
    if len(label) > 60:
        raise RunsError("the label is longer than 60 characters")
    if conn.execute("UPDATE runs SET label=? WHERE run_id=?", (label, run_id)).rowcount != 1:
        raise RunsError(f"{run_id} is no longer in the database: nothing was renamed")
    return label


def forget_run(conn, run_id: str, project_root: Optional[Path] = None) -> None:
    """Drop one run's rows from the edit database. Files are never touched. Refuses the current run and a run a decision names.
    The checks and the delete happen in one write transaction, so nothing can change between them."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = conn.execute("SELECT is_current FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise RunsError(f"unknown run {run_id!r}")
        if row["is_current"]:
            raise RunsError(f"{run_id} is the database's current run: build another run first, then forget this one")
        refs = decision_run_refs(conn, project_root).get(run_id)
        if refs:
            raise RunsError(f"{run_id} is named by a decision ({'; '.join(refs)}): it stays so the decision keeps its meaning")
        conn.execute("DELETE FROM runs WHERE run_id=?", (run_id,))   # the run's plan-derived rows go with it (foreign keys cascade)
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
