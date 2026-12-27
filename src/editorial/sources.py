"""Edits to the project's source of truth, ``projects/<name>/story.yaml``, made on the review page.

The page records edits in ``decisions.json`` as ``edits: {"<path>": {"value": ..., "ts": ISO}}``. A path is
``/``-separated: dictionary keys, with list items (chapters) addressed by their ``id``. Editable paths:

    chapters/<id>/script                         narration, with delivery markup ([pause 0.6], *emphasis*, [warm])
    chapters/<id>/card/{kicker,title,subtitle}   the chapter card
    chapters/<id>/map/{title,kicker,subtitle,pin_label}   the map card copy
    chapters/<id>/mood/{name,intensity}          the chapter's mood (C4, Grade tab): a name from render.mood.MOODS (empty removes it)
                                                 and an intensity 0 to 1. Picture only: it never re-plans.
    opening_card/{kicker,title,subtitle}   end_card/{kicker,title,subtitle}
    title  description  date                     the film's own details (Cards tab, "Film details"): the title, the one-paragraph
                                                 MP4 and YouTube description, the ISO date of the film's subject. An empty
                                                 description or date removes the key (absent means no tag).
    music/crossfade_sec
    music/palette/defaults/<key>
    music/palette/sections/<cue>/<field>         caption, bpm, key, timesignature, energy, peak, ending, transition_in,
                                                 hit_on_entry, level_bias_db, group, lift
    music/palette/sections/<cue>/layers/<tier>   the style prose of one tier layer
    music/palette/sections/<cue>/cover_strengths/<tier>

``apply_edits`` is all or nothing: every edit must be an allowed path with a sane value, the whole result must
validate through ``ProjectManifest`` (so the ``forbidden_spellings`` guard still fires), the file must be in the
canonical PyYAML layout (so the diff holds only the edits and no comment is lost), a timestamped backup is kept and
the new file is written atomically. An edit older than ``story.yaml`` is skipped (the file moved on since the save).
Chapters whose script changed and cues whose block changed are written to ``review/changed.json`` for the next run.
"""

from __future__ import annotations

import copy
import difflib
import json
import re
import shutil
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml

from src.editorial.decisions import parse_ts
from src.editorial.db import now_iso

DUMP = dict(sort_keys=False, allow_unicode=True, width=110)   # reproduces the canonical story.yaml layout byte for byte
CARD_FIELDS = ("kicker", "title", "subtitle")
MAP_FIELDS = ("title", "kicker", "subtitle", "pin_label")
CUE_SCALARS = ("caption", "bpm", "key", "timesignature", "energy", "peak", "ending", "transition_in", "hit_on_entry", "level_bias_db", "group", "lift")
KEY_RE = re.compile(r"^[A-G][#b]? (major|minor)$")
NUMERIC_RANGES = {"bpm": (40, 240), "energy": (0, 10), "peak": (0, 10), "level_bias_db": (-12, 12), "timesignature": (2, 12), "lift": (0, 10),
                  "crossfade_sec": (0, 20), "crossfade_bars": (0, 16), "intensity": (0.0, 1.0)}


class SourceEditError(ValueError):
    pass


@dataclass
class SourceReport:
    changes: List[Tuple[str, Any, Any]] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    diff: str = ""
    backup: Optional[Path] = None
    changed_scripts: List[str] = field(default_factory=list)
    changed_cues: List[str] = field(default_factory=list)
    applied: bool = False

    def summary(self) -> str:
        if self.errors:
            return "story.yaml NOT changed, nothing was applied:\n" + "\n".join("  " + e for e in self.errors)
        if not self.changes:
            return "story.yaml: nothing to change" + (f" ({len(self.skipped)} skipped)" if self.skipped else "")
        out = [f"story.yaml: {len(self.changes)} edit(s)" + (" applied" if self.applied else " (dry run, not written)")]
        out += [f"  {p}: {_short(o)} -> {_short(n)}" for p, o, n in self.changes]
        out += [f"  skipped (story.yaml is newer than the edit) {p}" for p in self.skipped]
        if self.backup:
            out.append(f"  backup: {self.backup}")
        if self.diff:
            out.append(self.diff.rstrip())
        return "\n".join(out)


def _short(v: Any) -> str:
    s = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else repr(v)
    return s if len(s) <= 70 else s[:67] + "..."


# ------------------------------------------------------------------ paths

def _split(path: str) -> List[str]:
    return [p for p in path.split("/") if p]


FILM_FIELDS = ("title", "description", "date")
MOOD_FIELDS = ("name", "intensity")
DESCRIPTION_MAX = 2000
TITLE_MAX = 200


def allowed(path: str) -> bool:
    p = _split(path)
    if len(p) == 1:
        return p[0] in FILM_FIELDS
    if len(p) == 3 and p[0] == "chapters":
        return p[2] == "script"
    if len(p) == 4 and p[0] == "chapters" and p[2] == "mood":
        return p[3] in MOOD_FIELDS
    if len(p) == 4 and p[0] == "chapters":
        return (p[2] == "card" and p[3] in CARD_FIELDS) or (p[2] == "map" and p[3] in MAP_FIELDS)
    if len(p) == 2 and p[0] in ("opening_card", "end_card"):
        return p[1] in CARD_FIELDS
    if p == ["music", "crossfade_sec"]:
        return True
    if len(p) == 4 and p[:3] == ["music", "palette", "defaults"]:
        return True
    if len(p) == 5 and p[:3] == ["music", "palette", "sections"]:
        return p[4] in CUE_SCALARS
    if len(p) == 6 and p[:3] == ["music", "palette", "sections"]:
        return p[4] in ("layers", "cover_strengths")
    return False


def picture_only(path: str) -> bool:
    """Whether an edit of this path changes only the picture (a chapter's mood), so it must not re-plan or re-score."""
    p = _split(path)
    return len(p) == 4 and p[0] == "chapters" and p[2] == "mood"


def _get(data: dict, path: str) -> Any:
    p = _split(path)
    cur: Any = data
    for i, seg in enumerate(p):
        if isinstance(cur, list):
            cur = next((x for x in cur if isinstance(x, dict) and x.get("id") == seg), None)
        elif isinstance(cur, dict):
            cur = cur.get(seg)
        else:
            return None
        if cur is None:
            return None
    return cur


def _set(data: dict, path: str, value: Any) -> None:
    p = _split(path)
    cur: Any = data
    for seg in p[:-1]:
        if isinstance(cur, list):
            nxt = next((x for x in cur if isinstance(x, dict) and x.get("id") == seg), None)
            if nxt is None:
                raise SourceEditError(f"{path}: no item with id {seg!r}")
        else:
            nxt = cur.get(seg)
            if nxt is None:
                nxt = cur[seg] = {}
        cur = nxt
    if isinstance(cur, list):
        raise SourceEditError(f"{path}: cannot set on a list")
    if value is None:
        cur.pop(p[-1], None)
        return
    cur[p[-1]] = value


def check_value(path: str, value: Any) -> Optional[str]:
    """A reason this value is not acceptable for this path, or None."""
    p = _split(path)
    leaf = p[-1]
    if len(p) == 1 and leaf in FILM_FIELDS:
        if value is not None and not isinstance(value, str):
            return f"{leaf} must be text"
        v = (value or "").strip()
        if leaf == "title" and not v:
            return "the film title cannot be empty"
        if leaf == "title" and (len(v) > TITLE_MAX or "\n" in v):
            return f"the film title must be one line of at most {TITLE_MAX} characters"
        if leaf == "description" and len(v) > DESCRIPTION_MAX:
            return f"the description is over {DESCRIPTION_MAX} characters"
        if leaf == "date" and v:
            try:
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
                    raise ValueError
                datetime.strptime(v, "%Y-%m-%d")
            except ValueError:
                return "the date must be a real day written YYYY-MM-DD"
        return None
    if picture_only(path) and leaf == "name":
        from src.render.mood import MOODS
        if value is None or value == "":
            return None
        return None if isinstance(value, str) and value in MOODS else f"unknown mood {value!r}; choose from {', '.join(sorted(MOODS))}"
    if leaf in NUMERIC_RANGES or (len(p) >= 4 and p[-2] == "cover_strengths"):
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{leaf} must be a number"
        lo, hi = NUMERIC_RANGES.get(leaf, (0.0, 1.0))
        if not lo <= value <= hi:
            return f"{leaf} {value} is outside {lo} to {hi}"
        if leaf in ("timesignature",) and int(value) != value:
            return "timesignature must be a whole number"
        return None
    if leaf == "key":
        return None if value is None or (isinstance(value, str) and KEY_RE.match(value)) else "key must look like 'A minor' or 'F# major'"
    if leaf == "hit_on_entry":
        return None if isinstance(value, bool) or value is None else "hit_on_entry must be true or false"
    if leaf in ("script", "caption", "kicker", "title", "subtitle", "pin_label", "ending", "transition_in", "group") or (len(p) >= 2 and p[-2] == "layers"):
        if value is not None and not isinstance(value, str):
            return f"{leaf} must be text"
        if leaf == "script" and (value is None or not value.strip()):
            return "a chapter script cannot be empty (delete the chapter's narration in story.yaml by hand)"
        if leaf == "title" and p[0] in ("opening_card", "end_card") and not (value or "").strip():
            return "a card title cannot be empty"
    return None


# ----------------------------------------------------------------- apply

def story_path(project_root: Union[str, Path]) -> Path:
    p = Path(project_root)
    return p / "story.yaml" if p.is_dir() else p


def load_story(project_root: Union[str, Path]) -> Tuple[dict, str]:
    text = story_path(project_root).read_text(encoding="utf-8")
    return yaml.safe_load(text) or {}, text


def canonical(text: str) -> bool:
    """True when re-dumping the file with PyYAML reproduces it exactly (no comments or custom layout to lose)."""
    try:
        return yaml.safe_dump(yaml.safe_load(text), **DUMP) == text
    except Exception:
        return False


def _apply_to_copy(data: dict, edits: Dict[str, dict], mtime: datetime) -> Tuple[dict, SourceReport]:
    """The edits that are allowed, sane and not older than the file (``mtime``), applied to a deep copy of ``data``."""
    rep = SourceReport()
    new = copy.deepcopy(data)
    for path in sorted(edits):
        e = edits[path]
        value = e.get("value")
        if not allowed(path):
            rep.errors.append(f"{path}: not an editable path")
            continue
        why = check_value(path, value)
        if why:
            rep.errors.append(f"{path}: {why}")
            continue
        if path in FILM_FIELDS:
            value = value.strip() if isinstance(value, str) else value
            if path != "title" and not value:
                value = None          # an empty description or date removes the key: absent means no tag
        if picture_only(path) and value == "":
            value = None              # an empty mood name removes the name
        old = _get(new, path)
        if isinstance(old, (date, datetime)):
            old = old.isoformat()     # an unquoted YAML date loads as a date
        if old == value or (old is None and value in (None, "")):
            continue
        ts = parse_ts(e.get("ts"))
        if ts is not None and ts <= mtime:
            rep.skipped.append(path)
            continue
        try:
            _set(new, path, value)
        except SourceEditError as ex:
            rep.errors.append(str(ex))
            continue
        rep.changes.append((path, old, value))
    _prune_moods(new)
    return new, rep


def _prune_moods(data: dict) -> None:
    """A chapter whose mood is left with no name and no explicit parameter (only an intensity, or nothing) has no mood: drop
    the key, so the file holds no half-empty ``mood:``."""
    for c in data.get("chapters") or []:
        m = c.get("mood") if isinstance(c, dict) else None
        if isinstance(m, dict) and not m.get("name") and not (set(m) - {"intensity", "name"}):
            c.pop("mood", None)


def _manifest_problem(new: dict) -> Optional[str]:
    try:
        from src.core.manifest import ProjectManifest
        ProjectManifest.model_validate(new)
    except Exception as ex:
        msgs = [m.strip() for m in str(ex).splitlines() if m.strip() and not m.startswith("For further")]
        return "the edited story.yaml is not a valid manifest: " + "; ".join(msgs[:4])
    return None


def story_with_edits(project_root: Union[str, Path], edits: Dict[str, dict]) -> Tuple[dict, SourceReport]:
    """The story data with ``edits`` applied in memory, by the same rules as ``apply_edits`` (allowed path, sane value, not
    older than the file, a valid manifest). Nothing is written and the file is not touched: the chapter preview uses this to
    show edits that ``review ingest`` has not applied yet. With any error the unedited data comes back and the report lists them."""
    sp = story_path(project_root)
    data, _text = load_story(sp)
    new, rep = _apply_to_copy(data, edits, datetime.fromtimestamp(sp.stat().st_mtime, timezone.utc))
    problem = None if rep.errors or not rep.changes else _manifest_problem(new)
    if problem:
        rep.errors.append(problem)
    if rep.errors:
        rep.changes, rep.skipped = [], []
        return data, rep
    return new, rep


def apply_edits(project_root: Union[str, Path], edits: Dict[str, dict], dry_run: bool = False, allow_reformat: bool = False,
                now: Optional[datetime] = None) -> SourceReport:
    sp = story_path(project_root)
    root = sp.parent
    data, text = load_story(sp)
    mtime = datetime.fromtimestamp(sp.stat().st_mtime, timezone.utc)
    new, rep = _apply_to_copy(data, edits, mtime)
    if rep.errors:
        rep.changes, rep.skipped = [], []
        return rep
    if not rep.changes:
        return rep
    if not canonical(text) and not allow_reformat:
        rep.errors.append("story.yaml has comments or a layout PyYAML would rewrite; applying would change more than the edits. "
                          "Re-run with --allow-reformat to accept that (a backup is kept), or edit the file by hand.")
        rep.changes = []
        return rep
    problem = _manifest_problem(new)
    if problem:
        rep.errors.append(problem)
        rep.changes = []
        return rep
    new_text = yaml.safe_dump(new, **DUMP)
    rep.diff = "".join(difflib.unified_diff(text.splitlines(True), new_text.splitlines(True), "story.yaml", "story.yaml (edited)", n=1))
    rep.changed_scripts = sorted({_split(p)[1] for p, _, _ in rep.changes if _split(p)[0] == "chapters" and _split(p)[2] == "script"})
    rep.changed_cues = sorted({_split(p)[3] for p, _, _ in rep.changes if _split(p)[:3] == ["music", "palette", "sections"]})
    if dry_run:
        return rep
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    bdir = root / "review" / "backups"
    bdir.mkdir(parents=True, exist_ok=True)
    rep.backup = bdir / f"story-{stamp}.yaml"
    n = 1
    while rep.backup.exists():   # two applies in one second must not overwrite the first backup
        n += 1
        rep.backup = bdir / f"story-{stamp}-{n}.yaml"
    shutil.copy2(sp, rep.backup)
    tmp = sp.with_name(sp.name + ".tmp")
    tmp.write_text(new_text, encoding="utf-8")
    tmp.replace(sp)
    _mark_changed(root, rep)
    rep.applied = True
    return rep


def _mark_changed(root: Path, rep: SourceReport) -> None:
    f = root / "review" / "changed.json"
    try:
        cur = json.loads(f.read_text()) if f.exists() else {}
    except Exception:
        cur = {}
    cards = sorted({"/".join(_split(p)[:3 if _split(p)[0] == "chapters" else 1]) for p, _, _ in rep.changes
                    if _split(p)[0] in ("chapters", "opening_card", "end_card") and _split(p)[-1] != "script" and not picture_only(p)})
    for k, vals in (("scripts", rep.changed_scripts), ("cues", rep.changed_cues), ("cards", cards)):
        cur[k] = sorted(set(cur.get(k, [])) | set(vals))
    cur["at"] = now_iso()
    f.write_text(json.dumps(cur, indent=1), encoding="utf-8")


def read_changed(root: Union[str, Path]) -> dict:
    f = Path(root) / "review" / "changed.json"
    try:
        return json.loads(f.read_text())
    except Exception:
        return {}
