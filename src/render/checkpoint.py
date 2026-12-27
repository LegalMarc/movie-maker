"""Resumable render: a run directory with one checkpoint per stage (roadmap item R1).

``data/runs/<project_id>/<run_id>/state.json`` lists the stages in order. Each stage records its status, times, the
fingerprint of the inputs it ran on, and the outputs it produced (small JSON ``data``, files with their size and hash,
and larger JSON ``blobs`` such as the storyboard, kept beside state.json). ``state.json`` is rewritten atomically after
every change, so a kill leaves either the old or the new file, never half of one.

On resume a stage is reused only when all of these hold: it finished, its fingerprint equals the one computed now, and
every recorded output still exists with the same size and hash. Fingerprints of later stages include the digest of the
earlier stages' outputs, so a change cascades down the list.

Use::

    with checkpoint_scope(project_id, resume=None) as ckpt:      # the CLI does this
        run_render(...)

    # inside run_render
    ckpt = current_checkpoint()
    with ckpt.stage("plan", {"story": h, "code": c}) as st:
        if st.reused:
            sb = load(st.blob("storyboard"))
        else:
            sb = plan()
            st.complete(data={...}, files=[path], blobs={"storyboard": sb.model_dump_json()})

Without a scope, ``current_checkpoint()`` returns a checkpoint that records nothing and reuses nothing.

Observers: ``ckpt.add_listener(fn)`` registers ``fn(event, ckpt, **info)`` for ``"declare"``, ``"stage"`` (every change of a
stage record), ``"progress"`` (``ckpt.progress(done, total, unit)``), ``"preview"`` (``ckpt.set_preview(path, label)``) and
``"run"`` (the run finished, failed or was interrupted). The status file (``src/core/status.py``) is one; a listener that
raises is ignored, so an observer can never break a run.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import logging
import os
import signal
import subprocess
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Union

logger = logging.getLogger(__name__)

SCHEMA = 1
HEAD_BYTES = 1 << 20          # a large file is identified by its size and the sha256 of its first MiB
TRACEBACK_TAIL_LINES = 25

DONE, FAILED, PENDING, RUNNING = "done", "failed", "pending", "running"


class ResumeError(RuntimeError):
    """The run asked to resume cannot be resumed (unknown id, wrong project, still running)."""


# ------------------------------------------------------------------------------------------------ helpers

def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def short_hash(obj: Any) -> str:
    """sha256 (first 16 hex) of the canonical JSON of ``obj``."""
    blob = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _component(v: Any) -> Any:
    """A fingerprint component as stored: short strings, numbers and None stay, anything else becomes its hash."""
    if v is None or isinstance(v, (bool, int, float)):
        return v
    if isinstance(v, str) and len(v) <= 64:
        return v
    return short_hash(v)


def file_identity(path: Union[str, Path]) -> dict:
    """Size, modification time and the hash of the first MiB (all of a small file). The mtime is part of it because the
    score and the audio mix are written to fixed paths and often start the same: a newer run rewriting one must not
    pass as the older run's file on resume. Touching a file only costs a re-run of its stage."""
    p = Path(path)
    st = p.stat()
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read(HEAD_BYTES))
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha": h.hexdigest()[:16]}


def write_json_atomic(path: Path, data: Any) -> None:
    """Write beside the target, flush to disk, then rename over it. On any failure the target is untouched and the
    temporary file is removed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, indent=1, default=str))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _read_json(path: Path) -> Optional[dict]:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def _write_text_atomic(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


# ------------------------------------------------------------------------------------------ input fingerprints

def media_listing_fingerprint(media_dir: Union[str, Path]) -> dict:
    """Names, sizes and mtimes of every file under the media folder, as one hash plus a count."""
    root = Path(media_dir)
    rows: List[list] = []
    if root.is_dir():
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for fn in sorted(filenames):
                if fn.startswith("."):
                    continue                # .DS_Store and other housekeeping files are not media
                p = Path(dirpath) / fn
                try:
                    st = p.stat()
                except OSError:
                    continue
                rows.append([str(p.relative_to(root)), st.st_size, int(st.st_mtime)])
    return {"files": len(rows), "hash": short_hash(rows)}


def _git(root: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=str(root), capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or "git failed").strip()[:100])
    return r.stdout


def code_fingerprint(root: Optional[Path] = None) -> str:
    """The code version: ``git rev-parse HEAD`` plus the hash of uncommitted changes under ``src/`` (tracked diff and
    the content of untracked files). ``"unknown"`` when git is not available."""
    root = Path(root) if root else Path(__file__).resolve().parents[2]
    try:
        head = _git(root, "rev-parse", "HEAD").strip()
        diff = _git(root, "diff", "HEAD", "--", "src")
        h = hashlib.sha256(diff.encode("utf-8", "replace"))
        for rel in sorted(_git(root, "ls-files", "--others", "--exclude-standard", "--", "src").splitlines()):
            if rel.endswith((".pyc", ".pyo")) or "__pycache__" in rel:
                continue
            h.update(rel.encode())
            with contextlib.suppress(OSError):
                h.update((root / rel).read_bytes())
        return f"{head[:12]}+{h.hexdigest()[:10]}"
    except Exception:  # noqa: BLE001  no git: the code cannot be fingerprinted, so it is not a reason to re-run
        return "unknown"


def project_inputs(manifest, voice_sample: Optional[Path] = None) -> dict:
    """Fingerprint components for the files and decisions the planner reads: story.yaml, lexicon.yaml,
    review/decisions.json, the merged edit decisions (edit.sqlite plus decisions.json) and the manifest as loaded."""
    from src.render import provenance as P

    out: Dict[str, Any] = {}
    root = Path(manifest.root) if getattr(manifest, "root", None) else None
    if root is not None:
        try:
            out.update(P._project_files(root, getattr(manifest, "plan_lock", None)))
            out.update(_picture_only_edits_removed(root, out))
        except Exception as e:  # noqa: BLE001
            out["files_unavailable"] = str(e)[:60]
        try:
            out["decisions"] = P._decisions_hash(root)
        except Exception:  # noqa: BLE001  none recorded, or unreadable
            out["decisions"] = None
    try:
        dump = manifest.model_dump(mode="json")
        # a chapter's mood only changes the picture, so it is a separate component (below) and not part of the manifest hash
        # the plan, score and audio stages share; a project without moods hashes exactly as before
        moods = {c["id"]: c.pop("mood") for c in dump.get("chapters", []) if c.get("mood")}
        # and a chapter's camera match reference (C2), which is part of the correction component below
        matches = {c["id"]: c.pop("camera_match") for c in dump.get("chapters", []) if c.get("camera_match")}
        # the same for the project's correction setting and the shots' manual grades (C1): they change the picture only
        corr = dump.pop("correction", None)
        # the HDR master (O2, ``outputs:``) is an extra picture and encode after the SDR ones: a component of its own stages
        outs = dump.pop("outputs", None)
        dump.pop("cache", None)       # which intermediates stay on disk changes no pixel: not an input of any stage (render.diskbudget)
        out["manifest"] = short_hash(dump)
        if outs:
            out["outputs"] = short_hash(outs)
        if moods:
            out["mood"] = short_hash(moods)
        grades = _grades(root)
        refs = _match_references(root)
        corr_in = {**({"setting": corr} if corr else {}), **({"grades": grades} if grades else {}),
                   **({"chapter_match": matches} if matches else {}), **({"match_references": refs} if refs else {})}
        if corr_in:
            out["correction"] = short_hash(corr_in)
    except Exception:  # noqa: BLE001
        out["manifest"] = short_hash(repr(manifest))
    out["voice"] = voice_identity(root, voice_sample)
    return out


#: Top-level keys of ``review/decisions.json`` that are not decisions: the document's identity and the stamps the page rewrites on every save.
#: ``tests/test_grade_page.py`` fails when ``editorial.decisions.empty_doc`` gains a key that is neither here nor in ``DECISIONS_PLANNING``.
DECISIONS_NON_PLANNING = ("schema", "version", "project", "saved_at", "snapshot_id", "run_id", "author")
#: The keys that hold decisions the planner reads (a mood edit and a grade are removed from them inside the rule: they only change the picture).
DECISIONS_PLANNING = ("assets", "order", "comments", "lexicon", "edits", "proposals")


def _picture_only_edits_removed(root: Path, files: dict) -> dict:
    """The ``story.yaml`` and ``decisions.json`` hashes with what only changes the picture left out: the project's
    ``correction:``, the chapters' ``mood:`` and ``camera_match:`` and the shots' manual ``grade`` and ``match_reference``. Those join the picture stage as components of
    their own, so editing one must not re-plan. The decisions document's own save stamps (``saved_at``, ``snapshot_id``,
    ``run_id``, ``author``, which the review page rewrites on every save) are left out too, so saving the page without a planning
    decision does not re-plan. The hash is of the parsed content (comments and layout do not count); a file that cannot be parsed keeps its plain content hash."""
    import json as _json

    import yaml

    out: dict = {}
    try:
        data = yaml.safe_load((Path(root) / "story.yaml").read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.pop("correction", None)
            data.pop("outputs", None)
            data.pop("cache", None)
            for c in data.get("chapters") or []:
                if isinstance(c, dict):
                    c.pop("mood", None)
                    c.pop("camera_match", None)
            out["story.yaml"] = short_hash(data)
    except Exception:  # noqa: BLE001  keep the plain hash
        pass
    try:
        p = Path(root) / "review" / "decisions.json"
        if p.is_file():
            doc = _json.loads(p.read_text(encoding="utf-8"))
            from src.editorial.sources import picture_only
            for key in DECISIONS_NON_PLANNING:       # what the page writes on every save, whatever was edited: not a decision
                doc.pop(key, None)
            if isinstance(doc.get("edits"), dict):
                doc["edits"] = {k: v for k, v in doc["edits"].items() if not picture_only(k)}   # a chapter's mood edit (Grade tab)
            for rec in (doc.get("assets") or {}).values():
                if isinstance(rec, dict):
                    for f in ("grade", "match_reference"):
                        rec.pop(f, None)
                        if isinstance(rec.get("ts"), dict):
                            rec["ts"].pop(f, None)
                    if isinstance(rec.get("ts"), dict) and not rec["ts"]:
                        rec.pop("ts")
            # a file that holds nothing but picture decisions holds nothing the plan reads: a slider on the Grade tab must not change
            # the plan's inputs, so such a file counts as no file. Whatever else is left counts, including a key a later version adds
            # (a denylist: a new planning field is picked up without anyone remembering to list it here)
            if isinstance(doc.get("assets"), dict):
                doc["assets"] = {k: v for k, v in doc["assets"].items() if v}
            rest = {k: v for k, v in doc.items() if v not in (None, {}, [], "")}
            out["decisions.json"] = short_hash(rest) if rest else None
    except Exception:  # noqa: BLE001
        pass
    return out


def _match_references(root) -> list:
    """Asset ids the review decisions mark as a chapter's colour reference for the camera match (empty when none or unreadable)."""
    if root is None:
        return []
    try:
        from src.editorial.overrides import load_overrides
        return load_overrides(root).match_references()
    except Exception:  # noqa: BLE001
        return []


def _grades(root) -> dict:
    """{asset id: grade} the review decisions hold (empty when none or unreadable)."""
    if root is None:
        return {}
    try:
        from src.editorial.overrides import load_overrides
        from src.render.correction import Grade
        neutral = Grade().model_dump()
        out = {}
        for aid, g in load_overrides(root).grades().items():
            g = {**g, "look_strength": neutral["look_strength"]}   # stored but not applied yet, so it must not move the picture
            if g != neutral:
                out[aid] = g
        return out
    except Exception:  # noqa: BLE001
        return {}


def voice_identity(project_dir: Optional[Path], voice_sample: Optional[Path]) -> Any:
    """The voice sample (name, size, hash of its start) and the project's voice settings."""
    d: Dict[str, Any] = {}
    if voice_sample is not None and Path(voice_sample).is_file():
        d["sample"] = {"file": Path(voice_sample).name, **file_identity(voice_sample)}
    elif voice_sample is not None:
        d["sample"] = {"file": Path(voice_sample).name, "missing": True}
    if project_dir is not None:
        try:
            from src.voice.settings import VoiceSettings
            st = VoiceSettings.for_project(Path(project_dir))
            d["settings"] = {"signature": st.signature() or "default", "sample_signature": st.sample_signature()}
        except Exception as e:  # noqa: BLE001
            d["settings"] = f"unavailable: {type(e).__name__}"
    return short_hash(d)


# ------------------------------------------------------------------------------------------------ stage handle

class StageHandle:
    """One stage inside ``with ckpt.stage(name, fingerprint) as st``. ``st.reused`` says the body can be skipped."""

    def __init__(self, ckpt: "RunCheckpoint", name: str, components: Dict[str, Any], reusable: bool):
        self.ckpt, self.name = ckpt, name
        self.components = {k: _component(v) for k, v in components.items()}
        self.fingerprint = short_hash(self.components)
        self.reusable_stage = reusable
        self.reused = False
        self.reason = ""
        self._prior: Optional[dict] = None
        self._completed = False
        self._rec: dict = {}

    # ---- reuse decision
    def _decide(self, prior: Optional[dict]) -> None:
        self.reused, self.reason = False, ""
        if not self.ckpt.resuming:
            return
        if not self.reusable_stage:
            self.reason = "always runs (cheap, rebuilt from the media folder)"
            return
        if prior is None:
            self.reason = "no record in the earlier run"
            return
        if prior.get("status") != DONE:
            self.reason = f"earlier attempt {prior.get('status')}" + (f" ({prior['error']['message']})" if prior.get("error") else "")
            return
        old, new = prior.get("components") or {}, self.components
        if self.ckpt.ignore_code:
            old, new = {k: v for k, v in old.items() if k != "code"}, {k: v for k, v in new.items() if k != "code"}
        if old != new or not old:
            self.reason = "inputs changed: " + (_diff_components(old, new) or "no components recorded")
            return
        problem = self.ckpt._check_outputs(prior)
        if problem:
            self.reason = problem
            return
        self.reused, self._prior = True, prior
        self.reason = f"fingerprint {self.fingerprint} matches, outputs present"

    # ---- outputs of a reused stage
    @property
    def data(self) -> dict:
        return dict((self._prior or {}).get("outputs", {}).get("data") or {})

    def blob(self, name: str) -> str:
        """Text of a stored blob (reused stage only)."""
        rec = ((self._prior or {}).get("outputs", {}).get("blobs") or {})[name]
        return (self.ckpt.dir / rec["file"]).read_text(encoding="utf-8")

    # ---- completion
    def complete(self, data: Optional[dict] = None, files: Iterable[Union[str, Path]] = (),
                 blobs: Optional[Dict[str, str]] = None) -> None:
        """Record what this stage produced. ``files`` are paths that must still exist (with the same size and hash) for
        a later run to trust the stage. ``blobs`` are named JSON texts, written into the run directory."""
        file_recs: Dict[str, dict] = {}
        for f in files:
            if f is None:
                continue
            p = Path(f)
            if p.is_file():
                file_recs[str(p)] = file_identity(p)
        blob_recs: Dict[str, dict] = {}
        for bname, text in (blobs or {}).items():
            fn = f"{self.name}.{bname}.json"
            if self.ckpt.persistent:
                _write_text_atomic(self.ckpt.dir / fn, text)
            blob_recs[bname] = {"file": fn, "sha": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]}
        outputs = {"data": data or {}, "files": file_recs, "blobs": blob_recs}
        digest = short_hash({"data": outputs["data"], "files": sorted(file_recs), "blobs": {k: v["sha"] for k, v in blob_recs.items()}})
        self._rec.update(status=DONE, finished_at=_now_iso(), finished_ts=time.time(), outputs=outputs, digest=digest, error=None)
        self._completed = True
        self.ckpt._save_stage(self._rec)

    # ---- context manager
    def __enter__(self) -> "StageHandle":
        prior = self.ckpt._prior_stage(self.name)
        self._decide(prior)
        if self.ckpt.resuming:
            self.ckpt._announce(self)
        if self.reused:
            self._rec = dict(prior)
            self._rec["reused"] = True
            self._rec["reused_at"] = _now_iso()
            self._completed = True
            self.ckpt._save_stage(self._rec)
            return self
        self._rec = {"name": self.name, "status": RUNNING, "started_at": _now_iso(), "started_ts": time.time(), "finished_at": None,
                     "fingerprint": self.fingerprint, "components": self.components, "outputs": None, "digest": None,
                     "error": None, "reused": False}
        self.ckpt._save_stage(self._rec)
        return self

    def __exit__(self, et, ev, tb) -> bool:
        if et is None:
            if not self._completed:
                self.complete()
            return False
        self._rec.update(status=FAILED, finished_at=_now_iso(), finished_ts=time.time(), error=_error_record(et, ev, tb))
        self.ckpt._save_stage(self._rec)
        return False


def _diff_components(old: dict, new: dict) -> str:
    keys = sorted(set(old) | set(new))
    changed = [k for k in keys if old.get(k) != new.get(k)]
    return ", ".join(changed)


def _error_record(et, ev, tb) -> dict:
    if issubclass(et, KeyboardInterrupt):
        return {"type": "KeyboardInterrupt", "message": "interrupted (KeyboardInterrupt)", "traceback_tail": []}
    if issubclass(et, SystemExit):
        code = getattr(ev, "code", None)
        msg = "interrupted (SIGTERM)" if code == 128 + int(signal.SIGTERM) else f"interrupted (SystemExit {code})"
        return {"type": "SystemExit", "message": msg, "traceback_tail": []}
    lines = "".join(traceback.format_exception(et, ev, tb)).strip().splitlines()
    return {"type": et.__name__, "message": f"{et.__name__}: {ev}"[:300], "traceback_tail": lines[-TRACEBACK_TAIL_LINES:]}


# ---------------------------------------------------------------------------------------------- run checkpoint

class RunCheckpoint:
    """The state of one render run on disk. Create with ``checkpoint_scope`` rather than directly."""

    def __init__(self, project_id: str, run_dir: Path, state: dict, resuming: bool, say=None):
        self.project_id = project_id
        self.dir = Path(run_dir)
        self.state = state
        self.resuming = resuming
        self.run_id: str = state["run_id"]
        self.persistent = True
        self._prior: Dict[str, dict] = {s["name"]: s for s in state.get("stages", [])} if resuming else {}
        self._say = say
        self.ignore_code = False            # --resume-ignore-code: the code version is left out when comparing fingerprints
        self._code: Optional[str] = None
        self.events: List[dict] = []        # one per stage met: {"stage", "action": "reused"|"run", "reason"}
        self.digests: Dict[str, str] = {}   # output digest of each stage settled in this attempt
        self.listeners: List[Any] = []      # observers, see add_listener
        self.running_stage: Optional[str] = None

    # ---- state file
    @property
    def state_path(self) -> Path:
        return self.dir / "state.json"

    def _save(self) -> None:
        self.state["updated_at"] = _now_iso()
        write_json_atomic(self.state_path, self.state)

    def attach_say(self, say) -> None:
        """Where resume decisions are printed, unless the scope already has a printer."""
        self._say = self._say or say

    def declare(self, names: Sequence[str], options: Optional[dict] = None) -> None:
        """Name the stages in order (shown as pending until they run) and record the run's options (merged into the ones
        already recorded, so a command that declares its own stages and then calls ``run_render`` keeps both). A stage
        met later that is not in the list is appended."""
        have = {s["name"] for s in self.state["stages"]}
        for n in names:
            if n not in have:
                self.state["stages"].append(_pending(n))
        if options is not None:
            self.state["options"] = {**(self.state.get("options") or {}), **options}
        self._save()
        self._emit("declare", stages=list(names))

    # ---- observers
    def add_listener(self, fn) -> None:
        """``fn(event, ckpt, **info)`` is called after every change a viewer would want to see (see the module docstring)."""
        self.listeners.append(fn)

    def _emit(self, event: str, **info) -> None:
        for fn in list(self.listeners):
            try:
                fn(event, self, **info)
            except Exception as e:  # noqa: BLE001  an observer (the status file) must never break the run it observes
                logger.warning("checkpoint listener failed on %s: %s", event, e)

    def progress(self, done: float, total: float, unit: str = "") -> None:
        """Progress inside the running stage, for the status file (shots rendered of total, say). Safe from any thread."""
        self._emit("progress", stage=self.running_stage, done=done, total=total, unit=unit)

    def set_preview(self, path: Union[str, Path], label: str = "") -> None:
        """Name the latest preview file (the family preview, a chapter preview) for the status file and the review page."""
        self._emit("preview", path=str(path), label=label)

    def stage(self, name: str, fingerprint: Optional[Dict[str, Any]] = None, reusable: bool = True) -> StageHandle:
        """A stage. ``fingerprint`` maps a name to the value of each input the stage depends on (long values are
        hashed). ``reusable=False`` runs the stage every time and only records it."""
        return StageHandle(self, name, dict(fingerprint or {}), reusable)

    def code_version(self) -> str:
        """The code fingerprint every stage records (``ignore_code`` leaves it out of the comparison, not out of the record)."""
        if self._code is None:
            self._code = code_fingerprint()
        return self._code

    def digest(self, name: str) -> str:
        """Digest of a stage's outputs as settled in this attempt (reused or just produced). Put it in the fingerprint of
        the stages that read those outputs."""
        try:
            return self.digests[name]
        except KeyError:
            raise KeyError(f"stage {name!r} has not completed in this attempt") from None

    def _prior_stage(self, name: str) -> Optional[dict]:
        return self._prior.get(name)

    def prior_done(self, name: str) -> bool:
        """This is a resume and the run it continues finished the stage ``name`` (it may be reused, if its inputs did not change)."""
        rec = self._prior.get(name)
        return bool(rec) and rec.get("status") == DONE

    def has_prior(self, name: str) -> bool:
        """This is a resume and the run it continues has a record of the stage ``name`` (done, failed or interrupted): there may be files
        of it on disk already."""
        return name in self._prior

    def _save_stage(self, rec: dict) -> None:
        stages = self.state["stages"]
        for i, s in enumerate(stages):
            if s["name"] == rec["name"]:
                stages[i] = rec
                break
        else:
            stages.append(rec)
        if rec.get("status") == DONE and rec.get("digest"):
            self.digests[rec["name"]] = rec["digest"]
        self.running_stage = rec["name"] if rec.get("status") == RUNNING else (None if self.running_stage == rec["name"] else self.running_stage)
        self._save()
        self._emit("stage", stage=rec["name"], status=rec.get("status"))

    def _check_outputs(self, rec: dict) -> str:
        out = rec.get("outputs") or {}
        for path, ident in (out.get("files") or {}).items():
            p = Path(path)
            if not p.is_file():
                return f"output missing: {path}"
            try:
                now = file_identity(p)
            except OSError:
                return f"output unreadable: {path}"
            if now != ident:
                return f"output changed on disk: {path}"
        for bname, b in (out.get("blobs") or {}).items():
            p = self.dir / b["file"]
            try:
                text = p.read_text(encoding="utf-8")
            except OSError:
                return f"stored output missing: {b['file']}"
            if hashlib.sha256(text.encode("utf-8")).hexdigest()[:16] != b["sha"]:
                return f"stored output corrupt: {b['file']}"
        return ""

    def _announce(self, st: StageHandle) -> None:
        ev = {"stage": st.name, "action": "reused" if st.reused else "run", "reason": st.reason}
        self.events.append(ev)
        if self._say:
            self._say(f"resume: stage {st.name}: " + ("reused" if st.reused else "re-run") + f" ({st.reason})")

    # ---- run lifecycle
    def finish(self, result: Optional[dict] = None) -> None:
        self.state["status"] = DONE
        self.state["finished_at"] = _now_iso()
        if result is not None:
            self.state["result"] = result
        self._save()
        self._emit("run", status=DONE)

    def __enter__(self) -> "RunCheckpoint":
        self._token = _CURRENT.set(self)
        self._prev_handler = None
        if threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL:
            def _on_term(signum, frame):
                raise SystemExit(128 + signum)      # `movie-maker jobs stop` sends SIGTERM: unwind so the stage is marked failed
            self._prev_handler = signal.signal(signal.SIGTERM, _on_term)
        return self

    def __exit__(self, et, ev, tb) -> bool:
        if self._prev_handler is not None:
            signal.signal(signal.SIGTERM, self._prev_handler)
        _CURRENT.reset(self._token)
        if self.state.get("status") != DONE:
            if et is not None:
                self.state["status"] = "interrupted" if isinstance(ev, (KeyboardInterrupt, SystemExit)) else FAILED
                self.state["error"] = _error_record(et, ev, tb)
            else:
                self.state["status"] = FAILED
            with contextlib.suppress(Exception):
                self._save()
            self._emit("run", status=self.state["status"])
        return False

    # ---- reporting
    def summary(self) -> List[str]:
        out = []
        for s in self.state["stages"]:
            note = " (reused)" if s.get("reused") else ""
            out.append(f"{s['name']}: {s.get('status')}{note}")
        return out


class _NullRun(RunCheckpoint):
    """Used when no run scope is active: records nothing, reuses nothing."""

    def __init__(self):
        self.project_id, self.dir, self.resuming, self.run_id = "", Path("."), False, None
        self.persistent = False
        self.state = {"stages": []}
        self._prior, self._say, self.events, self.digests = {}, None, [], {}
        self.ignore_code, self._code = False, None
        self.listeners, self.running_stage = [], None

    def _save(self) -> None:
        return None

    def _emit(self, event: str, **info) -> None:
        return None

    def _save_stage(self, rec: dict) -> None:
        if rec.get("status") == DONE and rec.get("digest"):
            self.digests[rec["name"]] = rec["digest"]

    def digest(self, name: str) -> str:
        return self.digests.get(name, "")


_NULL_RUN = _NullRun()
_CURRENT: "contextvars.ContextVar[Optional[RunCheckpoint]]" = contextvars.ContextVar("movie_maker_checkpoint", default=None)


def current_checkpoint() -> RunCheckpoint:
    return _CURRENT.get() or _NULL_RUN


# -------------------------------------------------------------------------------------------- creating and finding

def _pending(name: str) -> dict:
    return {"name": name, "status": PENDING, "started_at": None, "finished_at": None, "fingerprint": None, "components": {},
            "outputs": None, "digest": None, "error": None, "reused": False}


def project_runs_dir(project_id: str, base: Optional[Path] = None) -> Path:
    from src.core.jobs import runs_dir
    return Path(base) if base else runs_dir() / (project_id or "project")


def list_runs(project_id: str, base: Optional[Path] = None) -> List[dict]:
    """The checkpoint runs of a project, newest first (each is its state.json)."""
    d = project_runs_dir(project_id, base)
    out = []
    if d.is_dir():
        for p in d.iterdir():
            st = _read_json(p / "state.json") if p.is_dir() else None
            if st and st.get("schema") == SCHEMA:
                out.append(st)
    return sorted(out, key=lambda s: s.get("created_at", ""), reverse=True)


def _process_alive(state: dict) -> bool:
    from src.core.jobs import _pid_alive, ps_identity
    pid = int(state.get("pid") or 0)
    if not pid or pid == os.getpid() or not _pid_alive(pid):
        return False
    ident = ps_identity(pid)
    return ident is not None and ident[0] == state.get("proc_start")


def _new_state(project_id: str, run_id: str, command: str = "render") -> dict:
    from src.core.jobs import ps_identity
    ident = ps_identity(os.getpid()) or ("", "")
    return {"schema": SCHEMA, "run_id": run_id, "project_id": project_id, "command": command, "status": RUNNING, "created_at": _now_iso(),
            "updated_at": _now_iso(), "finished_at": None, "pid": os.getpid(), "proc_start": ident[0],
            "process_run_ids": [os.environ["MOVIE_MAKER_RUN_ID"]] if os.environ.get("MOVIE_MAKER_RUN_ID") else [],
            "options": {}, "stages": [], "error": None}


def checkpoint_scope(project_id: str, resume: Optional[str] = None, base: Optional[Path] = None, say=None,
                     ignore_code: bool = False, command: str = "render") -> RunCheckpoint:
    """Open a run. ``resume=None`` starts a new run, ``"latest"`` continues the newest unfinished run of the project and
    any other value continues that run id. Use the result as a context manager. With ``"latest"`` and nothing to
    continue, a new run starts. ``ignore_code`` leaves the code version out of every fingerprint. ``command`` ("render"
    or "iterate") is recorded in the run and a resume only continues a run of the same command (runs written before
    this field existed are render runs)."""
    ck = _open(project_id, resume, base, say, command)
    ck.ignore_code = ignore_code
    return ck


def _open(project_id: str, resume: Optional[str], base: Optional[Path], say, command: str = "render") -> RunCheckpoint:
    d = project_runs_dir(project_id, base)
    if resume:
        runs = list_runs(project_id, base)
        if resume == "latest":
            cand = [s for s in runs if s.get("status") != DONE and s.get("command", "render") == command]
            if not cand:
                if say:
                    say(f"resume: no unfinished {command} run for this project, starting a new one")
                return _fresh(project_id, d, say, command)
            state = cand[0]
        else:
            match = [s for s in runs if s.get("run_id") == resume]
            if not match:
                raise ResumeError(f"no run {resume!r} for project {project_id!r} in {d}")
            state = match[0]
            if state.get("command", "render") != command:
                raise ResumeError(f"run {resume} is a {state.get('command', 'render')} run: continue it with `movie-maker {state.get('command', 'render')} --resume {resume}`")
        if _process_alive(state):
            raise ResumeError(f"run {state['run_id']} is still running (pid {state.get('pid')}); stop it first with `movie-maker jobs stop`")
        from src.core.jobs import ps_identity
        ident = ps_identity(os.getpid()) or ("", "")
        prior_status = state.get("status")
        state.update(status=RUNNING, pid=os.getpid(), proc_start=ident[0], finished_at=None, error=None)
        rid = os.environ.get("MOVIE_MAKER_RUN_ID")
        if rid and rid not in state.setdefault("process_run_ids", []):
            state["process_run_ids"].append(rid)
        state.setdefault("resumed_at", []).append(_now_iso())
        ck = RunCheckpoint(project_id, d / state["run_id"], state, True, say)
        if say:
            say(f"resume: continuing run {state['run_id']} (status was {prior_status})")
        return ck
    return _fresh(project_id, d, say, command)


def _fresh(project_id: str, d: Path, say, command: str = "render") -> RunCheckpoint:
    run_id = datetime.now().strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:4]
    ck = RunCheckpoint(project_id, d / run_id, _new_state(project_id, run_id, command), False, say)
    return ck
