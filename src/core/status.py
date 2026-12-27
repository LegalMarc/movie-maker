"""Run status for the review page: ``projects/<name>/review/status.json`` (roadmap items Q1 and Q2).

A run (``movie-maker render`` or ``movie-maker iterate``) writes the file at every stage change and every
``HEARTBEAT_SEC`` while a stage runs, so the page can show the current step, a progress bar, an ETA, the last error and a
preview without a server. The file is replaced atomically (written beside it, flushed, renamed), so a reader sees the old
file or the new one.

The checkpoint layer calls ``StatusWriter.on_event`` on every stage transition (``RunCheckpoint.add_listener``), so
``render`` alone updates it. Stage code reports progress with ``current_checkpoint().progress(done, total, unit)`` and a
finished preview with ``current_checkpoint().set_preview(path, label)``.

Schema 1::

    {
      "schema": 1,
      "project": "sample_trip",
      "run_id": "20261007T101500-ab12",
      "command": "iterate" | "render",
      "plan_only": false,
      "pid": 4242,
      "state": "running" | "done" | "failed" | "interrupted",
      "step": "picture" | null,              # the stage running now
      "step_index": 6, "step_count": 11,     # 1-based position of ``step``
      "started_at": iso, "updated_at": iso, "finished_at": iso | null,
      "stages": [{"name", "status": pending|running|done|reused|skipped|failed, "started_at", "finished_at",
                  "duration_sec", "reason"?, "progress"?: {"done", "total", "unit"}}],
      "progress": {"stage", "done", "total", "unit", "fraction"} | null,   # inside the running stage, when known
      "overall_fraction": 0.0 to 1.0,
      "eta": {"seconds": 310.0 | null, "finish_at": iso | null, "basis": "history" | "unknown", "history_runs": 3},
      "error": {"message", "stage", "at"} | null,
      "preview": {"path": "preview/family.mp4", "label", "updated_at"} | null     # path relative to the review folder
    }

ETA: the median duration of the same stage in earlier runs (``data/runs/<project>/*/state.json``, stages that really ran,
newest ``HISTORY_RUNS`` runs) for every stage not yet finished. The running stage counts its history duration times the
fraction left when progress is known, else the history duration minus the time it has taken so far. When any unfinished
stage has no history the ETA is ``"unknown"`` (``seconds`` null).
"""

from __future__ import annotations

import logging
import os
import statistics
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from src.render.checkpoint import DONE, FAILED, PENDING, RUNNING, _read_json, project_runs_dir, write_json_atomic

logger = logging.getLogger(__name__)

SCHEMA = 1
STATUS_FILE = "status.json"
HEARTBEAT_SEC = 10.0          # the file is rewritten at least this often while a stage runs
PROGRESS_MIN_SEC = 1.0        # progress calls write at most this often (the heartbeat carries the rest)
HISTORY_RUNS = 5              # how many earlier runs feed the ETA
MIN_STAGE_SEC = 0.05          # a stage faster than this is recorded as this much


def _iso(ts: Optional[float]) -> Optional[str]:
    return datetime.fromtimestamp(ts, timezone.utc).astimezone().isoformat(timespec="seconds") if ts else None


# ------------------------------------------------------------------------------------------------ ETA

def stage_history(project_id: str, exclude_run_id: Optional[str] = None, base: Optional[Path] = None,
                  runs: int = HISTORY_RUNS) -> Dict[str, List[float]]:
    """Durations (seconds) of each stage in the project's earlier runs, newest runs first. Only stages that really ran to
    the end count: a reused stage took no time and a failed or running one is incomplete."""
    d = project_runs_dir(project_id, base)
    states = []
    if d.is_dir():
        for p in d.iterdir():
            st = _read_json(p / "state.json") if p.is_dir() else None
            if st and st.get("run_id") != exclude_run_id:
                states.append(st)
    states.sort(key=lambda s: s.get("created_at", ""), reverse=True)
    out: Dict[str, List[float]] = {}
    for st in states[:runs]:
        for s in st.get("stages", []):
            if s.get("status") != DONE or s.get("reused"):
                continue
            a, b = s.get("started_ts"), s.get("finished_ts")
            if a and b and b >= a:
                out.setdefault(s["name"], []).append(max(b - a, MIN_STAGE_SEC))
    return out


def estimate_eta(stages: List[dict], history: Dict[str, List[float]], now: float,
                 progress: Optional[dict] = None) -> dict:
    """ETA for the stages that are not finished. ``stages`` are the status-file stage rows (name, status, started_ts)."""
    typical = {k: statistics.median(v) for k, v in history.items() if v}
    n_hist = max((len(v) for v in history.values()), default=0)
    remaining = 0.0
    for s in stages:
        if s["status"] in ("done", "reused", "skipped", "failed"):
            continue
        hist = typical.get(s["name"])
        if hist is None:
            return {"seconds": None, "finish_at": None, "basis": "unknown", "history_runs": n_hist}
        if s["status"] == "running":
            frac = (progress or {}).get("fraction") if progress and progress.get("stage") == s["name"] else None
            elapsed = max(0.0, now - (s.get("_started_ts") or now))
            remaining += hist * (1.0 - frac) if frac is not None else max(hist - elapsed, 0.0)
        else:
            remaining += hist
    return {"seconds": round(remaining, 1), "finish_at": _iso(now + remaining), "basis": "history", "history_runs": n_hist}


# ------------------------------------------------------------------------------------------------ the writer

class StatusWriter:
    """Builds ``status.json`` from a checkpoint's stage records and writes it atomically.

    ``heartbeat`` is the rewrite interval in seconds while a stage runs (0 or less: no thread, tests call ``write``)."""

    def __init__(self, review_dir: Union[str, Path], project_id: str, command: str, history_base: Optional[Path] = None,
                 heartbeat: float = HEARTBEAT_SEC, clock: Callable[[], float] = time.time):
        self.review_dir = Path(review_dir)
        self.path = self.review_dir / STATUS_FILE
        self.project_id, self.command = project_id, command
        self.history_base = history_base
        self.heartbeat = heartbeat
        self.clock = clock
        self.started_ts = clock()
        self.finished_ts: Optional[float] = None
        self.state = "running"
        self.progress: Optional[dict] = None
        self.preview: Optional[dict] = None
        self.error: Optional[dict] = None
        self.last_write = 0.0
        self.ckpt = None
        self._history: Optional[Dict[str, List[float]]] = None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ---- hooking in
    def attach(self, ckpt) -> "StatusWriter":
        self.ckpt = ckpt
        ckpt.add_listener(self.on_event)
        self.write()
        self._start_heartbeat()
        return self

    def on_event(self, event: str, ckpt, **info) -> None:
        with self._lock:
            self.ckpt = ckpt
            force = True                      # every event writes, except progress calls inside the rate limit
            if event == "progress":
                done, total = float(info.get("done") or 0), float(info.get("total") or 0)
                self.progress = {"stage": info.get("stage"), "done": done, "total": total, "unit": info.get("unit") or "",
                                 "fraction": round(min(max(done / total, 0.0), 1.0), 4) if total > 0 else None}
                force = (total > 0 and done >= total) or self.clock() - self.last_write >= PROGRESS_MIN_SEC
            elif event == "preview":
                self._set_preview(info.get("path"), info.get("label") or "")
            elif event == "stage":
                if info.get("status") != RUNNING and self.progress and self.progress.get("stage") == info.get("stage"):
                    self.progress = None
            elif event == "run":
                self.state = info.get("status") or self.state
                self.finished_ts = self.clock()
                self.progress = None
                self._stop.set()
            if force:
                self.write()

    def _set_preview(self, path, label: str) -> None:
        if not path:
            return
        p = Path(path)
        try:
            rel = p.resolve().relative_to(self.review_dir.resolve()) if p.is_absolute() else p
        except ValueError:
            logger.warning("preview %s is outside the review folder %s: the page cannot open it", p, self.review_dir)
            return
        self.preview = {"path": str(rel).replace(os.sep, "/"), "label": label, "updated_at": _iso(self.clock())}

    # ---- heartbeat: a daemon thread rewrites the file every ``heartbeat`` seconds until the run ends, so a reader can
    # tell a live run from one that was killed (its ``updated_at`` stops moving)
    def _start_heartbeat(self) -> None:
        if self.heartbeat > 0 and self._thread is None:
            self._thread = threading.Thread(target=self._beat, name="status-heartbeat", daemon=True)
            self._thread.start()

    def _beat(self) -> None:
        while not self._stop.wait(self.heartbeat):
            try:
                self.write()
            except Exception as e:  # noqa: BLE001
                logger.warning("status heartbeat failed: %s", e)

    def close(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=2)

    # ---- the document
    def history(self) -> Dict[str, List[float]]:
        if self._history is None:
            try:
                self._history = stage_history(self.project_id, getattr(self.ckpt, "run_id", None), self.history_base)
            except Exception as e:  # noqa: BLE001  no history is "unknown", not a failure
                logger.warning("stage history unavailable: %s", e)
                self._history = {}
        return self._history

    def document(self) -> dict:
        now = self.clock()
        ck = self.ckpt
        recs = list((ck.state.get("stages") if ck else None) or [])
        rows: List[dict] = []
        error = self.error
        for r in recs:
            status = r.get("status") or PENDING
            row: Dict[str, Any] = {"name": r["name"], "status": status, "started_at": None, "finished_at": None, "duration_sec": None}
            data = ((r.get("outputs") or {}).get("data") or {})
            if status == DONE and r.get("reused"):
                row["status"] = "reused"
                row["duration_sec"] = 0.0
            elif status == DONE and data.get("skipped"):
                row["status"], row["reason"] = "skipped", str(data["skipped"])
            elif status in (DONE, FAILED, RUNNING):
                a, b = r.get("started_ts"), r.get("finished_ts")
                row["started_at"], row["finished_at"] = _iso(a), _iso(b)
                if a:
                    row["duration_sec"] = round((b if b else now) - a, 2) if status != RUNNING else round(max(now - a, 0.0), 2)
                row["_started_ts"] = a
            if status == FAILED and r.get("error"):
                error = {"message": r["error"].get("message"), "stage": r["name"], "at": r.get("finished_at")}
            if status == RUNNING and self.progress and self.progress.get("stage") == r["name"]:
                row["progress"] = {k: self.progress[k] for k in ("done", "total", "unit")}
            rows.append(row)
        if error is None and ck and ck.state.get("error"):
            error = {"message": ck.state["error"].get("message"), "stage": None, "at": ck.state.get("updated_at")}
        running = next((r for r in rows if r["status"] == "running"), None)
        n_done = sum(1 for r in rows if r["status"] in ("done", "reused", "skipped"))
        frac = (self.progress or {}).get("fraction") if running and self.progress and self.progress.get("stage") == running["name"] else None
        hist = self.history()
        eta = estimate_eta(rows, hist, now, self.progress)
        if self.state != "running":
            eta = {"seconds": None, "finish_at": None, "basis": "unknown" if self.state != DONE else "history", "history_runs": eta["history_runs"]}
            if self.state == DONE:
                eta["seconds"] = 0.0
        overall = self._overall(rows, hist, frac, now)
        for r in rows:
            r.pop("_started_ts", None)
        opts = (ck.state.get("options") if ck else None) or {}
        return {
            "schema": SCHEMA, "project": self.project_id, "run_id": getattr(ck, "run_id", None), "command": self.command,
            "plan_only": bool(opts.get("plan_only")), "pid": os.getpid(), "state": self.state,
            "step": running["name"] if running else None,
            "step_index": (rows.index(running) + 1) if running else None, "step_count": len(rows),
            "started_at": _iso(self.started_ts), "updated_at": _iso(now), "finished_at": _iso(self.finished_ts),
            "stages": rows, "progress": self.progress if running else None,
            "overall_fraction": 1.0 if self.state == DONE else overall,
            "eta": eta, "error": error, "preview": self.preview,
        }

    def _overall(self, rows: List[dict], hist: Dict[str, List[float]], frac: Optional[float], now: float) -> float:
        """Fraction of the whole run: stage durations from history as weights when every stage has one, else stage counts."""
        if not rows:
            return 0.0
        typical = {k: statistics.median(v) for k, v in hist.items() if v}
        weights = {r["name"]: typical.get(r["name"]) for r in rows}
        if any(w is None for w in weights.values()):
            weights = {r["name"]: 1.0 for r in rows}
        total = sum(weights.values()) or 1.0
        got = 0.0
        for r in rows:
            w = weights[r["name"]]
            if r["status"] in ("done", "reused", "skipped"):
                got += w
            elif r["status"] == "running":
                got += w * (frac if frac is not None else 0.0)
        return round(min(got / total, 1.0), 4)

    def write(self) -> None:
        with self._lock:
            doc = self.document()
            write_json_atomic(self.path, doc)
            self.last_write = self.clock()


def attach(ckpt, review_dir: Union[str, Path], command: str, history_base: Optional[Path] = None,
           heartbeat: float = HEARTBEAT_SEC) -> StatusWriter:
    """Make ``ckpt`` write ``<review_dir>/status.json``. A writer that cannot start (unwritable folder) is a warning, not an error."""
    w = StatusWriter(review_dir, getattr(ckpt, "project_id", "") or "project", command, history_base, heartbeat)
    try:
        w.attach(ckpt)
    except Exception as e:  # noqa: BLE001
        logger.warning("status file not written: %s", e)
    return w


def read_status(review_dir: Union[str, Path]) -> Optional[dict]:
    """The status file as a dict, None when missing or unreadable (tools; the page reads it itself)."""
    return _read_json(Path(review_dir) / STATUS_FILE)
