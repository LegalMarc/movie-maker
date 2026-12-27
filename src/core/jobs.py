"""Central job scheduler and process control.

Two machine-wide facts need a rule that does not live in agent discipline:

* Heavy models share 64 GB of unified memory. Two ACE-Step servers (about 23 GB each) plus a captioning model is
  how a machine falls over. Every heavy call site takes a lease from here, and the lease is refused while the
  memory budget (default 48 GB) or an exclusive slot is taken.
* Stopping a stuck render must not stop another stream's ffmpeg. Long commands register in a run registry and
  ``movie-maker jobs stop <run_id>`` signals that run's process group only. ``pkill`` and ``killall`` are never used.

Mechanics
---------
Exclusive job types (``ace``, ``captioner``) hold an ``fcntl.flock`` on ``<lock dir>/<type>.lock`` for the whole
job. Every job also writes a lease file ``<lock dir>/leases/<id>.json`` and keeps a flock on it. The kernel drops
both locks when the process dies, so a crashed holder frees its slot without any cleanup code. A lease counts as
live only while its pid exists and its file is still locked (so a recycled pid cannot keep a dead lease alive).
Acquiring takes a short global flock, drops dead leases, checks the exclusive slot and the budget, writes the
lease and releases the global lock. The lease is removed in ``finally``.

Usage::

    from src.core.jobs import job
    with job("ace", description="cue sheet score"):
        ...

Directories come from ``src.core.config`` (``LOCK_DIR``, ``RUNS_DIR``), overridable with the environment
variables ``MOVIE_MAKER_LOCK_DIR`` and ``MOVIE_MAKER_RUNS_DIR``. In a git worktree they resolve to the main
checkout's ``data/`` so every worktree sees the same locks.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from src.core import config

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------ job table

@dataclass(frozen=True)
class JobSpec:
    memory_gb: float            # resident memory the job is expected to hold
    exclusive: bool = False     # at most one of this type on the machine
    cpu_slots: int = 0          # CPU-bound jobs reserve cores instead of memory
    note: str = ""


# One table. Memory numbers are measured resident sizes on the 64 GB M3 Max.
JOB_TYPES: Dict[str, JobSpec] = {
    "ace": JobSpec(23.0, exclusive=True, note="ACE-Step MLX server (DiT + 1.7B LM)"),
    "captioner": JobSpec(27.0, exclusive=True, note="Qwen4 35B-A3B vision model in this machine's Splash server (src/curate/captions.py)"),
    "f5": JobSpec(4.0, note="F5-TTS voice model, resident while a VoiceSynthesizer holds it"),
    "whisper": JobSpec(3.0, note="mlx-whisper transcription (src/audio/transcribe.py)"),
    "ffmpeg": JobSpec(0.5, cpu_slots=4, note="CPU-bound encode, budgeted in CPU slots (override with cpu_slots=)"),
}

DEFAULT_MEMORY_BUDGET_GB = 48.0
DEFAULT_WAIT_TIMEOUT_SEC = 3600.0


def memory_budget_gb() -> float:
    return float(os.environ.get("MOVIE_MAKER_MEM_BUDGET_GB", DEFAULT_MEMORY_BUDGET_GB))


def cpu_slot_budget() -> int:
    return max(1, int(os.environ.get("MOVIE_MAKER_CPU_SLOTS", os.cpu_count() or 4)))


def lock_dir() -> Path:
    return Path(os.environ.get("MOVIE_MAKER_LOCK_DIR") or config.LOCK_DIR)


def runs_dir() -> Path:
    return Path(os.environ.get("MOVIE_MAKER_RUNS_DIR") or config.RUNS_DIR)


# ------------------------------------------------------------------------ helpers

def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _pid_alive(pid: int) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def _read_json(path: Path) -> Optional[dict]:
    try:
        d = json.loads(path.read_text())
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def _age(started_ts: Optional[float]) -> str:
    if not started_ts:
        return "?"
    s = max(0, int(time.time() - float(started_ts)))
    if s < 90:
        return f"{s}s"
    if s < 5400:
        return f"{s // 60}m"
    return f"{s / 3600:.1f}h"


def describe_holder(h: dict) -> str:
    """One line naming who holds a lease or lock, for logs and error messages."""
    bits = [f"pid {h.get('pid')}", f"job {h.get('kind')}"]
    if h.get("run_id"):
        bits.append(f"run {h['run_id']}")
    bits.append(f"for {_age(h.get('started_ts'))} (since {h.get('started_at', '?')})")
    out = ", ".join(bits)
    if h.get("description"):
        out += f": {h['description']}"
    if h.get("command"):
        out += f" [{h['command']}]"
    return out


class JobBusy(RuntimeError):
    """The budget or an exclusive slot is taken. ``holders`` lists the leases that block the request."""

    def __init__(self, message: str, kind: str, holders: List[dict]):
        super().__init__(message)
        self.kind, self.holders = kind, holders


@contextlib.contextmanager
def _global_lock(d: Path) -> Iterator[None]:
    d.mkdir(parents=True, exist_ok=True)
    fd = os.open(d / "_global.lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)  # closing drops the flock


def _lock_is_held(path: Path) -> bool:
    """True when some open file description holds a flock on ``path`` (a shared probe fails against LOCK_EX)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


# ------------------------------------------------------------------------ leases

class Lease:
    """A held job slot. Release it with ``release()`` (idempotent); a crash releases it through the kernel."""

    def __init__(self, kind: str, path: Path, fd: int, data: dict, excl_fd: Optional[int], sidecar: Optional[Path]):
        self.kind, self.path, self.data = kind, path, data
        self._fd, self._excl_fd, self._sidecar = fd, excl_fd, sidecar
        self._refs = 1
        self._done = False

    def release(self) -> None:
        with _PROC_LOCK:
            self._refs -= 1
            if self._refs > 0 or self._done:
                return
            self._done = True
            if _EXCL_HELD.get(self.kind) is self:
                del _EXCL_HELD[self.kind]
        with contextlib.suppress(OSError):
            self.path.unlink()
        os.close(self._fd)
        if self._excl_fd is not None:
            if self._sidecar is not None:
                with contextlib.suppress(OSError):
                    self._sidecar.unlink()  # before the unlock, so the next holder's sidecar is never removed
            os.close(self._excl_fd)

    def __enter__(self) -> "Lease":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


_PROC_LOCK = threading.Lock()
_EXCL_HELD: Dict[str, Lease] = {}   # exclusive leases this process holds, so nested ``job("ace")`` calls re-enter


def _live_leases(d: Path) -> List[dict]:
    """Leases of live holders. Dead ones (pid gone, or file no longer locked) are deleted. Call under the global lock."""
    out: List[dict] = []
    ldir = d / "leases"
    if not ldir.is_dir():
        return out
    for f in sorted(ldir.glob("*.json")):
        data = _read_json(f) or {}
        if _pid_alive(int(data.get("pid", 0) or 0)) and _lock_is_held(f):
            data["_path"] = str(f)
            out.append(data)
        else:
            with contextlib.suppress(OSError):
                f.unlink()
    return out


def _try_acquire(kind: str, spec: JobSpec, mem: float, cpu: int, meta: dict) -> Tuple[Optional[Lease], List[dict], str]:
    """One attempt. Returns (lease, blockers, reason). Exactly one of lease / blockers is non-empty."""
    d = lock_dir()
    (d / "leases").mkdir(parents=True, exist_ok=True)
    with _global_lock(d):
        live = _live_leases(d)
        used_mem = sum(float(x.get("memory_gb", 0)) for x in live)
        used_cpu = sum(int(x.get("cpu_slots", 0)) for x in live)
        if used_mem + mem > memory_budget_gb() + 1e-9:
            blockers = sorted((x for x in live if float(x.get("memory_gb", 0)) > 0), key=lambda x: -float(x["memory_gb"]))
            return None, blockers, (f"memory budget: {used_mem:g} GB in use + {mem:g} GB requested "
                                    f"exceeds {memory_budget_gb():g} GB")
        if used_cpu + cpu > cpu_slot_budget():
            blockers = sorted((x for x in live if int(x.get("cpu_slots", 0)) > 0), key=lambda x: -int(x["cpu_slots"]))
            return None, blockers, f"CPU slots: {used_cpu} in use + {cpu} requested exceeds {cpu_slot_budget()}"
        excl_fd: Optional[int] = None
        sidecar: Optional[Path] = None
        if spec.exclusive:
            excl_fd = os.open(d / f"{kind}.lock", os.O_RDWR | os.O_CREAT, 0o644)
            try:
                fcntl.flock(excl_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(excl_fd)
                holder = _read_json(d / f"{kind}.lock.json") or {"kind": kind, "pid": "unknown"}
                same = [x for x in live if x.get("kind") == kind]
                return None, same or [holder], f"{kind} is exclusive and already running"
            sidecar = d / f"{kind}.lock.json"
        lease_id = f"{kind}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        data = {"lease_id": lease_id, "kind": kind, "pid": os.getpid(), "memory_gb": mem, "cpu_slots": cpu,
                "exclusive": spec.exclusive, "started_at": _now_iso(), "started_ts": time.time(), **meta}
        path = d / "leases" / f"{lease_id}.json"
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.write(fd, json.dumps(data, indent=1).encode())
        if sidecar is not None:
            _write_json_atomic(sidecar, data)
        return Lease(kind, path, fd, data, excl_fd, sidecar), [], ""


def acquire(kind: str, description: str = "", *, wait: bool = True, timeout: Optional[float] = DEFAULT_WAIT_TIMEOUT_SEC,
            poll: float = 2.0, log_every: float = 30.0, memory_gb: Optional[float] = None,
            cpu_slots: Optional[int] = None, command: Optional[str] = None) -> Lease:
    """Take a slot for job type ``kind``. Waits (logging the holder every ``log_every`` seconds) until it fits or
    ``timeout`` passes, or raises ``JobBusy`` at once with ``wait=False``. ``timeout=None`` waits forever.

    Re-entrant for exclusive types within one process: a nested ``acquire("ace")`` shares the outer lease."""
    if kind not in JOB_TYPES:
        raise ValueError(f"unknown job type {kind!r}; known: {', '.join(sorted(JOB_TYPES))}")
    spec = JOB_TYPES[kind]
    mem = float(spec.memory_gb if memory_gb is None else memory_gb)
    cpu = int(spec.cpu_slots if cpu_slots is None else cpu_slots)
    cpu = min(cpu, cpu_slot_budget())
    if mem > memory_budget_gb():
        raise ValueError(f"job {kind} needs {mem:g} GB but the whole memory budget is {memory_budget_gb():g} GB")
    with _PROC_LOCK:
        held = _EXCL_HELD.get(kind)
        if held is not None:
            held._refs += 1
            return held
    meta = {"description": description, "run_id": os.environ.get("MOVIE_MAKER_RUN_ID"),
            "command": command or " ".join(shlex.quote(a) for a in sys.argv)}
    start = time.monotonic()
    next_log = 0.0
    while True:
        lease, blockers, reason = _try_acquire(kind, spec, mem, cpu, meta)
        if lease is not None:
            if spec.exclusive:
                with _PROC_LOCK:
                    _EXCL_HELD[kind] = lease
            if time.monotonic() - start > 1:
                logger.info("job %s acquired after %.0fs", kind, time.monotonic() - start)
            return lease
        who = "; ".join(describe_holder(h) for h in blockers) or "unknown holder"
        waited = time.monotonic() - start
        msg = f"cannot start job {kind}: {reason}. Held by: {who}"
        if not wait:
            raise JobBusy(msg, kind, blockers)
        if timeout is not None and waited >= timeout:
            raise JobBusy(f"{msg} (gave up after {waited:.0f}s)", kind, blockers)
        if waited >= next_log:
            logger.warning("waiting for job %s (%.0fs so far): %s", kind, waited, msg)
            next_log = waited + log_every
        time.sleep(poll if timeout is None else max(0.05, min(poll, timeout - waited)))


@contextlib.contextmanager
def job(kind: str, description: str = "", **kw) -> Iterator[Lease]:
    """``with job("ace", description="..."):`` hold a slot for the block. Keywords: see ``acquire``."""
    lease = acquire(kind, description, **kw)
    try:
        yield lease
    finally:
        lease.release()


def list_leases() -> List[dict]:
    """Live leases (dead ones are removed as a side effect)."""
    d = lock_dir()
    if not d.exists():
        return []
    with _global_lock(d):
        return _live_leases(d)


def usage() -> dict:
    live = list_leases()
    return {"memory_gb": sum(float(x.get("memory_gb", 0)) for x in live), "memory_budget_gb": memory_budget_gb(),
            "cpu_slots": sum(int(x.get("cpu_slots", 0)) for x in live), "cpu_budget": cpu_slot_budget()}


# ------------------------------------------------------------------------ run registry

_PS_LINE = re.compile(r"^\s*(\w{3}\s+\w{3}\s+\d+\s+\d\d:\d\d:\d\d\s+\d{4})\s+(.*)$")


def ps_identity(pid: int) -> Optional[Tuple[str, str]]:
    """(start time, command line) of ``pid`` from ``ps -o lstart=,command=``, or None when it does not exist."""
    try:
        r = subprocess.run(["ps", "-o", "lstart=,command=", "-p", str(pid)], capture_output=True, text=True,
                           env={**os.environ, "LC_ALL": "C"}, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    m = _PS_LINE.match(r.stdout.strip("\n")) if r.returncode == 0 else None
    return (re.sub(r"\s+", " ", m.group(1)), m.group(2).strip()) if m else None


def group_members(pgid: int) -> List[int]:
    """Pids in process group ``pgid`` that are not zombies."""
    try:
        r = subprocess.run(["ps", "-A", "-o", "pid=,pgid=,stat="], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    out = []
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] == str(pgid) and not parts[2].startswith("Z"):
            out.append(int(parts[0]))
    return out


def _reclaim_terminal(old_pgrp: int) -> None:
    """A foreground command that moves itself to a new process group would stop receiving Ctrl-C and be stopped on
    terminal reads. When it was the terminal's foreground group, make the new group the foreground one."""
    try:
        tty = os.open("/dev/tty", os.O_RDWR)
    except OSError:
        return
    try:
        if os.tcgetpgrp(tty) == old_pgrp:
            prev = signal.signal(signal.SIGTTOU, signal.SIG_IGN)
            try:
                os.tcsetpgrp(tty, os.getpgrp())
            finally:
                signal.signal(signal.SIGTTOU, prev)
    except OSError:
        pass
    finally:
        os.close(tty)


def become_group_leader() -> bool:
    """Make this process the leader of its own process group (so its children inherit the group), unless it
    already is. Returns whether it leads its group now. ``MOVIE_MAKER_NO_SETPGID=1`` opts out."""
    if os.environ.get("MOVIE_MAKER_NO_SETPGID"):
        return os.getpgrp() == os.getpid()
    if os.getpgrp() == os.getpid():
        return True
    old = os.getpgrp()
    try:
        os.setpgid(0, 0)
    except OSError:  # a session leader cannot move; the run is then stopped by pid only
        return False
    _reclaim_terminal(old)
    return True


@dataclass
class RunInfo:
    run_id: str
    path: Path
    data: dict


@contextlib.contextmanager
def register_run(name: str, command: Optional[str] = None) -> Iterator[RunInfo]:
    """Record this process in ``<runs dir>/active/<run_id>.json`` for the length of the block.

    Makes the process its own group leader first. SIGTERM raises ``SystemExit`` so ``finally`` blocks (lease
    release, run file removal) run when ``movie-maker jobs stop`` ends the run."""
    leader = become_group_leader()
    pid = os.getpid()
    run_id = f"{re.sub(r'[^A-Za-z0-9_-]', '_', name)}-{datetime.now().strftime('%Y%m%dT%H%M%S')}-{pid}"
    ident = ps_identity(pid) or ("", "")
    data = {"run_id": run_id, "name": name, "pid": pid, "pgid": os.getpgrp(), "own_group": leader,
            "command": command or " ".join(shlex.quote(a) for a in sys.argv), "proc_start": ident[0],
            "proc_command": ident[1], "cwd": os.getcwd(), "started_at": _now_iso(), "started_ts": time.time()}
    adir = runs_dir() / "active"
    adir.mkdir(parents=True, exist_ok=True)
    path = adir / f"{run_id}.json"
    _write_json_atomic(path, data)
    prev_env = os.environ.get("MOVIE_MAKER_RUN_ID")
    os.environ["MOVIE_MAKER_RUN_ID"] = run_id
    prev_handler = None
    if threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL:
        def _on_term(signum, frame):
            raise SystemExit(128 + signum)
        prev_handler = signal.signal(signal.SIGTERM, _on_term)
    try:
        yield RunInfo(run_id, path, data)
    finally:
        if prev_handler is not None:
            signal.signal(signal.SIGTERM, prev_handler)
        if prev_env is None:
            os.environ.pop("MOVIE_MAKER_RUN_ID", None)
        else:
            os.environ["MOVIE_MAKER_RUN_ID"] = prev_env
        with contextlib.suppress(OSError):
            path.unlink()


def _run_is_ours(rec: dict) -> bool:
    """The recorded pid still names the process that registered (guards against pid reuse)."""
    if not _pid_alive(int(rec.get("pid", 0) or 0)):
        return False
    ident = ps_identity(int(rec["pid"]))
    if ident is None:
        return False
    return ident[0] == rec.get("proc_start") and ident[1] == rec.get("proc_command")


def list_runs(prune: bool = True) -> List[dict]:
    """Active registered runs. Records whose process is gone or was replaced by another command are pruned."""
    adir = runs_dir() / "active"
    out: List[dict] = []
    if not adir.is_dir():
        return out
    for f in sorted(adir.glob("*.json")):
        rec = _read_json(f)
        if rec and _run_is_ours(rec):
            out.append(rec)
        elif prune:
            with contextlib.suppress(OSError):
                f.unlink()
    return out


class StopRefused(RuntimeError):
    """The run cannot be stopped safely (unknown, already gone, or the pid no longer belongs to that command)."""


STOP_GRACE_SEC = 30.0       # a run gives its model's memory back before it ends, and a hard kill can strand GPU memory


def stop_run(run_id: str, grace: float = STOP_GRACE_SEC, poll: float = 0.2) -> str:
    """SIGTERM the run's process group, then SIGKILL it after ``grace`` seconds. Only that group is signalled."""
    adir = runs_dir() / "active"
    matches = sorted(adir.glob(f"{run_id}*.json")) if adir.is_dir() else []
    exact = [m for m in matches if m.stem == run_id]
    matches = exact or matches
    if not matches:
        raise StopRefused(f"no active run {run_id!r} (see `movie-maker jobs list`)")
    if len(matches) > 1:
        raise StopRefused(f"{run_id!r} matches several runs: {', '.join(m.stem for m in matches)}")
    f = matches[0]
    rec = _read_json(f) or {}
    pid, pgid = int(rec.get("pid", 0) or 0), int(rec.get("pgid", 0) or 0)
    if not _pid_alive(pid):
        f.unlink(missing_ok=True)
        raise StopRefused(f"run {f.stem}: pid {pid} is already gone; removed its record")
    if not _run_is_ours(rec):
        raise StopRefused(f"run {f.stem}: pid {pid} now belongs to a different command "
                          f"(recorded {rec.get('proc_command')!r}); refusing, the record is stale")
    try:
        actual = os.getpgid(pid)
    except ProcessLookupError:
        f.unlink(missing_ok=True)
        raise StopRefused(f"run {f.stem}: pid {pid} is already gone; removed its record")
    if actual != pgid:
        raise StopRefused(f"run {f.stem}: pid {pid} is now in process group {actual}, recorded {pgid}; refusing")
    if pgid in (0, 1) or pgid == os.getpgrp():
        raise StopRefused(f"run {f.stem}: process group {pgid} is not safe to signal from here")
    group = bool(rec.get("own_group")) and pgid == pid

    def alive() -> bool:
        return bool(group_members(pgid)) if group else _pid_alive(pid) and not _is_zombie(pid)

    def send(sig: int) -> None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pgid, sig) if group else os.kill(pid, sig)

    target = f"process group {pgid}" if group else f"pid {pid} only (it never led its own group)"
    send(signal.SIGTERM)
    deadline = time.monotonic() + grace
    while alive() and time.monotonic() < deadline:
        time.sleep(poll)
    killed = False
    if alive():
        killed = True
        send(signal.SIGKILL)
        deadline = time.monotonic() + 5
        while alive() and time.monotonic() < deadline:
            time.sleep(poll)
    f.unlink(missing_ok=True)
    state = "still running after SIGKILL" if alive() else ("killed with SIGKILL" if killed else "stopped")
    return f"run {f.stem}: {target} {state}"


def _is_zombie(pid: int) -> bool:
    try:
        r = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.stdout.strip().startswith("Z")
