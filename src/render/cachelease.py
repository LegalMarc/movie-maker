"""Cross-process leases on render cache files: who is reading a mezzanine family or a shot right now.

The render cache is shared. Shots and mezzanines are content addressed, so two plans, two projects or a render and a preview can read the
very same file. A lean render (``render.diskbudget``) deletes the shots and mezzanines it made once their join groups exist, and must
never delete a file another process is reading. The protocol is a ``flock`` per name under ``<job lock dir>/cache/``:

* a process that reads a mezzanine family or a shot takes the lease **shared** (``read``) for as long as it reads;
* a process that wants to delete takes it **exclusive without waiting** (``try_exclusive``); when any reader holds it, the answer is
  "not now" and the file stays (the next ``clean`` finds it).

The kernel drops a lease with its process, so a crash never blocks a delete for good. Names are file names of the cache, never paths.

The lock files are empty and stay until ``movie-maker clean`` prunes them (``prune``), and only when the job scheduler shows no render or
job running: unlinking a lock file while a process is about to open it would split one lease across two inodes. When the lock folder cannot
be used (no space, no permission) a reader goes on without a lease (it is logged) and a deleter does not delete: failing open for the one and
closed for the other keeps a full or broken disk from killing a render and from costing someone else a file.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import logging
import os
from pathlib import Path
from typing import Iterator, Tuple

logger = logging.getLogger(__name__)


def _path(kind: str, name: str) -> Path:
    from src.core import jobs

    d = jobs.lock_dir() / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{kind}_{hashlib.sha256(name.encode()).hexdigest()[:24]}.lock"


@contextlib.contextmanager
def read(kind: str, name: str) -> Iterator[None]:
    """Hold the lease shared while a file named ``name`` of ``kind`` ("mezz" family, "shot" file name) is read. Blocks only while a deleter
    holds it, which is the instant of an unlink. Fails open: when the lock folder cannot be used the read goes on without a lease."""
    try:
        fd = os.open(_path(kind, name), os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as e:
        logger.warning("no lease on %s %s (%s): reading without one", kind, name, e)
        yield
        return
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
        except OSError as e:
            logger.warning("no lease on %s %s (%s): reading without one", kind, name, e)
        yield
    finally:
        os.close(fd)        # closing drops the flock


@contextlib.contextmanager
def try_exclusive(kind: str, name: str) -> Iterator[bool]:
    """Yield True while this process holds the lease exclusively (nobody reads the file: it may be deleted), False at once when a reader
    holds it. The lease is released on exit. Fails closed: when the lock folder cannot be used it yields False, so nothing is deleted."""
    try:
        fd = os.open(_path(kind, name), os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as e:
        logger.warning("no lease on %s %s (%s): not deleting it", kind, name, e)
        yield False
        return
    got = False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            got = True
        except OSError:
            got = False
        yield got
    finally:
        os.close(fd)


def lease_files() -> list:
    """The lock files under the job lock folder."""
    from src.core import jobs

    d = jobs.lock_dir() / "cache"
    return sorted(d.glob("*.lock")) if d.is_dir() else []


def prune() -> Tuple[int, str]:
    """Remove the lease files, for ``movie-maker clean``. Only when the job scheduler shows nothing running (no registered render, iterate or
    other run and no job lease) and only a file nobody holds; otherwise nothing is removed and the reason is returned. Returns
    (files removed, reason it did not, or an empty string)."""
    from src.core import jobs

    try:
        busy = bool(jobs.list_runs()) or bool(jobs.list_leases())
    except Exception as e:  # noqa: BLE001  cannot tell: do not touch
        return 0, f"could not tell whether a render is running ({e})"
    if busy:
        return 0, "a render or another job is running"
    removed = 0
    for f in lease_files():
        try:
            fd = os.open(f, os.O_RDWR)
        except OSError:
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            f.unlink()
            removed += 1
        except OSError:
            pass
        finally:
            os.close(fd)
    return removed, ""


def held(kind: str, name: str) -> bool:
    """True when some process reads ``name`` right now (a probe, for tests and messages)."""
    with try_exclusive(kind, name) as got:
        return not got
