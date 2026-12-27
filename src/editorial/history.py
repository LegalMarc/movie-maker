"""Append-only history of the human's decisions (R8): nothing the owner decided is ever overwritten and lost.

Two copies of every distinct ``decisions.json`` that passes through this code:

* a file ``projects/<name>/review/history/decisions-<UTC yyyymmddThhmmssZ>-<sha8>.json`` holding the exact bytes
  (created exclusively, never rewritten, never pruned), and
* a row in ``edit.sqlite`` ``decisions_history`` (migration 4: UPDATE and DELETE are blocked by triggers) holding the
  exact text, its sha256 and the sha256 of the entry before it.

An entry is skipped when its sha equals the newest entry's, so ingesting the same file twice records it once. The
review page writes the same file names (and the same sha256 of the bytes) into ``review/history/`` before it overwrites
``decisions.json``, so a run of page saves and a run of ingests form one history.

The older ``review/decisions_r*.json`` copies and ``review/backups/`` (story.yaml backups) are kept as they are; this
module never touches them.
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

from src.editorial.db import now_iso

HISTORY_DIR = "history"
_NAME = re.compile(r"^decisions-(\d{8}T\d{6}Z)-([0-9a-f]{8})\.json$")


@dataclass
class HistoryResult:
    file: Optional[Path] = None        # the new history file, None when the sha equals the newest entry
    row_id: Optional[int] = None       # the new database row, None when the sha equals the newest row
    sha256: str = ""

    @property
    def recorded(self) -> bool:
        return self.file is not None or self.row_id is not None


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry_name(sha: str, when: Optional[datetime] = None) -> str:
    when = (when or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return f"decisions-{when:%Y%m%dT%H%M%SZ}-{sha[:8]}.json"


def history_dir(review_dir: Union[str, Path]) -> Path:
    return Path(review_dir) / HISTORY_DIR


def latest_entry(review_dir: Union[str, Path]) -> Optional[Path]:
    """The newest history file (names sort by their UTC stamp)."""
    d = history_dir(review_dir)
    if not d.is_dir():
        return None
    names = sorted(n for n in os.listdir(d) if _NAME.match(n))
    return d / names[-1] if names else None


def entries(review_dir: Union[str, Path]) -> list:
    d = history_dir(review_dir)
    return sorted(d / n for n in os.listdir(d) if _NAME.match(n)) if d.is_dir() else []


def archive_file(review_dir: Union[str, Path], data: bytes, when: Optional[datetime] = None) -> Optional[Path]:
    """Write ``data`` into ``review/history/`` unless the newest entry already holds the same sha. Never overwrites."""
    sha = sha256_of(data)
    last = latest_entry(review_dir)
    if last is not None and _NAME.match(last.name).group(2) == sha[:8]:
        return None
    d = history_dir(review_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / entry_name(sha, when)
    try:
        with open(path, "xb") as f:      # exclusive: an existing entry is never rewritten
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except FileExistsError:
        return None                       # same second and same sha: the very same content is already there
    return path


def latest_row(conn: sqlite3.Connection) -> Optional[sqlite3.Row]:
    return conn.execute("SELECT id, sha256 FROM decisions_history ORDER BY id DESC LIMIT 1").fetchone()


def record_row(conn: sqlite3.Connection, data: bytes, source: str, file_name: str = "") -> Optional[int]:
    """Append ``data`` to ``decisions_history`` unless the newest row holds the same sha."""
    sha = sha256_of(data)
    last = latest_row(conn)
    if last is not None and last["sha256"] == sha:
        return None
    cur = conn.execute(
        "INSERT INTO decisions_history(recorded_at, source, sha256, prev_sha256, bytes, file_name, content) VALUES (?,?,?,?,?,?,?)",
        (now_iso(), source, sha, last["sha256"] if last else None, len(data), file_name, data.decode("utf-8", errors="replace")))
    return int(cur.lastrowid)


def record(review_dir: Union[str, Path], conn: sqlite3.Connection, data: bytes, source: str, file_name: str = "",
           when: Optional[datetime] = None) -> HistoryResult:
    """Keep ``data`` in both places. Raises when a copy cannot be written, so the caller stops before it changes anything."""
    res = HistoryResult(sha256=sha256_of(data))
    res.file = archive_file(review_dir, data, when)
    res.row_id = record_row(conn, data, source, file_name)
    return res
