"""File-request protocol between the review page and a renderer on this machine (no server).

The page writes ``<requests_dir>/<id>.json`` through the folder connection. A watcher answers in ``<results_dir>``, the status
file last, so the page can poll for it. Requests are debounced (a request file must be unchanged for ``debounce_sec``),
handled one at a time, oldest first, and the latest content of an id wins: a request is handled again when the file's
modification time or size changed. On start a request that already has a result file at least as new is treated as handled.

``PronWatcher`` (pronunciation words, ``src/voice/pron_watch.py``) and ``PreviewWatcher`` (chapter previews,
``src/editorial/watch.py``) are subclasses; ``ReviewWatcher`` serves both from one process.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def atomic_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


class RequestWatcher:
    def __init__(self, requests_dir: Path, results_dir: Path, poll_sec: float = 0.3, debounce_sec: float = 0.4):
        self.requests_dir = Path(requests_dir)
        self.results_dir = Path(results_dir)
        self.poll_sec = poll_sec
        self.debounce_sec = debounce_sec
        self._handled: Dict[str, Tuple[int, int]] = {}
        self.requests_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        # On start, treat requests that already have a newer result as handled
        for req in self.requests_dir.glob("*.json"):
            res = self.results_dir / req.name
            if res.exists() and res.stat().st_mtime_ns >= req.stat().st_mtime_ns:
                st = req.stat()
                self._handled[req.stem] = (st.st_mtime_ns, st.st_size)

    def pending(self) -> List[Path]:
        """Request files that changed since last handled and have been quiet for the debounce."""
        now = time.time()
        out = []
        for req in sorted(self.requests_dir.glob("*.json"), key=lambda p: p.stat().st_mtime_ns):
            st = req.stat()
            if self._handled.get(req.stem) == (st.st_mtime_ns, st.st_size):
                continue
            if now - st.st_mtime < self.debounce_sec:
                continue
            out.append(req)
        return out

    def handle(self, req: Path) -> dict:
        raise NotImplementedError

    def mark_handled(self, req: Path, st) -> None:
        self._handled[req.stem] = (st.st_mtime_ns, st.st_size)

    def process_pending(self) -> int:
        """Handle every ready request, one at a time, oldest first. Returns how many were handled."""
        n = 0
        for req in self.pending():
            self.handle(req)
            n += 1
        return n

    def run(self, stop: Optional[threading.Event] = None) -> None:
        logger.info("watching %s", self.requests_dir)
        stop = stop or threading.Event()
        while not stop.is_set():
            if not self.process_pending():
                stop.wait(self.poll_sec)
