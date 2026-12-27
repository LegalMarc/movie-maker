"""``movie-maker review watch``: serve the review page's requests from one process.

Two kinds of request files, both written by the page through the folder connection and answered here:

* ``review/pron_requests/<id>.json`` (pronunciation words) is rendered by ``voice.pron_watch.PronWatcher`` into
  ``review/pron_audio/<id>.wav`` and ``<id>.json``.
* ``review/preview_requests/<id>.json`` (chapter and shot previews) is rendered by ``PreviewWatcher`` into
  ``review/media/previews/<id>.mp4`` and ``<id>.json``::

      request  {"id": "cluster_3", "chapter": "cluster_3", "shot": 7, "asset": "IMG_1133.MOV", "height": 540, "requested_at": "ISO"}
      result   {"id": "cluster_3", "status": "running" | "done" | "error", "message": "", "output": "media/previews/cluster_3.mp4",
                "started_at": "ISO", "finished_at": "ISO", "duration_sec": 58.2, "seconds": 61.0, "notes": [...], "plan": {...}, "decisions": {...}}

  The result file is written first as ``running`` and last as ``done`` or ``error``; the video is complete before ``done`` is written.
  ``id`` is the request file's name without ``.json``: the chapter id, or ``<chapter>_s<N>`` for the shot N of a chapter.

One process handles one request at a time, whichever kind; the preview's ffmpeg work takes its slots from ``core.jobs`` like every
other render. The renderers are injected, so the tests do not need a model, ffmpeg or media.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from src.core.request_watch import RequestWatcher, atomic_json
from src.render.preview import PREVIEW_DIR, REQUESTS_DIR, SAFE_ID, PreviewError, PreviewRequest, parse_request

logger = logging.getLogger(__name__)

#: renderer(request, out_mp4) -> {"duration_sec": ..., "notes": [...], ...}; raises on failure.
PreviewRenderer = Callable[[PreviewRequest, Path], dict]


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


class PreviewWatcher(RequestWatcher):
    def __init__(self, project_dir: Path, renderer: PreviewRenderer, poll_sec: float = 0.3, debounce_sec: float = 0.6):
        self.project_dir = Path(project_dir)
        self.renderer = renderer
        super().__init__(self.project_dir / "review" / REQUESTS_DIR, self.project_dir / "review" / PREVIEW_DIR, poll_sec, debounce_sec)

    def handle(self, req: Path) -> dict:
        st = req.stat()
        rid = req.stem
        result: dict = {"id": rid, "status": "error", "message": ""}
        res_file = self.results_dir / f"{rid}.json"
        try:
            if not SAFE_ID.match(rid):
                raise PreviewError(f"bad request file name {req.name!r}")
            try:
                data = json.loads(req.read_text(encoding="utf-8"))
            except ValueError as e:
                raise PreviewError(f"the request is not valid JSON: {e}") from e
            if isinstance(data, dict) and isinstance(data.get("requested_at"), str):
                result["requested_at"] = data["requested_at"]      # an error answers the request that caused it, so the page can match it
            request = dataclasses.replace(parse_request(data, fallback_id=rid), id=rid)   # the file name names the result files
            started = _now()
            atomic_json(res_file, {"id": rid, "status": "running", "message": "", "started_at": started,
                                   "requested_at": request.requested_at, "chapter": request.chapter, "shot": request.shot})
            out = self.results_dir / f"{rid}.mp4"
            info = self.renderer(request, out)
            result = {"id": rid, "status": "done", "message": "", "output": f"{PREVIEW_DIR.as_posix()}/{rid}.mp4", "started_at": started,
                      "finished_at": _now(), "requested_at": request.requested_at, **info}
        except PreviewError as exc:
            logger.warning("preview request %s: %s", req.name, exc)
            result.update(status="error", message=str(exc))
        except Exception as exc:  # noqa: BLE001  report to the page instead of dying
            logger.exception("preview request %s failed", req.name)
            result.update(status="error", message=f"{type(exc).__name__}: {exc}")
        atomic_json(res_file, result)
        self.mark_handled(req, st)
        return result


class ReviewWatcher:
    """The pronunciation watcher and the preview watcher in one loop (either may be absent)."""

    def __init__(self, watchers, poll_sec: float = 0.3):
        self.watchers = [w for w in watchers if w is not None]
        self.poll_sec = poll_sec

    def process_pending(self) -> int:
        return sum(w.process_pending() for w in self.watchers)

    def run(self, stop: Optional[threading.Event] = None) -> None:
        stop = stop or threading.Event()
        while not stop.is_set():
            if not self.process_pending():
                stop.wait(self.poll_sec)
