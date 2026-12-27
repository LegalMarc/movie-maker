"""File-request protocol between the review page and the voice engine (no server).

The page writes ``<project>/review/pron_requests/<id>.json``::

    {"id": "...", "word": "Vila Verde", "respelling": "Veeluh vayrd", "carrier": "... {word} ..."}

The watcher renders ``<project>/review/pron_audio/<id>.wav`` in the cloned voice and then writes
``<project>/review/pron_audio/<id>.json``::

    {"id": "...", "status": "done" | "error", "duration": 3.1, "message": ""}

The status file is written last, so the page can poll for it. Requests are debounced (a request
file must be unchanged for ``debounce_sec``), handled one at a time, and the latest content of an
id wins. The renderer is injected so tests do not need the model; the real one keeps F5 warm.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable, Optional

from src.core.request_watch import RequestWatcher, atomic_json
from src.voice.word_render import DEFAULT_CARRIER

logger = logging.getLogger(__name__)

#: renderer(request, out_wav_path) -> duration_sec. Raises on failure.
Renderer = Callable[[dict, Path], float]


class PronWatcher(RequestWatcher):
    def __init__(self, project_dir: Path, renderer: Renderer, poll_sec: float = 0.3, debounce_sec: float = 0.4):
        self.project_dir = Path(project_dir)
        self.audio_dir = self.project_dir / "review" / "pron_audio"
        self.renderer = renderer
        super().__init__(self.project_dir / "review" / "pron_requests", self.audio_dir, poll_sec, debounce_sec)

    def handle(self, req: Path) -> dict:
        st = req.stat()
        rid = req.stem
        result = {"id": rid, "status": "error", "duration": 0.0, "message": ""}
        try:
            data = json.loads(req.read_text(encoding="utf-8"))
            rid = str(data.get("id") or req.stem)
            result["id"] = rid
            word = str(data.get("word") or "")
            resp = str(data.get("respelling") or word)
            if not resp.strip():
                raise ValueError("request has neither respelling nor word")
            carrier = str(data.get("carrier") or DEFAULT_CARRIER)
            if "{word}" not in carrier:
                carrier = DEFAULT_CARRIER
            out_wav = self.audio_dir / f"{req.stem}.wav"
            duration = self.renderer({"id": rid, "word": word, "respelling": resp, "carrier": carrier}, out_wav)
            result.update(status="done", duration=round(float(duration), 3), message="")
        except Exception as exc:  # report to the page instead of dying
            logger.warning("pron request %s failed: %s", req.name, exc)
            result.update(status="error", message=str(exc))
        atomic_json(self.audio_dir / f"{req.stem}.json", result)
        self.mark_handled(req, st)
        return result


def make_f5_renderer(project_dir: Path, voice_sample: Optional[Path] = None) -> Renderer:
    """The real renderer: one warm VoiceSynthesizer (F5 stays loaded) using the project's voice settings."""
    from src.core.config import CACHE_DIR
    from src.voice.synthesizer import VoiceSynthesizer
    from src.voice.word_render import render_word

    synth = VoiceSynthesizer(CACHE_DIR, project_dir=project_dir)

    def render(request: dict, out_wav: Path) -> float:
        return render_word(request["respelling"], request["carrier"], out_wav, synth=synth, voice_sample=voice_sample).duration

    return render
