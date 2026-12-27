"""Local speech recognition with word timestamps (Apple Silicon, MLX Whisper).

Public interface (other streams code against it)::

    transcribe(path, start=None, end=None, language=None) -> Transcript
    transcribe_all(paths, ...) -> {path: Transcript}

``Transcript`` carries the detected ``language`` and ``segments``; each ``Segment`` has
``start``/``end`` (seconds in the SOURCE file, also when a range was requested),
``text``, ``avg_logprob``, ``no_speech_prob`` and ``words`` (``Word(start, end, text, prob)``).

Everything is cached under ``data/cache/transcripts`` keyed by absolute path, size, mtime,
the requested range, the language hint and the model. Files with no audio stream or with
near-silent audio return an empty transcript without running the model (Whisper
hallucinates on silence). The model is ``mlx-community/whisper-large-v3-turbo`` by default
(``MOVIE_MAKER_WHISPER_MODEL`` overrides it); the cached Hugging Face snapshot is used
directly so no network is needed once it is downloaded.

Whisper still hallucinates on wind, music and room tone, so every segment keeps its
confidence numbers and ``Transcript.speech_segments()`` filters on them.
"""

from __future__ import annotations

import glob
import hashlib
import json
import logging
import os
import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Union

from src.core.config import CACHE_DIR

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv("MOVIE_MAKER_WHISPER_MODEL", "mlx-community/whisper-large-v3-turbo")
CACHE_VERSION = 1
SILENCE_MAX_DB = -48.0  # peak below this: nothing to transcribe

#: Lines Whisper emits on non-speech audio. A lone segment matching one of these is dropped.
_HALLUCINATIONS = {
    "thank you", "thank you.", "thanks for watching", "thanks for watching!", "you", "bye", "bye.",
    "obrigado", "obrigado.", "obrigada", "obrigada.", "legendas pela comunidade amara.org",
    "subtitles by the amara.org community",
}


@dataclass
class Word:
    start: float
    end: float
    text: str
    prob: float = 1.0


@dataclass
class Segment:
    start: float
    end: float
    text: str
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    words: List[Word] = field(default_factory=list)

    @property
    def confident(self) -> bool:
        """Heuristic: this segment is probably real speech, not a hallucination on noise."""
        if self.no_speech_prob > 0.5 or self.avg_logprob < -1.0:
            return False
        return self.text.strip().lower() not in _HALLUCINATIONS


@dataclass
class Transcript:
    language: Optional[str]
    segments: List[Segment] = field(default_factory=list)
    model: str = DEFAULT_MODEL
    source: str = ""
    start: Optional[float] = None
    end: Optional[float] = None
    audible: bool = True  # False when the file had no audio or only silence (model not run)
    gated: bool = False   # only the speech windows found by audio.speech_gate were transcribed (see transcribe_speech)

    @property
    def text(self) -> str:
        return " ".join(s.text.strip() for s in self.segments).strip()

    def speech_segments(self, min_prob: float = 0.5) -> List[Segment]:
        """Segments that look like real speech (``no_speech_prob`` below the bound, plausible log-prob)."""
        return [s for s in self.segments if s.no_speech_prob <= min_prob and s.confident]

    def words(self) -> List[Word]:
        return [w for s in self.segments for w in s.words]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Transcript":
        segs = [Segment(**{**s, "words": [Word(**w) for w in s.get("words", [])]}) for s in d.get("segments", [])]
        return cls(language=d.get("language"), segments=segs, model=d.get("model", DEFAULT_MODEL), source=d.get("source", ""),
                   start=d.get("start"), end=d.get("end"), audible=d.get("audible", True), gated=d.get("gated", False))


# ------------------------------------------------------------------------ cache

#: set to 1 and ``transcribe`` serves the cache only: a miss gives an empty transcript and loads no model, caches nothing.
CACHE_ONLY_ENV = "MOVIE_MAKER_ASR_CACHE_ONLY"


def cache_dir() -> Path:
    d = Path(CACHE_DIR) / "transcripts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_key(path: Union[str, Path], start: Optional[float], end: Optional[float], language: Optional[str],
              model: str = DEFAULT_MODEL) -> str:
    p = Path(path).resolve()
    st = p.stat()
    parts = (CACHE_VERSION, str(p), st.st_size, st.st_mtime_ns, None if start is None else round(start, 3),
             None if end is None else round(end, 3), language or "auto", model)
    return hashlib.sha1(json.dumps(parts).encode()).hexdigest()[:24]


def is_cached(path: Union[str, Path], start: Optional[float] = None, end: Optional[float] = None,
              language: Optional[str] = None, model: str = DEFAULT_MODEL) -> bool:
    """True when ``transcribe(path, start, end, language, model)`` would be served from the cache. Never computes."""
    try:
        return (cache_dir() / f"{cache_key(path, start, end, language, model)}.json").exists()
    except OSError:
        return False


# ------------------------------------------------------------------- audio prep

def _run(cmd: List[str], timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def has_audio_stream(path: Union[str, Path]) -> bool:
    r = _run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(path)])
    return r.returncode == 0 and bool(r.stdout.strip())


def _peak_db(wav: Path) -> Optional[float]:
    r = _run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(wav), "-af", "volumedetect", "-f", "null", "-"])
    m = re.search(r"max_volume:\s*(-?[\d.]+) dB", r.stderr)
    return float(m.group(1)) if m else None


def _extract_wav(path: Path, out: Path, start: Optional[float], end: Optional[float]) -> bool:
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    if end is not None:
        cmd += ["-t", f"{max(0.0, end - (start or 0.0)):.3f}"]
    cmd += ["-i", str(path), "-vn", "-ac", "1", "-ar", "16000", str(out)]
    return _run(cmd).returncode == 0 and out.exists() and out.stat().st_size > 1000


def _model_ref(model: str) -> str:
    """Prefer the local Hugging Face snapshot (no network) when the repo is already cached."""
    if os.path.isdir(model):
        return model
    root = os.path.expanduser("~/.cache/huggingface/hub/models--" + model.replace("/", "--") + "/snapshots/*")
    hits = sorted(h for h in glob.glob(root) if os.path.exists(os.path.join(h, "config.json")))
    return hits[-1] if hits else model


# -------------------------------------------------------------------- transcribe

def load_cached(path: Union[str, Path], start: Optional[float] = None, end: Optional[float] = None,
                language: Optional[str] = None, model: str = DEFAULT_MODEL) -> Optional[Transcript]:
    """The cached transcript of ``path`` or None. Never runs the model, never writes the cache."""
    try:
        cfile = cache_dir() / f"{cache_key(Path(path), start, end, language, model)}.json"
        return Transcript.from_dict(json.loads(cfile.read_text())) if cfile.exists() else None
    except Exception:
        return None


def _run_model(wav: Path, language: Optional[str], model: str) -> dict:
    import mlx_whisper
    from src.core.jobs import job

    with job("whisper", description=f"transcribe {wav.name} ({model})"):  # memory budget, see src/core/jobs.py
        return mlx_whisper.transcribe(
            str(wav), path_or_hf_repo=_model_ref(model), word_timestamps=True, language=language,
            condition_on_previous_text=False, hallucination_silence_threshold=2.0, verbose=None)


def _from_result(res: dict, offset: float, model: str, source: str, start, end) -> Transcript:
    segs: List[Segment] = []
    for s in res.get("segments", []):
        words = [Word(round(float(w["start"]) + offset, 3), round(float(w["end"]) + offset, 3), w["word"].strip(), round(float(w.get("probability", 1.0)), 3))
                 for w in s.get("words", []) if w.get("word", "").strip()]
        text = s.get("text", "").strip()
        if not text:
            continue
        segs.append(Segment(round(float(s["start"]) + offset, 3), round(float(s["end"]) + offset, 3), text,
                            round(float(s.get("avg_logprob", 0.0)), 3), round(float(s.get("no_speech_prob", 0.0)), 4), words))
    return Transcript(language=res.get("language"), segments=segs, model=model, source=source, start=start, end=end)


def transcribe(path: Union[str, Path], start: Optional[float] = None, end: Optional[float] = None,
               language: Optional[str] = None, model: str = DEFAULT_MODEL, use_cache: bool = True) -> Transcript:
    """Transcribe ``path`` (audio or video), optionally only ``[start, end]`` seconds.

    Timestamps are always in the source file's own timeline. ``language`` is a Whisper code
    ("en", "pt") or None to auto-detect. Results are cached on disk."""
    p = Path(path)
    key = cache_key(p, start, end, language, model)
    cfile = cache_dir() / f"{key}.json"
    if use_cache and cfile.exists():
        try:
            return Transcript.from_dict(json.loads(cfile.read_text()))
        except Exception:
            logger.warning("bad transcript cache %s, recomputing", cfile)

    tr = Transcript(language=language, model=model, source=str(p), start=start, end=end, audible=False)
    if os.environ.get(CACHE_ONLY_ENV, "").strip().lower() in ("1", "true", "yes"):
        return tr   # cache-only (the chapter preview): a miss is an empty transcript, not a model run, and is not cached as one
    if has_audio_stream(p):
        with tempfile.TemporaryDirectory(prefix="asr_") as td:
            wav = Path(td) / "in.wav"
            if _extract_wav(p, wav, start, end):
                peak = _peak_db(wav)
                if peak is None or peak > SILENCE_MAX_DB:
                    res = _run_model(wav, language, model)
                    tr = _from_result(res, float(start or 0.0), model, str(p), start, end)
                    tr.audible = True
    cfile.write_text(json.dumps(tr.to_dict()))
    return tr


def transcribe_windows(path: Union[str, Path], windows: Iterable[Iterable[float]], language: Optional[str] = None,
                       model: str = DEFAULT_MODEL, use_cache: bool = True) -> Transcript:
    """Transcribe only the given ``[start, end]`` windows and merge them into one transcript on the source timeline.

    Each window is its own cache entry (so a restart resumes at the next window). The model never sees the audio
    between windows."""
    parts = [transcribe(path, float(w[0]), float(w[1]), language, model, use_cache) for w in windows]
    segs = sorted((s for t in parts for s in t.segments), key=lambda s: s.start)
    langs = [t.language for t in parts if t.language]
    lang = max(set(langs), key=langs.count) if langs else language
    return Transcript(language=lang, segments=segs, model=model, source=str(path), audible=any(t.audible for t in parts), gated=True)


def transcribe_speech(path: Union[str, Path], windows: List[List[float]], whole_file: bool = False,
                      language: Optional[str] = None, model: str = DEFAULT_MODEL) -> Transcript:
    """Transcribe a file where the speech gate found speech, and only there.

    ``whole_file`` (the windows cover most of the clip) is a plain ``transcribe(path)``. Otherwise the windows are
    transcribed one by one and the merged result is stored under the whole-file cache key, so ``transcribe(path)``
    (what the dialogue planner calls) returns it without running the model. An existing whole-file entry is never
    overwritten."""
    if whole_file or not windows:
        return transcribe(path, language=language, model=model)
    key = cache_dir() / f"{cache_key(path, None, None, language, model)}.json"
    if key.exists():
        return transcribe(path, language=language, model=model)
    tr = transcribe_windows(path, windows, language, model)
    key.write_text(json.dumps(tr.to_dict()))
    return tr


def transcribe_all(paths: Iterable[Union[str, Path]], language: Optional[str] = None, model: str = DEFAULT_MODEL,
                   progress=None) -> Dict[str, Transcript]:
    """Transcribe every file (whole file) sequentially, in one process so the model loads once."""
    out: Dict[str, Transcript] = {}
    paths = [str(p) for p in paths]
    for i, p in enumerate(paths):
        try:
            out[p] = transcribe(p, language=language, model=model)
        except Exception as e:  # one bad file never blocks the batch
            logger.warning("transcription failed for %s: %s", p, e)
            out[p] = Transcript(language=None, model=model, source=p, audible=False)
        if progress:
            progress(i + 1, len(paths), p)
    return out
