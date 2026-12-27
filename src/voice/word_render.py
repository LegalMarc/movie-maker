"""Render one word (or respelling) in the cloned voice inside a carrier phrase.

Short, cached and loudness-normalized, so the review page's Pronunciation tab can play it
instantly and compare alternatives at equal volume.
"""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from src.core.config import CACHE_DIR, VOICE_SAMPLE_DIR
from src.voice.lexicon import Entry
from src.voice.synthesizer import VoiceSynthesizer, split_sentences

DEFAULT_CARRIER = "We were in {word}, and it was lovely."
TARGET_LUFS = -20.0


@dataclass
class WordRender:
    path: Path
    duration: float
    cached: bool


def default_voice_sample() -> Optional[Path]:
    """The default reference recording: first match in a fixed (sorted) order, so adding a new sample never
    silently changes the voice. Choose another explicitly with the manifest ``voice: {reference: <file>}``."""
    for pat in ("*.wav", "*.m4a", "*.mp3", "*.aac"):
        hit = next(iter(sorted(Path(VOICE_SAMPLE_DIR).glob(pat))), None)
        if hit:
            return hit
    return None


def carrier_text(entry_or_respelling: Union[Entry, str], carrier: str = DEFAULT_CARRIER) -> str:
    """The text sent to the model: the carrier with ``{word}`` replaced by the respelling
    (an Entry's respelling, falling back to its written word)."""
    if isinstance(entry_or_respelling, Entry):
        word = entry_or_respelling.respelling or entry_or_respelling.word
    else:
        word = str(entry_or_respelling)
    if "{word}" not in carrier:
        raise ValueError("carrier must contain {word}")
    return carrier.replace("{word}", word)


def normalize_loudness(src: Path, dst: Path, lufs: float = TARGET_LUFS) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-af", f"loudnorm=I={lufs}:TP=-1.5:LRA=11",
                    "-ar", "44100", "-ac", "2", str(dst)], check=True, capture_output=True)


def render_word(entry_or_respelling: Union[Entry, str], carrier: str = DEFAULT_CARRIER, out_path: Optional[Path] = None,
                synth: Optional[VoiceSynthesizer] = None, voice_sample: Optional[Path] = None) -> WordRender:
    """Render ``carrier`` with the word's respelling in the cloned voice and write it to ``out_path``.

    The carrier is NOT passed through the lexicon (the respelling is already substituted), so what
    you hear is exactly the candidate text. Output is a 44.1 kHz stereo wav at about -20 LUFS.
    Results are cached by spoken text and voice settings under ``<cache>/voiceover/words``.
    """
    synth = synth or VoiceSynthesizer(CACHE_DIR)
    sample = Path(voice_sample) if voice_sample else default_voice_sample()
    spoken = carrier_text(entry_or_respelling, carrier)
    wdir = synth.cache_dir / "words"
    wdir.mkdir(exist_ok=True)
    ref = synth._ref_key() if sample else "say"
    key = hashlib.md5(f"{spoken}|{synth.settings.sample_signature()}|{synth.settings.pause_sec}|{ref}".encode()).hexdigest()[:16]
    cached_path = wdir / f"w_{key}.wav"
    cached = cached_path.exists() and cached_path.stat().st_size > 1000
    if not cached:
        import numpy as np
        import soundfile as sf

        parts = []
        pause = None
        for sentence in split_sentences(spoken):
            data, sr = sf.read(str(synth._sentence_wav(sentence, sample)), dtype="float32", always_2d=True)
            parts.append(data)
            pause = np.zeros((int(sr * synth.settings.pause_sec), data.shape[1]), dtype=np.float32)
            parts.append(pause)
        raw = wdir / f"raw_{key}.wav"
        sf.write(str(raw), np.concatenate(parts[:-1] if len(parts) > 1 else parts), 44100)
        normalize_loudness(raw, cached_path)
        raw.unlink(missing_ok=True)
    duration = synth._get_audio_duration(cached_path)
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(out_path.name + ".tmp")
        tmp.write_bytes(cached_path.read_bytes())
        tmp.replace(out_path)  # atomic: the page never sees a half-written wav
    return WordRender(out_path or cached_path, duration, cached)
