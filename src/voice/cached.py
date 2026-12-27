"""A narration voice that only reads the cache (the chapter preview must never synthesize).

``CachedVoice`` is a ``VoiceSynthesizer`` whose ``synthesize`` and ``synthesize_sentences`` answer from the files an earlier
render left in ``<cache>/voiceover``. It never loads F5 and never falls back to ``say``. For a chapter whose script text
changed since that render there is no file under the new hash: the newest earlier take of that chapter is used instead and
the chapter is listed in ``stale`` (the preview says so; the words may not match the page's text). A chapter with no take at
all is listed in ``missing`` and plays without narration.

``allow_asr = False`` stops ``director.sentences.time_sentences`` from running Whisper on a stale take, so sentence timing
falls back to the estimate.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.core.models import VoiceoverSegment
from src.voice import markup
from src.voice.synthesizer import VoiceSynthesizer, split_sentences

logger = logging.getLogger(__name__)

MIN_BYTES = 1000


class NarrationNotCached(RuntimeError):
    """A per-sentence take is not in the cache (the preview does not synthesize it)."""


class CachedVoice(VoiceSynthesizer):
    allow_asr = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stale: Dict[str, str] = {}     # segment id -> the older take that stands in for the current text
        self.missing: List[str] = []        # segment ids with no take at all

    # ----- whole chapters
    def _newest_take(self, segment_id: str) -> Optional[Path]:
        pat = re.compile(re.escape(segment_id) + r"_[0-9a-f]{8}\.wav")      # F5 takes only: never the *_say.wav fallback files
        hits = [f for f in self.cache_dir.glob(f"{segment_id}_*.wav") if pat.fullmatch(f.name) and f.stat().st_size > MIN_BYTES]
        return max(hits, key=lambda f: f.stat().st_mtime, default=None)

    def synthesize(self, segment: VoiceoverSegment, voice_sample_path: Optional[Path] = None) -> Optional[Path]:
        exact = self.cache_dir / f"{segment.segment_id}_{self.script_hash(self.spoken_text(segment.script_text))}.wav"
        take = exact if exact.exists() and exact.stat().st_size > MIN_BYTES else None
        if take is None:
            take = self._newest_take(segment.segment_id)
            if take is not None:
                self.stale[segment.segment_id] = take.name
                logger.warning("narration %s: the script changed since the last voice render; using the earlier take %s",
                               segment.segment_id, take.name)
        if take is None:
            if segment.segment_id not in self.missing:
                self.missing.append(segment.segment_id)
            from src.director.planner import estimate_vo_seconds   # the plan still needs a length to place the shots by

            segment.audio_file_path = None
            segment.duration_sec = estimate_vo_seconds(segment.script_text)
            return None
        segment.audio_file_path = str(take)
        segment.duration_sec = self._get_audio_duration(take)
        return take

    # ----- sentences
    def _sentence_wav(self, spoken: str, voice_sample_path: Optional[Path]) -> Path:
        out = self._sentence_path(spoken, bool(voice_sample_path and Path(voice_sample_path).exists()))
        if out.exists() and out.stat().st_size > MIN_BYTES:
            return out
        raise NarrationNotCached(f"sentence not in the voice cache: {spoken[:60]!r}")

    def synthesize_sentences(self, text: str, voice_sample_path: Optional[Path] = None) -> List[Tuple[str, Path, float]]:
        out: List[Tuple[str, Path, float]] = []
        for sentence in split_sentences(text):
            wav = self._sentence_wav(self.spoken_text(sentence), voice_sample_path)
            out.append((markup.strip_markup(sentence), wav, self._get_audio_duration(wav)))
        return out
