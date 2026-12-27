"""Narration sentences and their timing inside the chapter voiceover (V6).

``split_sentences`` cuts a script into sentences (a sentence ends at . ! ? followed by a capital, and never
inside an abbreviation or a number). ``time_sentences`` gives each sentence its start and end in seconds
relative to the voiceover start, from the best source available:

1. ``synthesize`` : stream B2's ``synthesize_sentences`` (exact, per sentence), when the synthesizer has it
2. ``transcribe`` : B1's word-timestamped ASR run on the rendered voiceover WAV, aligned to the script words
3. ``estimate``   : syllable-weighted share of the real voiceover length, with pauses at punctuation

The estimate is good to about half a second on a 30 s chapter, which is enough to choose which shots sit
under which sentence; the exact sources tighten the cut points.
"""

from __future__ import annotations

import difflib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from src.core.fallbacks import FallbackNotAllowed
from src.core.models import SentenceSpan

logger = logging.getLogger(__name__)

_ABBREV = {"mr", "mrs", "ms", "dr", "st", "no", "vs", "etc", "e.g", "i.e", "approx", "sr", "jr"}
_PAUSE = {".": 0.45, "!": 0.45, "?": 0.45, ";": 0.30, ":": 0.25, ",": 0.18, "—": 0.2, "–": 0.2}


def split_sentences(text: str) -> List[str]:
    """Sentences of ``text`` in order. Whitespace is normalised; a sentence keeps its closing punctuation."""
    t = re.sub(r"\s+", " ", text.strip())
    if not t:
        return []
    out: List[str] = []
    start = 0
    for m in re.finditer(r"[.!?]+[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])", t):
        end = m.end()
        head = t[start:m.start()].split(" ")[-1].lower().rstrip(".")
        if head in _ABBREV or re.fullmatch(r"[a-z]", head):
            continue
        out.append(t[start:end].strip())
        start = end
    if start < len(t):
        out.append(t[start:].strip())
    return [s for s in out if s]


def split_clauses(sentence: str, min_words: int = 5) -> List[str]:
    """Clauses of a sentence at commas, semicolons, colons and a few conjunctions, each at least ``min_words`` long
    (short pieces fold into their neighbour). Used to place several shots under one long sentence."""
    parts = re.split(r"(?<=[,;:])\s+|\s+(?=(?:and|but|then|while|where|which|because)\s)", sentence)
    parts = [p.strip() for p in parts if p.strip()]
    merged: List[str] = []
    for p in parts:
        if merged and (len(p.split()) < min_words or len(merged[-1].split()) < min_words):
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    return merged or [sentence]


def words_of(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9À-ÿ]+(?:['’-][A-Za-z0-9À-ÿ]+)*", text)


def syllables(word: str) -> int:
    w = re.sub(r"[^a-zà-ÿ]", "", word.lower())
    if not w:
        return 1
    groups = re.findall(r"[aeiouyà-ÿ]+", w)
    n = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(1, n)


def _weights(sentence: str, gap: float) -> Tuple[float, float]:
    """(speech weight, trailing pause) of a sentence in arbitrary units (about seconds at a normal pace)."""
    ws = words_of(sentence)
    speech = sum(0.17 + 0.075 * syllables(w) for w in ws)
    inner = sum(_PAUSE.get(c, 0.0) for c in sentence[:-1] if c in _PAUSE) * 0.55
    end = _PAUSE.get(sentence.rstrip("\"')]")[-1:], 0.3)
    return speech + inner, end + gap


def estimate_spans(sentences: Sequence[str], total_sec: float, gap: float = 0.25) -> List[Tuple[float, float]]:
    """Spans proportional to the speech weight, with the trailing pause belonging to the gap between sentences,
    scaled so the last sentence ends at ``total_sec``."""
    if not sentences:
        return []
    ws = [_weights(s, gap) for s in sentences]
    raw_total = sum(w + (p if i < len(ws) - 1 else 0.0) for i, (w, p) in enumerate(ws))
    k = total_sec / raw_total if raw_total > 0 else 1.0
    spans, t = [], 0.0
    for i, (w, p) in enumerate(ws):
        a, b = t, t + w * k
        spans.append((round(a, 3), round(b, 3)))
        t = b + (p * k if i < len(ws) - 1 else 0.0)
    return spans


@dataclass
class WordStamp:
    start: float
    end: float
    text: str


def _norm(w: str) -> str:
    return re.sub(r"[^a-z0-9à-ÿ]", "", w.lower())


def align_words(script_sentences: Sequence[str], stamps: Sequence[WordStamp]) -> Optional[List[Tuple[float, float]]]:
    """Sentence spans from ASR word stamps: align the script's word sequence to the recognised one (difflib) and read
    each sentence's first and last matched word. Returns None when too few words align to trust the result."""
    script_words: List[Tuple[int, str]] = []
    for si, s in enumerate(script_sentences):
        script_words += [(si, _norm(w)) for w in words_of(s) if _norm(w)]
    heard = [(i, _norm(w.text)) for i, w in enumerate(stamps) if _norm(w.text)]
    if not script_words or not heard:
        return None
    sm = difflib.SequenceMatcher(a=[w for _, w in script_words], b=[w for _, w in heard], autojunk=False)
    first: dict = {}
    last: dict = {}
    matched = 0
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            si = script_words[blk.a + k][0]
            st = stamps[heard[blk.b + k][0]]
            first.setdefault(si, st.start)
            last[si] = st.end
            matched += 1
    if matched < 0.6 * len(script_words) or len(first) < len(script_sentences):
        return None
    spans = [(first[i], last[i]) for i in range(len(script_sentences))]
    # keep spans ordered and non overlapping
    out = []
    prev_end = 0.0
    for a, b in spans:
        a = max(a, prev_end)
        b = max(b, a + 0.2)
        out.append((round(a, 3), round(b, 3)))
        prev_end = b
    return out


def _transcribe_stamps(wav: Path) -> Optional[List[WordStamp]]:
    try:
        from src.audio.transcribe import transcribe
    except Exception:
        return None
    try:
        tr = transcribe(str(wav), language="en")
        return [WordStamp(float(w.start), float(w.end), w.text) for seg in tr.segments for w in seg.words]
    except Exception as e:
        logger.warning("sentence timing: transcription of %s failed: %s", wav, e)
        return None


def time_sentences(script: str, total_sec: float, wav_path: Optional[str] = None, synthesizer: Any = None,
                   gap: float = 0.25, voice_sample_path: Optional[str] = None, chapter_id: str = "ch") -> List[SentenceSpan]:
    """Sentences with spans relative to the start of the voiceover (see the module docstring for the sources)."""
    sents = split_sentences(script)
    if not sents:
        return []
    spans: Optional[List[Tuple[float, float]]] = None
    source = "estimate"
    fn = getattr(synthesizer, "synthesize_sentences", None)
    if callable(fn):
        try:  # B2: [(sentence, wav, duration)]; sentence i starts after the earlier sentences plus one pause each
            res = fn(script, voice_sample_path=Path(voice_sample_path) if voice_sample_path else None)
            pause = float(getattr(getattr(synthesizer, "settings", None), "pause_sec", gap))
            t, cand, texts = 0.0, [], []
            for item in res:
                sent, dur = str(item[0]), float(item[2])
                cand.append((round(t, 3), round(t + dur, 3)))
                texts.append(sent)
                t += dur + pause
            if cand and abs(cand[-1][1] - total_sec) <= 0.5 + 0.03 * total_sec:
                sents, spans, source = texts, cand, "synthesize"
            elif cand:
                logger.warning("per-sentence synthesis (%.1fs) does not match the chapter voiceover (%.1fs): timing it another way", cand[-1][1], total_sec)
        except FallbackNotAllowed:
            raise   # a refused quality fallback must stop the render, not become an estimated timing
        except Exception as e:
            logger.warning("synthesize_sentences failed (%s): falling back", e)
    # a synthesizer that says ``allow_asr = False`` (the chapter preview's cache-only voice) never starts Whisper from here
    if spans is None and wav_path and Path(wav_path).exists() and getattr(synthesizer, "allow_asr", True):
        stamps = _transcribe_stamps(Path(wav_path))
        if stamps:
            spans = align_words(sents, stamps)
            if spans:
                source = "transcribe"
    if spans is None:
        spans = estimate_spans(sents, total_sec, gap)
    return [SentenceSpan(index=i, text=s, start_sec=a, end_sec=b, timing_source=source) for i, (s, (a, b)) in enumerate(zip(sents, spans))]
