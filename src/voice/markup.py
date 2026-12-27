"""Delivery markup in narration text, shared by the review page's Script tab and the synthesizer.

    [pause 0.6]     exact silence of 0.6 s (also ``[pause 600ms]``)
    *word*          emphasis on a word or a few words
    [warm] [wry]    delivery or emotion tag; applies to the rest of its sentence

``strip_markup(text)`` returns the clean text for display, ASR comparison and the lexicon scan.
``parse(text)`` returns ordered :class:`Item` objects: ``pause`` (silence) and ``speech`` (text with an
optional mood and emphasised words). ``supported_tags(engine)`` says, per tag, whether an engine
``applied`` it, ``approximated`` it or ``ignored`` it, so the page can grey out the rest.
Text without markup parses to a single speech item and leaves every cache key unchanged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

PAUSE_RE = re.compile(r"\[\s*pause\s+([0-9]*\.?[0-9]+)\s*(ms|s)?\s*\]", re.IGNORECASE)
TAG_RE = re.compile(r"\[\s*([A-Za-z][A-Za-z\-]*)\s*\]")
EMPH_RE = re.compile(r"\*([^*\n]+)\*")
MAX_PAUSE_SEC = 5.0

#: Delivery tags the page offers. Any other bracketed word is parsed as a mood too, and ignored by every engine.
EMOTION_TAGS = ("warm", "wry", "excited", "calm", "somber", "playful", "tender", "dry", "serious", "urgent")

#: MOSS-TTS-Nano sampling (model.inference kwargs) per mood. Lower temperature is steadier and clearer; higher is livelier.
MOSS_MOODS: Dict[str, dict] = {
    "calm": dict(text_temperature=0.9, audio_temperature=0.7),
    "somber": dict(text_temperature=0.9, audio_temperature=0.7),
    "serious": dict(text_temperature=0.9, audio_temperature=0.75),
    "dry": dict(text_temperature=1.0, audio_temperature=0.8),
    "warm": dict(text_temperature=1.0, audio_temperature=0.9),
    "tender": dict(text_temperature=1.0, audio_temperature=0.9),
    "wry": dict(text_temperature=1.1, audio_temperature=1.0),
    "playful": dict(text_temperature=1.2, audio_temperature=1.1),
    "excited": dict(text_temperature=1.2, audio_temperature=1.15),
    "urgent": dict(text_temperature=1.1, audio_temperature=1.05),
}

EMPHASIS_SPEED = 0.92   # F5: the emphasised words are voiced 8 % slower, with a 60 ms break before them
EMPHASIS_GAP_SEC = 0.06


@dataclass(frozen=True)
class Item:
    kind: str                      # "speech" | "pause"
    text: str = ""                 # speech: plain text of this stretch
    seconds: float = 0.0           # pause: exact silence
    mood: Optional[str] = None     # speech: delivery tag in force
    emphasis: Tuple[str, ...] = () # speech: emphasised phrases inside ``text``


def has_markup(text: str) -> bool:
    return bool(PAUSE_RE.search(text) or EMPH_RE.search(text) or TAG_RE.search(text))


def strip_markup(text: str) -> str:
    """Display / ASR text: markup removed, whitespace tidied."""
    t = PAUSE_RE.sub(" ", text)
    t = TAG_RE.sub(" ", t)
    t = EMPH_RE.sub(r"\1", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    return t.strip()


def _pause_seconds(m: re.Match) -> float:
    v = float(m.group(1))
    if (m.group(2) or "s").lower() == "ms":
        v /= 1000.0
    return min(max(v, 0.0), MAX_PAUSE_SEC)


def parse(text: str) -> List[Item]:
    """Ordered speech and pause items. A mood tag lasts until the end of the sentence it appears in."""
    tokens = re.split(r"(\[[^\]]*\])", text)
    items: List[Item] = []
    mood: Optional[str] = None
    buf: List[str] = []

    def flush() -> None:
        raw = "".join(buf)
        buf.clear()
        if not raw.strip():
            return
        emph = tuple(m.group(1).strip() for m in EMPH_RE.finditer(raw))
        plain = strip_markup(raw)
        if plain:
            items.append(Item("speech", plain, mood=mood, emphasis=emph))

    for tok in tokens:
        pm = PAUSE_RE.fullmatch(tok)
        tm = TAG_RE.fullmatch(tok)
        if pm:
            flush()
            sec = _pause_seconds(pm)
            if sec > 0:
                items.append(Item("pause", seconds=sec))
        elif tm:
            flush()
            mood = tm.group(1).lower()
        else:
            # a sentence end inside plain text ends the mood
            parts = re.split(r"(?<=[.!?])\s+", tok)
            for i, part in enumerate(parts):
                buf.append(part + (" " if i < len(parts) - 1 else ""))
                if i < len(parts) - 1:
                    flush()
                    mood = None
    flush()
    return items


def signature(text: str) -> str:
    """Stable string of the directives in ``text`` (empty when there are none), for cache keys."""
    if not has_markup(text):
        return ""
    return "|".join(f"{i.kind}:{i.seconds}:{i.mood}:{','.join(i.emphasis)}" for i in parse(text))


def supported_tags(engine: str) -> Dict[str, str]:
    """Per tag: ``applied`` (honoured exactly), ``approximated`` (a documented stand-in) or ``ignored``.

    Engines: ``f5`` (the film's engine) and ``moss`` (MOSS-TTS-Nano, via sampling temperature).
    """
    e = engine.lower()
    out: Dict[str, str] = {"pause": "applied", "emphasis": "approximated"}
    for t in EMOTION_TAGS:
        out[t] = "approximated" if e == "moss" else "ignored"
    if e == "moss":
        out["emphasis"] = "ignored"
    elif e not in ("f5", "f5-tts"):
        raise ValueError(f"unknown engine {engine!r}; use f5 or moss")
    return out


def moss_params(mood: Optional[str]) -> dict:
    """Sampling kwargs for MOSS for a mood (empty for none or unknown moods)."""
    return dict(MOSS_MOODS.get(mood or "", {}))
