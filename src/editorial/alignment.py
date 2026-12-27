"""Map written narration onto the words a speech recogniser heard in the narration audio.

Used to time every sentence of the voiceover on the film timeline and to check what the voice
actually said against the script (``ok`` is False where the recogniser heard something else, which
is how a mangled place name shows up).

The alignment is a small Needleman-Wunsch over normalised tokens with fuzzy matches, so respelled
names, British/American spelling and "50" against "Forty" do not break the sentence timing.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import List, Optional, Sequence

_ABBREV = {"mr", "mrs", "ms", "dr", "st", "sr", "sra", "no", "vs", "etc", "jr", "prof", "mt"}
_SMALL = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
          "sixteen seventeen eighteen nineteen").split()
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


_NUMBERISH = set(_SMALL) | set(t for t in _TENS if t) | {"hundred", "hundreds", "thousand", "thousands", "oh", "and"}


def _is_numberish(token: str) -> bool:
    parts = [p for p in re.split(r"[-\s]+", re.sub(r"[^\w\s-]", "", token.lower())) if p]
    return bool(parts) and all(p in _NUMBERISH for p in parts)


def split_sentences(text: str) -> List[str]:
    """Split on . ! ? followed by whitespace and a capital, quote or digit, skipping common abbreviations."""
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []
    out, start = [], 0
    for m in re.finditer(r"[.!?]+[\"'”’)]*\s+(?=[\"'“‘(]?[A-Z0-9À-Ý])", text):
        head = text[start:m.end()].strip()
        last = re.findall(r"([A-Za-z]+)[.!?]+[\"'”’)]*$", head)
        if last and last[-1].lower() in _ABBREV and "." in m.group(0)[:1]:
            continue
        out.append(head)
        start = m.end()
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def tokenize(text: str) -> List[str]:
    return [t for t in text.split() if re.search(r"\w", t)]


def _num_words(n: int) -> str:
    if n < 20:
        return _SMALL[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _SMALL[n % 10])
    if 1900 <= n <= 2099:  # years
        a, b = divmod(n, 100)
        return _num_words(a) + " " + (_num_words(b) if b >= 10 else ("hundred" if b == 0 else "oh " + _SMALL[b]))
    return str(n)


def norm(token: str) -> str:
    """Lower-case, strip punctuation and diacritics, spell small numbers out."""
    t = unicodedata.normalize("NFKD", token)
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    t = re.sub(r"[^\w\s]|_", "", t).strip()
    if t.isdigit():
        t = _num_words(int(t)).replace(" ", "")
    return t.replace(" ", "")


def _sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return 1.0 if a == b else SequenceMatcher(None, a, b).ratio()


def align(script: Sequence[str], heard: Sequence[str]) -> List[Optional[int]]:
    """For each script token, the index of the heard word aligned to it (or None)."""
    a = [norm(t) for t in script]
    b = [norm(t) for t in heard]
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return [None] * n
    GAP, MIS = -1.0, -0.6
    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]  # 1 diag, 2 up (script gap), 3 left (heard gap)
    for i in range(1, n + 1):
        score[i][0], back[i][0] = i * GAP, 2
    for j in range(1, m + 1):
        score[0][j], back[0][j] = j * GAP, 3
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = _sim(a[i - 1], b[j - 1])
            sub = 2.0 * s if s >= 0.6 else MIS
            best, bk = score[i - 1][j - 1] + sub, 1
            if score[i - 1][j] + GAP > best:
                best, bk = score[i - 1][j] + GAP, 2
            if score[i][j - 1] + GAP > best:
                best, bk = score[i][j - 1] + GAP, 3
            score[i][j], back[i][j] = best, bk
    out: List[Optional[int]] = [None] * n
    i, j = n, m
    while i > 0 or j > 0:
        bk = back[i][j]
        if bk == 1:
            out[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif bk == 2:
            i -= 1
        else:
            j -= 1
    return out


@dataclass
class WordTiming:
    text: str
    start: float
    end: float
    heard: Optional[str] = None  # what the recogniser heard here
    ok: bool = True
    spoken: Optional[str] = None  # respelling sent to the voice, when it differs


@dataclass
class SentenceTiming:
    idx: int
    text: str
    spoken_text: str
    start: float
    end: float
    heard_text: str
    match_ratio: float
    words: List[WordTiming] = field(default_factory=list)


def align_narration(script: str, heard_words: Sequence, respell=None, offset: float = 0.0) -> List[SentenceTiming]:
    """Time each sentence of ``script`` against ``heard_words`` (objects with start, end, text).

    ``respell`` maps text to the text the voice was given (identity when None); ``offset`` is added to
    every time (the narration's start on the film timeline)."""
    respell = respell or (lambda s: s)
    sentences = split_sentences(script)
    tokens: List[str] = []
    sent_of: List[int] = []
    for si, s in enumerate(sentences):
        for t in tokenize(s):
            tokens.append(t)
            sent_of.append(si)
    heard = [w.text for w in heard_words]
    pairing = align(tokens, heard)
    total_end = max((w.end for w in heard_words), default=0.0)

    # per-token times: aligned tokens take the heard word's times, gaps interpolate between neighbours
    starts: List[Optional[float]] = [None] * len(tokens)
    ends: List[Optional[float]] = [None] * len(tokens)
    for i, j in enumerate(pairing):
        if j is not None:
            starts[i], ends[i] = heard_words[j].start, heard_words[j].end
    _interpolate(starts, ends, total_end)

    out: List[SentenceTiming] = []
    k = 0
    for si, s in enumerate(sentences):
        toks = tokenize(s)
        words: List[WordTiming] = []
        ok_n = 0
        digits_heard = any(re.search(r"\d", heard[j]) for j in pairing[k:k + len(toks)] if j is not None)
        for t in toks:
            j = pairing[k]
            hw = heard[j] if j is not None else None
            same = hw is not None and _sim(norm(t), norm(hw)) >= 0.85
            if not same and digits_heard and _is_numberish(t):
                same = True  # "fifteen forty-six" heard as "1546": the recogniser wrote the number as digits
            ok_n += 1 if same else 0
            words.append(WordTiming(t, round(starts[k] + offset, 3), round(ends[k] + offset, 3), heard=None if same else hw, ok=same))
            k += 1
        spoken = respell(s)
        st = tokenize(spoken)
        if len(st) == len(toks):
            for w, sp in zip(words, st):
                if norm(sp) != norm(w.text):
                    w.spoken = sp
        used = [heard[pairing[k - len(toks) + q]] for q in range(len(toks)) if pairing[k - len(toks) + q] is not None]
        out.append(SentenceTiming(si, s, spoken, words[0].start if words else 0.0, words[-1].end if words else 0.0,
                                  " ".join(used), round(ok_n / max(1, len(toks)), 3), words))
    return out


def _interpolate(starts: List[Optional[float]], ends: List[Optional[float]], total_end: float) -> None:
    n = len(starts)
    i = 0
    while i < n:
        if starts[i] is not None:
            i += 1
            continue
        j = i
        while j < n and starts[j] is None:
            j += 1
        lo = ends[i - 1] if i > 0 and ends[i - 1] is not None else 0.0
        hi = starts[j] if j < n and starts[j] is not None else total_end
        step = (hi - lo) / (j - i) if j > i else 0.0
        for q in range(i, j):
            starts[q] = lo + (q - i) * step
            ends[q] = lo + (q - i + 1) * step
        i = j
