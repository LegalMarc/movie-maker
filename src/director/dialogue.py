"""The clips' own voices as a feature (V5).

Local ASR with word timestamps (``audio.transcribe``) finds what people actually say in the footage. This
module turns a transcript into *dialogue candidates*: one to three complete sentences, trimmed on word
boundaries (never mid-word, with a short breath of room before and after), scored on whether they earn their
place:

* clarity    : recognition confidence and the absence of non-speech
* content    : enough real words, not just "yeah" and "oh"
* completeness: starts like a sentence and ends with terminal punctuation
* feeling    : exclamation, question, laughter, affect words
* relevance  : shares words with the chapter's narration (the thought belongs to the story)
* language   : the film's language scores full, another language is discounted (no subtitles yet)

The planner turns the chosen candidates into shots with ``dialogue_feature=True`` and the transcript text.
Everything here is pure over a transcript-shaped object, so it is tested without a model.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

PRE_ROLL = 0.14       # seconds of room before the first word
POST_ROLL = 0.28      # and after the last
MIN_GAP_TO_NEIGHBOUR = 0.04   # never reach into the neighbouring word
SENTENCE_GAP = 0.8    # a pause this long between words ends a sentence even without punctuation
AFFECT = {"love", "loved", "happy", "beautiful", "amazing", "incredible", "wow", "thank", "thanks", "birthday", "finally",
          "together", "gorgeous", "perfect", "wonderful", "fantastic", "awesome", "unbelievable", "proud", "congratulations",
          "cheers", "welcome", "surprise", "kiss", "lucky", "best"}
FILLER = {"um", "uh", "er", "erm", "hmm", "mm", "ah", "oh", "yeah", "okay", "ok", "so", "like", "well"}
STOP = set("a an the and or but if of in on at to for with from by is are was were be been it its this that these those i you he she we they me my your our their him her them us as so do did does not no yes".split())
PRIVATE = re.compile(r"\b(pee|peeing|poop|toilet|bathroom|restroom|diaper|fart|shit|fuck\w*|damn|sex\w*|naked|drunk)\b", re.I)
META = re.compile(r"\b(picture|pictures|frame|exposure|camera|gps|chatgpt|gpt|video|zoom|footage|record|recording|battery|phone|screenshot|selfie spot|lens)\b", re.I)
LAUGH = re.compile(r"\b(ha(ha)+|hehe|lol|\[laughter\]|\(laughs?\))\b", re.I)


@dataclass
class W:
    start: float
    end: float
    text: str
    prob: float = 1.0


@dataclass
class DialogueCandidate:
    asset_id: str
    start: float          # source seconds, trimmed on word boundaries with roll
    end: float
    text: str
    words: List[W]
    score: float
    reasons: List[str] = field(default_factory=list)
    language: Optional[str] = None
    chapter: Optional[str] = None

    @property
    def duration(self) -> float:
        return self.end - self.start


def _norm(w: str) -> str:
    return re.sub(r"[^a-z0-9à-ÿ']", "", w.lower())


def words_of(transcript: Any) -> List[Tuple[W, Any]]:
    """Flat (word, segment) list from a transcript-shaped object (segments with ``words``)."""
    out: List[Tuple[W, Any]] = []
    for seg in getattr(transcript, "segments", []) or []:
        for w in getattr(seg, "words", []) or []:
            out.append((W(float(w.start), float(w.end), str(w.text).strip(), float(getattr(w, "prob", 1.0))), seg))
    return out


def sentence_units(ws: Sequence[W]) -> List[List[int]]:
    """Index groups of words, one per sentence: a sentence ends at . ! ? or a long pause."""
    units: List[List[int]] = []
    cur: List[int] = []
    for i, w in enumerate(ws):
        cur.append(i)
        nxt_gap = (ws[i + 1].start - w.end) if i + 1 < len(ws) else 99.0
        if re.search(r"[.!?…]['\")\]]*$", w.text) or nxt_gap >= SENTENCE_GAP:
            units.append(cur)
            cur = []
    if cur:
        units.append(cur)
    return units


def trim_on_words(ws: Sequence[W], first: int, last: int, source_len: Optional[float] = None) -> Tuple[float, float]:
    """In and out points (source seconds) for words ``first..last``: a little room before and after, but never into
    the previous or next word and never outside the file. The result never cuts a word: ``in <= ws[first].start`` and
    ``out >= ws[last].end`` always hold."""
    a = ws[first].start - PRE_ROLL
    b = ws[last].end + POST_ROLL
    if first > 0:
        a = max(a, ws[first - 1].end + MIN_GAP_TO_NEIGHBOUR)
    if last + 1 < len(ws):
        b = min(b, ws[last + 1].start - MIN_GAP_TO_NEIGHBOUR)
    a = max(0.0, min(a, ws[first].start))
    b = max(b, ws[last].end)
    if source_len is not None:
        b = min(b, source_len)
        b = max(b, ws[last].end)
    return round(a, 3), round(b, 3)


def content_words(text: str) -> List[str]:
    return [w for w in (_norm(t) for t in text.split()) if len(w) >= 3 and w not in STOP and w not in FILLER]


def score(text: str, words: Sequence[W], seg_confident: float, language_ok: bool, relevance: float) -> Tuple[float, List[str]]:
    """0..1 with the reasons that carry it."""
    reasons: List[str] = []
    n = len(words)
    cw = content_words(text)
    clarity = max(0.0, min(1.0, 0.55 * (sum(w.prob for w in words) / max(n, 1)) + 0.45 * seg_confident))
    content = max(0.0, min(1.0, len(cw) / 6.0))
    complete = (0.5 if re.match(r"^[\"'(]?[A-Z0-9]", text) else 0.0) + (0.5 if re.search(r"[.!?…]['\")\]]*$", text) else 0.0)
    feeling = 0.0
    if "!" in text:
        feeling += 0.4
    if "?" in text:
        feeling += 0.2
    if LAUGH.search(text):
        feeling += 0.5
    aff = sum(1 for w in cw if w in AFFECT)
    feeling += min(0.5, 0.25 * aff)
    feeling = min(1.0, feeling)
    dur = words[-1].end - words[0].start if words else 0.0
    fit = 1.0 if 2.5 <= dur <= 7.5 else 0.6
    s = 0.22 * clarity + 0.22 * content + 0.12 * complete + 0.14 * feeling + 0.24 * relevance + 0.06 * fit
    if clarity >= 0.75:
        reasons.append("clear speech")
    if len(cw) >= 5:
        reasons.append(f"{len(cw)} content words")
    if feeling >= 0.4:
        reasons.append("feeling in the line")
    if relevance >= 0.25:
        reasons.append("belongs to the chapter's story")
    if not language_ok:
        s *= 0.5
        reasons.append("foreign language (no subtitles)")
    if len(cw) <= 1:
        s *= 0.4
    if META.search(text):
        s *= 0.55
        reasons.append("talk about filming, not the trip")
    if PRIVATE.search(text):
        s *= 0.35
        reasons.append("crude or private content: left out unless the human asks for it")
    return float(max(0.0, min(1.0, s))), reasons


def relevance_of(text: str, script_terms: Iterable[str]) -> float:
    terms = {_norm(t) for t in script_terms}
    cw = set(content_words(text))
    if not cw or not terms:
        return 0.0
    return min(1.0, len(cw & terms) / 2.5)


def candidates_from_transcript(asset_id: str, transcript: Any, source_len: Optional[float] = None,
                               script_terms: Iterable[str] = (), film_language: str = "en",
                               min_words: int = 6, min_sec: float = 2.0, max_sec: float = 9.0,
                               min_score: float = 0.0) -> List[DialogueCandidate]:
    """All complete one to three sentence runs of the clip that fit the duration limits, best first (overlapping
    runs are all returned; ``select`` resolves them)."""
    pairs = words_of(transcript)
    if not pairs:
        return []
    ws = [w for w, _ in pairs]
    segs = [s for _, s in pairs]
    units = sentence_units(ws)
    lang = getattr(transcript, "language", None)
    language_ok = (lang is None) or str(lang).lower().startswith(film_language.lower())
    out: List[DialogueCandidate] = []
    for i in range(len(units)):
        for j in range(i, min(i + 3, len(units))):
            idx = [k for u in units[i:j + 1] for k in u]
            first, last = idx[0], idx[-1]
            nwords = len(idx)
            if nwords < min_words:
                continue
            seg_ok = [1.0 if getattr(segs[k], "confident", True) else 0.0 for k in idx]
            if min(seg_ok) == 0.0:
                continue
            a, b = trim_on_words(ws, first, last, source_len)
            if not (min_sec <= b - a <= max_sec):
                continue
            # one run, no long internal silence
            if any(ws[k + 1].start - ws[k].end > 1.6 for k in idx[:-1]):
                continue
            text = " ".join(ws[k].text for k in idx).strip()
            seg_conf = sum(max(0.0, min(1.0, 1.0 + getattr(segs[k], "avg_logprob", 0.0))) * (1 - getattr(segs[k], "no_speech_prob", 0.0))
                           for k in idx) / nwords
            sc, why = score(text, [ws[k] for k in idx], seg_conf, language_ok, relevance_of(text, script_terms))
            if sc >= min_score:
                out.append(DialogueCandidate(asset_id, a, b, text, [ws[k] for k in idx], sc, why, lang))
    out.sort(key=lambda c: -c.score)
    return out


def fix_names(text: str, forbidden: Sequence[str], cast: Sequence[str]) -> str:
    """Replace recognised misspellings of the cast's names (the manifest's forbidden spellings) with the closest
    cast name, keeping capitalisation. ASR hears "John" for a name spelled differently."""
    import difflib
    out = text
    for bad in forbidden:
        best = difflib.get_close_matches(bad.lower(), [c.lower() for c in cast], n=1, cutoff=0.5)
        if not best:
            continue
        good = next(c for c in cast if c.lower() == best[0])
        out = re.sub(rf"\b{re.escape(bad)}\b", good, out, flags=re.I)
    return out


JUDGEMENTS_FILE = None


def _judgements_path():
    from pathlib import Path
    from src.core.config import CACHE_DIR
    return Path(CACHE_DIR) / "tags" / "dialogue_judgements.json"


_judged: Optional[Dict[str, dict]] = None


def judgements() -> Dict[str, dict]:
    """Editor's judgement of each line from a local language model (``scripts/caption_assets.py --dialogue``), keyed by the
    normalised text: ``{"score": 0..10, "reason": "..."}``. Empty when never run."""
    global _judged
    if _judged is None:
        import json
        f = _judgements_path()
        try:
            _judged = json.loads(f.read_text()) if f.exists() else {}
        except Exception:
            _judged = {}
    return _judged


def text_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def blend(cand: "DialogueCandidate", weight: float = 0.55) -> "DialogueCandidate":
    """Fold the language model's 0..10 judgement into the heuristic score (``weight`` for the judgement) and record it."""
    j = judgements().get(text_key(cand.text))
    if j is None:
        return cand
    llm = max(0.0, min(1.0, float(j.get("score", 0.0)) / 10.0))
    cand.score = float((1.0 - weight) * cand.score + weight * llm)
    cand.reasons.append(f"editor model {float(j.get('score', 0)):.0f}/10: {j.get('reason', '')}".strip())
    return cand


def best_per_clip(cands: Sequence[DialogueCandidate]) -> List[DialogueCandidate]:
    """The best-scoring candidate of each clip (one voice moment per clip)."""
    best: Dict[str, DialogueCandidate] = {}
    for c in cands:
        if c.asset_id not in best or c.score > best[c.asset_id].score:
            best[c.asset_id] = c
    return sorted(best.values(), key=lambda c: -c.score)


def select(cands: Sequence[DialogueCandidate], max_total: int, max_per_chapter: int = 3, min_score: float = 0.55) -> List[DialogueCandidate]:
    """Pick the dialogue that earns a place: best first, one per clip, a few per chapter, over the quality bar."""
    out: List[DialogueCandidate] = []
    per: Dict[Optional[str], int] = {}
    for c in best_per_clip(cands):
        if len(out) >= max_total:
            break
        if c.score < min_score or per.get(c.chapter, 0) >= max_per_chapter:
            continue
        out.append(c)
        per[c.chapter] = per.get(c.chapter, 0) + 1
    return out
