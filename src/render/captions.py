"""Captions for the narration and the clips' own dialogue: SRT and WebVTT sidecars and a soft subtitle track.

The pipeline is three pure steps and two thin file steps::

    storyboard + render JSON (+ cached transcripts) -> CaptionItem   (timed text on the film timeline)
    CaptionItem                                       -> Cue          (two lines of 42 characters, 1 to 7 s)
    Cue                                               -> SRT / VTT text
    write_sidecars(master, cues)   writes <stem>.srt and <stem>.vtt beside the master
    embed_subtitles(master, srt)   writes <stem>.subs.mp4 with a mov_text track (stream copy, master untouched)

Where each timing comes from (nothing here runs a model):

* Narration sentences: ``audio.vo[].sentences`` of the render JSON when the render wrote them (absolute seconds), else the
  storyboard's ``voiceover.sentences`` (relative to the voiceover) plus the voiceover start (``audio.vo[].start`` of the render
  JSON, else the layout's ``vo_start``). Those spans come from ``VoiceSynthesizer.synthesize_sentences`` (exact per-sentence
  durations). A voiceover with no stored sentences is split with ``director.sentences.estimate_spans``.
* Within a sentence there are no word times, so a sentence that needs more than one cue is split at clause boundaries and its
  time is shared out in proportion to character count (an approximation: pauses at commas are not modelled).
* Dialogue: the word timestamps of the cached ASR transcript of the source clip (``audio.transcribe``), mapped to the timeline
  as ``clip start + (word - source_in) / speed``. Without a cached transcript the clip's ``dialogue_text`` is spread over the
  clip in proportion to character count.

Display text is always the original script text (``SentenceSpan.text``, ``script_text``), never the lexicon respelling that
the voice was given. The film's language is English; translating captions into other languages is not done here.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from src.core.models import NarrativeStoryboard
from src.director import layout as L

logger = logging.getLogger(__name__)

MAX_LINE_CHARS = 42
MAX_LINES = 2
MIN_CUE_SEC = 1.0
MAX_CUE_SEC = 7.0
MIN_GAP_SEC = 0.08
DIALOGUE_LEAD_SEC = 0.14     # without word times, dialogue starts this long after the clip does (the planner's pre-roll)
DIALOGUE_TAIL_SEC = 0.28     # and ends this long before it (post-roll)
PAUSE_BREAK_SEC = 0.5        # a gap between two spoken words this long is a natural place to start a new cue

_END_PUNCT = ",;:.!?…—–"
_SENTENCE_END = ".!?…"
_CLAUSE_PUNCT = ",;:—–"
_CONJ = {"and", "but", "then", "while", "where", "which", "because", "so", "or", "when", "as", "who"}
_WEAK_END = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "from", "with", "by", "and", "or", "but", "as", "that", "into", "onto",
             "over", "under", "about", "than", "above", "below", "across", "through", "near", "beside", "between", "toward", "around",
             "along", "behind", "beyond", "inside", "outside", "during", "until", "after", "before", "my", "your", "our", "their", "his", "her", "its", "this", "these", "those", "some", "is", "was"}
_CONNECTORS = {"do", "da", "de", "dos", "das", "del", "of", "la", "le", "van", "von"}
# capitalised only because they open a sentence: never the first half of a name
_STARTERS = {"the", "a", "an", "then", "we", "it", "its", "by", "in", "on", "at", "as", "and", "but", "so", "when", "after", "before",
             "this", "that", "there", "here", "yes", "no", "what", "wait", "oh", "i", "he", "she", "they", "you", "my", "our", "with",
             "from", "for", "if", "while", "where", "which", "legend", "now", "once", "still", "just", "not", "to", "of", "is", "was"}
_LANGUAGES = {"pt": "Portuguese", "es": "Spanish", "fr": "French", "de": "German", "it": "Italian", "nl": "Dutch", "ja": "Japanese"}


@dataclass(frozen=True)
class Atom:
    """A word, or a name that must stay in one piece, with its time on the film timeline."""
    text: str
    start: float
    end: float


@dataclass
class CaptionItem:
    """Text with the span it is spoken in. ``words`` carries (start, end, text) when the words are timed."""
    kind: str                   # "narration" | "dialogue"
    start: float
    end: float
    text: str
    words: Optional[List[Tuple[float, float, str]]] = None
    speaker: Optional[str] = None
    language: Optional[str] = None
    translation: Optional[str] = None
    source: str = ""            # where the timing came from
    ref: str = ""               # chapter or clip id, for notes


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str                   # lines joined with "\n"
    kind: str = "narration"
    atoms: Tuple[Atom, ...] = field(default=(), compare=False, repr=False)

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class CaptionResult:
    cues: List[Cue] = field(default_factory=list)
    problems: List[str] = field(default_factory=list)   # rule violations that survived (should stay empty)
    notes: List[str] = field(default_factory=list)      # gaps in the input timings, for the report
    stats: Dict[str, object] = field(default_factory=dict)


# ----------------------------------------------------------------------------- text

def clean_text(text: str) -> str:
    """Display text: delivery markup removed, whitespace tidied. The original script spelling is kept."""
    try:
        from src.voice.markup import strip_markup
        text = strip_markup(text)
    except Exception:  # pragma: no cover - the markup module is part of the repo
        pass
    return re.sub(r"\s+", " ", text).strip()


def _norm(tok: str) -> str:
    return re.sub(r"[^a-z0-9à-ÿ']", "", tok.lower())


def _core(tok: str) -> str:
    return tok.strip("\"'“”‘’()[]")


def _is_cap(tok: str) -> bool:
    c = _core(tok)
    letters = re.sub(r"[^A-Za-zÀ-ÿ]", "", c)
    return bool(c) and c[0].isupper() and len(letters) > 1


def _ends_punct(tok: str) -> bool:
    return tok.rstrip("\"'”’)]")[-1:] in _END_PUNCT


def _glue_pairs(tokens: Sequence[str], names: Sequence[str] = ()) -> List[bool]:
    """glue[i] is True when token i and token i+1 must stay together (a name)."""
    n = len(tokens)
    glue = [False] * max(0, n - 1)
    # known multi-word names first: cast and places from the manifest
    low = [_norm(t) for t in tokens]
    for name in names:
        parts = [_norm(p) for p in name.split()]
        if len(parts) < 2:
            continue
        for i in range(n - len(parts) + 1):
            if low[i:i + len(parts)] == parts and not any(_ends_punct(tokens[k]) for k in range(i, i + len(parts) - 1)):
                for k in range(i, i + len(parts) - 1):
                    glue[k] = True
    for i in range(n - 1):
        if _ends_punct(tokens[i]):
            continue
        a, b = tokens[i], tokens[i + 1]
        if _is_cap(a) and _is_cap(b) and not (i == 0 and _norm(a) in _STARTERS):
            glue[i] = True
        elif _norm(b) in _CONNECTORS and _is_cap(a) and i + 2 < n and _is_cap(tokens[i + 2]) and not _ends_punct(b):
            glue[i] = glue[i + 1] = True
    return glue


def _group(tokens: Sequence[str], names: Sequence[str] = ()) -> List[List[int]]:
    glue = _glue_pairs(tokens, names)
    groups: List[List[int]] = []
    for i in range(len(tokens)):
        if i > 0 and glue[i - 1]:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def proportional_atoms(text: str, start: float, end: float, names: Sequence[str] = ()) -> List[Atom]:
    """Atoms for ``text`` with the span ``start..end`` shared out in proportion to character count."""
    tokens = text.split()
    if not tokens:
        return []
    groups = _group(tokens, names)
    texts = [" ".join(tokens[i] for i in g) for g in groups]
    weights = [len(t) + 1 for t in texts]
    total = float(sum(weights))
    out: List[Atom] = []
    acc = 0.0
    for t, w in zip(texts, weights):
        a = start + (end - start) * acc / total
        acc += w
        b = start + (end - start) * acc / total
        out.append(Atom(t, a, b))
    return out


def timed_atoms(words: Sequence[Tuple[float, float, str]], names: Sequence[str] = ()) -> List[Atom]:
    """Atoms from timed words (a name's words become one atom spanning them)."""
    words = [(a, b, t) for a, b, t in words if t.strip()]
    if not words:
        return []
    groups = _group([t for _, _, t in words], names)
    return [Atom(" ".join(words[i][2] for i in g), words[g[0]][0], words[g[-1]][1]) for g in groups]


# ------------------------------------------------------------------------- wrapping

def _weak_end(tok: str) -> bool:
    """True when a break after ``tok`` would strand an article, preposition or conjunction at the end of a line."""
    return bool(tok) and tok[-1:].isalnum() and _norm(tok.split()[-1]) in _WEAK_END


def _line_len(atoms: Sequence[Atom]) -> int:
    return sum(len(a.text) for a in atoms) + max(0, len(atoms) - 1)


def wrap_atoms(atoms: Sequence[Atom], max_chars: int = MAX_LINE_CHARS, max_lines: int = MAX_LINES) -> Optional[List[str]]:
    """Lines for ``atoms`` (one line when it fits, else the best two-line split), or None when it cannot fit."""
    if not atoms:
        return []
    if _line_len(atoms) <= max_chars:
        return [" ".join(a.text for a in atoms)]
    if max_lines < 2:
        return None
    best: Optional[Tuple[float, int]] = None
    for k in range(1, len(atoms)):
        l1, l2 = _line_len(atoms[:k]), _line_len(atoms[k:])
        if l1 > max_chars or l2 > max_chars:
            continue
        cost = float(abs(l1 - l2))
        last = atoms[k - 1].text
        if last.rstrip("\"'”’)]")[-1:] in _SENTENCE_END:
            cost -= 10
        elif last.rstrip("\"'”’)]")[-1:] in _CLAUSE_PUNCT:
            cost -= 7
        elif _norm(atoms[k].text) in _CONJ:
            cost -= 4
        elif _weak_end(last):
            cost += 8
        if best is None or cost < best[0]:
            best = (cost, k)
    if best is None:
        return None
    k = best[1]
    return [" ".join(a.text for a in atoms[:k]), " ".join(a.text for a in atoms[k:])]


# --------------------------------------------------------------------- segmentation

def _break_cost(atoms: Sequence[Atom], j: int) -> float:
    """Cost of ending a cue after atom j-1: 0 at a sentence end, small at a clause, large mid-phrase."""
    if j >= len(atoms):
        return 0.0
    last = atoms[j - 1].text.rstrip("\"'”’)]")[-1:]
    if last in _SENTENCE_END:
        return 0.5
    if last in _CLAUSE_PUNCT:
        return 1.5
    if atoms[j].start - atoms[j - 1].end >= PAUSE_BREAK_SEC:
        return 1.0
    if _weak_end(atoms[j - 1].text):
        return 18.0
    if _norm(atoms[j].text) in _CONJ:
        return 3.0
    return 8.0


def split_cues(atoms: Sequence[Atom], kind: str = "narration", max_chars: int = MAX_LINE_CHARS, max_lines: int = MAX_LINES,
               min_sec: float = MIN_CUE_SEC, max_sec: float = MAX_CUE_SEC) -> List[Cue]:
    """Cut atoms into cues of at most ``max_lines`` lines of ``max_chars``, each at most ``max_sec`` long.

    A dynamic programme picks the cheapest cut: few cues, breaks at sentence ends and punctuation (or before a conjunction)
    rather than mid-phrase, no tiny orphan cues. Atoms are never split, so a name stays whole."""
    n = len(atoms)
    if n == 0:
        return []
    INF = float("inf")

    def cost(i: int, j: int) -> float:
        chunk = atoms[i:j]
        dur = chunk[-1].end - chunk[0].start
        lines = wrap_atoms(chunk, max_chars, max_lines)
        if (lines is None or dur > max_sec + 1e-9) and j - i > 1:
            return INF
        c = 4.0 + _break_cost(atoms, j)
        if lines is None or dur > max_sec + 1e-9:
            c += 100.0                                  # a single atom that cannot fit: allowed, flagged by validate_cues
        whole = (i == 0 and j == n)
        if not whole:
            if _line_len(chunk) < 14 and j - i < 3:
                c += 5.0                                # orphan
            if dur < min_sec:
                c += 4.0 * (min_sec - dur)
            c += 0.15 * max(0, 30 - _line_len(chunk))     # prefer evenly filled cues over a stranded tail
        return c

    best = [INF] * (n + 1)
    prev = [0] * (n + 1)
    best[0] = 0.0
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            if best[i] == INF:
                continue
            if atoms[j - 1].end - atoms[i].start > max_sec * 2 and j - i > 1:
                break                                   # longer runs only get worse
            c = cost(i, j)
            if best[i] + c < best[j]:
                best[j], prev[j] = best[i] + c, i
    cuts: List[Tuple[int, int]] = []
    j = n
    while j > 0:
        cuts.append((prev[j], j))
        j = prev[j]
    cues: List[Cue] = []
    for i, j in reversed(cuts):
        chunk = atoms[i:j]
        lines = wrap_atoms(chunk, max_chars, max_lines) or [" ".join(a.text for a in chunk)]
        cues.append(Cue(chunk[0].start, chunk[-1].end, "\n".join(lines), kind, tuple(chunk)))
    return cues


# ---------------------------------------------------------------------------- timing

def merge_short(cues: Sequence[Cue], total: Optional[float] = None, min_sec: float = MIN_CUE_SEC, gap: float = MIN_GAP_SEC,
                max_sec: float = MAX_CUE_SEC, reach: float = 1.5) -> List[Cue]:
    """Fold a cue that is too short to show for ``min_sec`` (the next cue starts too soon to stretch it) into its neighbour of
    the same kind when the two read as one caption of at most two lines and ``max_sec``."""
    cs = sorted(cues, key=lambda c: (c.start, c.end))
    changed = True
    while changed:
        changed = False
        for i, c in enumerate(cs):
            limit = (cs[i + 1].start - gap) if i + 1 < len(cs) else (total if total is not None else float("inf"))
            if min(c.end, limit) - c.start >= min_sec - 1e-9 or limit - c.start >= min_sec - 1e-9 or not c.atoms:
                continue
            for j in (i + 1, i - 1):
                if not (0 <= j < len(cs)):
                    continue
                o = cs[j]
                a, b = (c, o) if j > i else (o, c)
                if o.kind != c.kind or not o.atoms or b.start - a.end > reach or b.end - a.start > max_sec:
                    continue
                atoms = a.atoms + b.atoms
                lines = wrap_atoms(atoms)
                if lines is None:
                    continue
                merged = Cue(a.start, b.end, "\n".join(lines), c.kind, atoms)
                cs[min(i, j):max(i, j) + 1] = [merged]
                changed = True
                break
            if changed:
                break
    return cs


def enforce_timing(cues: Sequence[Cue], total: Optional[float] = None, min_sec: float = MIN_CUE_SEC,
                   gap: float = MIN_GAP_SEC) -> List[Cue]:
    """Order the cues, keep at least ``gap`` seconds between neighbours (the earlier cue gives way) and stretch a cue shorter
    than ``min_sec`` into the silence after it, as far as the next cue and the film end allow."""
    cs = sorted(cues, key=lambda c: (c.start, c.end))
    out: List[Cue] = []
    for i, c in enumerate(cs):
        limit = (cs[i + 1].start - gap) if i + 1 < len(cs) else (total if total is not None else float("inf"))
        if total is not None:
            limit = min(limit, total)
        end = min(c.end, limit)
        if end - c.start < min_sec:
            end = min(max(end, c.start + min_sec), limit)
        end = max(end, c.start + 0.05)
        out.append(Cue(round(c.start, 3), round(end, 3), c.text, c.kind, c.atoms))
    return out


def validate_cues(cues: Sequence[Cue], total: Optional[float] = None) -> List[str]:
    """Rule violations, empty when every cue obeys the caption rules."""
    bad: List[str] = []
    for i, c in enumerate(cues):
        lines = c.text.split("\n")
        where = f"cue {i + 1} at {c.start:.2f}s"
        if not c.text.strip():
            bad.append(f"{where}: empty")
        if len(lines) > MAX_LINES:
            bad.append(f"{where}: {len(lines)} lines")
        for ln in lines:
            if len(ln) > MAX_LINE_CHARS:
                bad.append(f"{where}: line of {len(ln)} characters")
        if c.duration < MIN_CUE_SEC - 1e-6:
            bad.append(f"{where}: {c.duration:.2f}s is under {MIN_CUE_SEC}s")
        if c.duration > MAX_CUE_SEC + 1e-6:
            bad.append(f"{where}: {c.duration:.2f}s is over {MAX_CUE_SEC}s")
        if i + 1 < len(cues) and cues[i + 1].start - c.end < MIN_GAP_SEC - 1e-6:
            bad.append(f"{where}: gap to the next cue is {cues[i + 1].start - c.end:.3f}s")
        if total is not None and c.end > total + 1e-6:
            bad.append(f"{where}: ends after the film ({c.end:.2f}s > {total:.2f}s)")
    return bad


# --------------------------------------------------------------------------- build

def _prefix_atoms(item: CaptionItem, first: float) -> List[Atom]:
    out: List[Atom] = []
    if item.speaker:
        out.append(Atom(f"{item.speaker.rstrip(':')}:", first, first))
    return out


def item_cues(item: CaptionItem, names: Sequence[str] = ()) -> List[Cue]:
    """Cues of one item. A foreign-language item with a translation shows the translation, marked with its language."""
    lang = (item.language or "en").lower()
    foreign = not lang.startswith("en")
    if foreign and item.translation:
        atoms = proportional_atoms(clean_text(item.translation), item.start, item.end, names)
        mark = [Atom(f"[{_LANGUAGES.get(lang[:2], lang.upper())}]", item.start, item.start)]
        atoms = mark + atoms
    elif item.words:
        atoms = timed_atoms([(a, b, clean_text(t)) for a, b, t in item.words], names)
    else:
        atoms = proportional_atoms(clean_text(item.text), item.start, item.end, names)
    if not atoms:
        return []
    atoms = _prefix_atoms(item, atoms[0].start) + atoms
    return split_cues(atoms, item.kind)


def build_cues(items: Iterable[CaptionItem], names: Sequence[str] = (), total: Optional[float] = None) -> Tuple[List[Cue], List[str]]:
    """Cues for every item in time order, and the list of rule violations left after timing is enforced."""
    cues: List[Cue] = []
    for it in items:
        cues.extend(item_cues(it, names))
    cues = enforce_timing(merge_short(cues, total), total)
    return cues, validate_cues(cues, total)


# --------------------------------------------------------------------- formatting

def _ms(t: float) -> int:
    return max(0, int(round(t * 1000)))


def _stamp(t: float, sep: str) -> str:
    ms = _ms(t)
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{milli:03d}"


def format_srt(cues: Sequence[Cue]) -> str:
    blocks = [f"{i}\n{_stamp(c.start, ',')} --> {_stamp(c.end, ',')}\n{c.text}\n" for i, c in enumerate(cues, 1)]
    return "\n".join(blocks)


def _vtt_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def format_vtt(cues: Sequence[Cue]) -> str:
    blocks = [f"{i}\n{_stamp(c.start, '.')} --> {_stamp(c.end, '.')}\n{_vtt_escape(c.text)}\n" for i, c in enumerate(cues, 1)]
    return "WEBVTT\n\n" + "\n".join(blocks)


# ---------------------------------------------------------------- items from a render

def _render_vo(render: Optional[dict]) -> Dict[str, dict]:
    return {v.get("chapter"): v for v in ((render or {}).get("audio") or {}).get("vo", []) if isinstance(v, dict)}


def narration_items(sb: NarrativeStoryboard, render: Optional[dict] = None, starts: Optional[Dict[str, float]] = None,
                    notes: Optional[List[str]] = None) -> List[CaptionItem]:
    """One item per narrated sentence on the film timeline (see the module docstring for the timing sources)."""
    notes = notes if notes is not None else []
    vo_by_chapter = _render_vo(render)
    starts = starts if starts is not None else L.segment_starts(sb)
    items: List[CaptionItem] = []
    for chap in sb.chapters:
        vo = chap.voiceover
        if not vo or not chap.clips:       # build_audio places no narration for these
            continue
        rv = vo_by_chapter.get(chap.chapter_id)
        t0 = float(rv["start"]) if rv and "start" in rv else L.vo_start(chap, starts)
        if rv and rv.get("sentences"):
            for k, s in enumerate(rv["sentences"]):
                items.append(CaptionItem("narration", float(s["start"]), float(s["end"]), clean_text(s["text"]),
                                         source=f"render.json ({s.get('source', 'synthesize')})", ref=f"{chap.chapter_id}#{k}"))
            continue
        spans = list(vo.sentences)
        if spans:
            for s in spans:
                items.append(CaptionItem("narration", t0 + s.start_sec, t0 + s.end_sec, clean_text(s.text),
                                         source=f"storyboard ({s.timing_source})", ref=f"{chap.chapter_id}#{s.index}"))
                if s.timing_source == "estimate":
                    notes.append(f"{chap.chapter_id} sentence {s.index}: timing is an estimate, not the synthesized duration")
            continue
        from src.director import sentences as SE
        sents = SE.split_sentences(clean_text(vo.script_text))
        for k, (s, (a, b)) in enumerate(zip(sents, SE.estimate_spans(sents, vo.duration_sec))):
            items.append(CaptionItem("narration", t0 + a, t0 + b, s, source="estimate", ref=f"{chap.chapter_id}#{k}"))
        notes.append(f"{chap.chapter_id}: no stored sentence timings, estimated from word counts")
    return items


def dialogue_items(sb: NarrativeStoryboard, starts: Optional[Dict[str, float]] = None,
                   transcripts: Optional[Callable[[str], object]] = None, fix_text: Optional[Callable[[str], str]] = None,
                   notes: Optional[List[str]] = None) -> List[CaptionItem]:
    """One item per clip that features its own speech. ``transcripts(path)`` returns a transcript-shaped object (segments
    with timed words, optional ``language`` and ``translation``) or None."""
    from src.director.dialogue import words_of

    notes = notes if notes is not None else []
    starts = starts if starts is not None else L.segment_starts(sb)
    items: List[CaptionItem] = []
    for clip in L.all_clips(sb):
        if not clip.dialogue_feature:
            continue
        t0 = starts[f"clip:{clip.clip_id}"]
        speed = clip.speed or 1.0
        span = clip.duration_sec
        tr = transcripts(clip.source_path) if transcripts else None
        lang = getattr(tr, "language", None) if tr is not None else None
        translation = getattr(tr, "translation", None) if tr is not None else None
        win_lo, win_hi = clip.source_in_sec, clip.source_in_sec + span * speed
        words = []
        for w, _seg in (words_of(tr) if tr is not None else []):
            mid = (w.start + w.end) / 2
            if win_lo <= mid <= win_hi and w.text.strip():
                a = t0 + max(0.0, (w.start - win_lo) / speed)
                b = t0 + min(span, (w.end - win_lo) / speed)
                words.append((a, max(b, a + 0.05), w.text.strip()))
        said = (clip.dialogue_text or "").split()
        if words:
            shown = [t for _, _, t in words]
            if said and len(said) == len(words):
                shown = said                              # the planner's text: names already corrected
            elif fix_text is not None:
                shown = fix_text(" ".join(shown)).split()
                if len(shown) != len(words):
                    shown = [t for _, _, t in words]
            timed = [(a, b, t) for (a, b, _), t in zip(words, shown)]
            items.append(CaptionItem("dialogue", timed[0][0], timed[-1][1], " ".join(shown), words=timed, language=lang,
                                     translation=translation, source="ASR word timestamps", ref=clip.clip_id))
        elif clip.dialogue_text:
            a, b = t0 + DIALOGUE_LEAD_SEC, t0 + max(DIALOGUE_LEAD_SEC + 0.5, span - DIALOGUE_TAIL_SEC)
            items.append(CaptionItem("dialogue", a, b, clip.dialogue_text, language=lang, translation=translation,
                                     source="dialogue_text spread over the clip", ref=clip.clip_id))
            notes.append(f"{clip.clip_id}: no cached transcript with word times, dialogue_text spread over the clip")
        else:
            notes.append(f"{clip.clip_id}: dialogue feature with no transcript and no text, left uncaptioned")
    return items


def build_captions(sb: NarrativeStoryboard, render: Optional[dict] = None, transcripts: Optional[Callable[[str], object]] = None,
                   names: Sequence[str] = (), fix_text: Optional[Callable[[str], str]] = None,
                   total: Optional[float] = None) -> CaptionResult:
    """Cues for the whole film from a storyboard (and the render JSON that placed its sound)."""
    notes: List[str] = []
    starts = L.segment_starts(sb)
    total = total if total is not None else (float(render["duration_sec"]) if render and render.get("duration_sec") else sb.actual_duration_sec or None)
    nar = narration_items(sb, render, starts, notes)
    dlg = dialogue_items(sb, starts, transcripts, fix_text, notes)
    cues, problems = build_cues(nar + dlg, names, total)
    n_nar = sum(1 for c in cues if c.kind == "narration")
    return CaptionResult(cues, problems, notes, {
        "cues": len(cues), "narration_cues": n_nar, "dialogue_cues": len(cues) - n_nar,
        "narration_sentences": len(nar), "dialogue_clips": len(dlg), "total_sec": total})


def project_names(manifest) -> List[str]:
    """Multi-word names the cues must not split: the cast and the chapters' place names."""
    names = list(getattr(manifest, "cast", []) or [])
    for ch in getattr(manifest, "chapters", []) or []:
        for attr in ("name", "title", "card_title"):
            v = getattr(ch, attr, None)
            if isinstance(v, str) and len(v.split()) > 1:
                names.append(v)
    return names


def build_for_master(master: Path, manifest=None, transcripts: Optional[Callable[[str], object]] = None) -> CaptionResult:
    """Cues for the master ``<stem>.mp4`` from ``<stem>.storyboard.json`` and ``<stem>.render.json`` beside it."""
    master = Path(master)
    sb_path = master.with_suffix(".storyboard.json")
    if not sb_path.exists():
        raise FileNotFoundError(f"{sb_path} not found: captions are built from the storyboard the render wrote beside the master")
    sb = NarrativeStoryboard.model_validate_json(sb_path.read_text())
    rj_path = master.with_suffix(".render.json")
    render = json.loads(rj_path.read_text()) if rj_path.exists() else None
    fix = None
    if manifest is not None and (manifest.forbidden_spellings and manifest.cast):
        from src.director.dialogue import fix_names
        fix = lambda t: fix_names(t, list(manifest.forbidden_spellings), list(manifest.cast))
    res = build_captions(sb, render, transcripts if transcripts is not None else cached_transcripts,
                         project_names(manifest) if manifest is not None else (), fix)
    if render is None:
        res.notes.append(f"{rj_path.name} not found: narration start times come from the storyboard layout")
    return res


def cached_transcripts(path: str):
    """The cached ASR transcript of ``path`` or None. Never runs the model."""
    try:
        from src.audio.transcribe import load_cached
        return load_cached(path)
    except Exception as e:
        logger.debug("no cached transcript for %s: %s", path, e)
        return None


# ----------------------------------------------------------------------------- files

def write_sidecars(master: Path, cues: Sequence[Cue]) -> Tuple[Path, Path]:
    """``<stem>.srt`` and ``<stem>.vtt`` beside the master."""
    master = Path(master)
    srt, vtt = master.with_suffix(".srt"), master.with_suffix(".vtt")
    srt.write_text(format_srt(cues), encoding="utf-8")
    vtt.write_text(format_vtt(cues), encoding="utf-8")
    return srt, vtt


def embed_subtitles(master: Path, srt: Path, out: Optional[Path] = None, language: str = "eng") -> Path:
    """A copy of the master with the captions as a ``mov_text`` track (video and audio are stream-copied). The master is
    never written to: the copy is ``<stem>.subs.mp4`` beside it."""
    master = Path(master)
    out = Path(out) if out else master.with_name(master.stem + ".subs.mp4")
    if out.resolve() == master.resolve():
        raise ValueError("refusing to overwrite the master")
    part = out.with_name(out.stem + ".part.mp4")
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(master), "-i", str(srt),
           "-map", "0:v", "-map", "0:a?", "-map", "1:0", "-map_metadata", "0", "-map_chapters", "0",
           "-c", "copy", "-c:s", "mov_text", "-metadata:s:s:0", f"language={language}",
           "-metadata:s:s:0", "title=English captions", "-movflags", "+faststart", str(part)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not part.exists():
        part.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg could not mux the subtitle track: {r.stderr.strip()[-400:]}")
    part.replace(out)
    return out
