"""Foreign-word candidate detection for narration text.

Generic and data free: it uses an English word list (the system dictionary, if present),
orthographic evidence per language (``src.voice.langid``), capitalisation and the project's
own dominant foreign language. Nothing here names a place.

A *candidate* is a phrase or word the TTS is likely to mangle: a proper noun that is not an
English word, a word with diacritics, or a lowercase word that looks foreign and is not in the
English dictionary.
"""

from __future__ import annotations

import re
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from src.voice.langid import (ALL_CONNECTORS, LangGuess, guess_phrase, has_diacritics, romance_plausible,
                              score_token, strip_diacritics)

_TOKEN = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*", re.UNICODE)
_SENT_END = re.compile(r"[.!?…]['\"”’)]*\s*$")

_DICT_PATHS = ("/usr/share/dict/words", "/usr/share/dict/web2", "/usr/share/dict/propernames")
_ENGLISH: Optional[Set[str]] = None
_EXONYMS: Optional[Set[str]] = None


def english_exonyms() -> Set[str]:
    """Names with an established English form (data/exonyms.txt). Kept as English, never respelled."""
    global _EXONYMS
    if _EXONYMS is None:
        path = Path(__file__).parent / "data" / "exonyms.txt"
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        _EXONYMS = {l.strip().lower() for l in lines if l.strip() and not l.startswith("#")}
    return _EXONYMS


def is_exonym(phrase: str) -> bool:
    return phrase.strip().lower() in english_exonyms()


def english_words(extra: Iterable[str] = ()) -> Set[str]:
    """Lowercased English word set from the system dictionary (empty when none is installed)."""
    global _ENGLISH
    if _ENGLISH is None:
        words: Set[str] = set()
        for p in _DICT_PATHS:
            try:
                for line in Path(p).read_text(encoding="utf-8", errors="ignore").splitlines():
                    line = line.strip()
                    if line:
                        words.add(line.lower())
            except OSError:
                continue
        _ENGLISH = words
    return _ENGLISH | {w.lower() for w in extra} if extra else _ENGLISH


def _variants(w: str) -> List[str]:
    """Spelling variants to try against the dictionary (inflections and British spellings)."""
    v = [w]
    for suf, rep in (("'s", ""), ("’s", ""), ("s", ""), ("es", ""), ("ies", "y"), ("ed", ""), ("ed", "e"),
                     ("ing", ""), ("ing", "e"), ("ly", ""), ("er", ""), ("est", ""), ("ness", ""), ("ful", "")):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            v.append(w[: len(w) - len(suf)] + rep)
    # British -> American
    for pat, rep in ((r"our(s|ed|ing)?$", r"or\1"), (r"re(s)?$", r"er\1"), (r"ise(s|d)?$", r"ize\1"), (r"yse(s|d)?$", r"yze\1"),
                     (r"ogue$", "og"), (r"ence$", "ense"), (r"ll(ed|ing)$", r"l\1")):
        n = re.sub(pat, rep, w)
        if n != w:
            v.append(n)
            v.append(n.rstrip("s")) if n.endswith("s") else None
    return v


def is_english(token: str, extra: Iterable[str] = ()) -> Optional[bool]:
    """True/False for membership in the English word list, or None when no list is available."""
    words = english_words(extra)
    if not words:
        return None
    t = unicodedata.normalize("NFC", token.lower())
    if any(ord(c) > 127 for c in t):
        return False
    parts = re.split(r"[\-]", t)
    return all(any(v in words for v in _variants(p)) for p in parts if p)


@dataclass
class Candidate:
    word: str                      # the surface form as written (most frequent casing)
    language_guess: str            # ISO-ish code: pt, es, fr, it, de, ... or "und" when unknown
    reason: str                    # human readable explanation
    occurrences: int = 1
    score: float = 0.0             # evidence strength, higher is more certain
    kind: str = "proper"           # proper | word
    contexts: List[str] = field(default_factory=list)  # a few example sentences

    def to_dict(self) -> dict:
        return {"word": self.word, "language_guess": self.language_guess, "reason": self.reason,
                "occurrences": self.occurrences, "score": round(self.score, 2), "kind": self.kind,
                "contexts": self.contexts[:3]}


@dataclass
class _Unit:
    tokens: List[str]
    surface: str
    kind: str
    initial_dropped: bool
    context: str


def _sentence_of(text: str, start: int, end: int) -> str:
    a = max(text.rfind(".", 0, start), text.rfind("!", 0, start), text.rfind("?", 0, start)) + 1
    m = re.search(r"[.!?]", text[end:])
    b = end + m.end() if m else len(text)
    return text[a:b].strip()


def _units(text: str, known_english: Iterable[str]) -> List[_Unit]:
    toks = list(_TOKEN.finditer(text))
    units: List[_Unit] = []
    i = 0
    n = len(toks)

    def sentence_initial(k: int) -> bool:
        if k == 0:
            return True
        before = text[: toks[k].start()]
        return bool(_SENT_END.search(before)) or before.rstrip().endswith((":", "—", "“", '"', "("))

    while i < n:
        t = toks[i].group()
        if t[:1].isupper() and len(t) > 1:
            j = i
            span = [toks[i]]
            j = i + 1
            while j < n:
                tj = toks[j].group()
                gap = text[toks[j - 1].end(): toks[j].start()]
                if gap.strip(" ") != "":  # punctuation breaks a name
                    break
                if tj[:1].isupper():
                    span.append(toks[j])
                    j += 1
                elif tj in ALL_CONNECTORS and j + 1 < n and toks[j + 1].group()[:1].isupper() \
                        and text[toks[j].end(): toks[j + 1].start()].strip(" ") == "":
                    span.append(toks[j])
                    j += 1
                else:
                    break
            span = [s for s in span if len(s.group()) > 1 or s.group().lower() in ALL_CONNECTORS]
            words = [re.sub(r"['\u2019]s$", "", s.group()) for s in span]
            dropped = False
            # sentence-initial English word is just capitalised by position
            if sentence_initial(i):
                first = words[0]
                eng = is_english(first, known_english)
                if (eng or first.lower() in ("the", "a", "an", "i")) and not has_diacritics(first):
                    words = words[1:]
                    span = span[1:]
                    dropped = True
            # trailing connector can't end a name
            while words and words[-1] in ALL_CONNECTORS:
                words.pop()
                span.pop()
            if words:
                s0, e0 = span[0].start(), span[-1].end()
                surface = re.sub(r"['\u2019]s$", "", text[s0:e0])
                units.append(_Unit(words, surface, "proper", dropped, _sentence_of(text, s0, e0)))
            i = j
        else:
            if len(t) >= 4 and "'" not in t and "’" not in t:
                units.append(_Unit([t], t, "word", False, _sentence_of(text, toks[i].start(), toks[i].end())))
            i += 1
    return units


def detect_candidates(texts: Iterable[str], base_language: str = "en", hints: Sequence[str] = (),
                      known_english: Iterable[str] = (), skip: Iterable[str] = ()) -> List[Candidate]:
    """Find words and phrases in ``texts`` that a TTS is likely to mispronounce.

    * ``hints``: likely foreign languages of the project (e.g. ``["pt"]``); used when a word
      has no orthographic evidence of its own.
    * ``known_english``: extra words to treat as English (reviewed and fine as written).
    * ``skip``: surface forms to ignore (already in the lexicon, any status).

    Returns candidates sorted by evidence then frequency.
    """
    texts = [t for t in texts if t and t.strip()]
    skip_l = {s.lower() for s in skip}
    known = list(known_english)
    base = base_language.split("-")[0].lower()

    raw: "OrderedDict[str, dict]" = OrderedDict()
    for text in texts:
        for u in _units(text, known):
            key = u.surface.lower()
            if key in skip_l or is_exonym(key):
                continue
            words = u.tokens
            non_conn = [w for w in words if w.lower() not in ALL_CONNECTORS or len(words) == 1]
            flags = [is_english(w, known) for w in non_conn]
            diac = any(has_diacritics(w) for w in words)
            evidence = guess_phrase(words)
            strong = diac or evidence.score >= 1.5
            needs_context = False
            if u.kind == "proper":
                unknown = any(f is False for f in flags)
                if not (unknown or strong):
                    continue
            else:
                unknown = all(f is False for f in flags)
                if not unknown:
                    continue
                if not strong:
                    if not romance_plausible(words[0], strict=True):
                        continue
                    needs_context = True  # kept only if the project has a foreign language
            entry = raw.setdefault(key, {"surfaces": {}, "tokens": words, "kind": u.kind, "ev": evidence,
                                         "diac": diac, "contexts": [], "unknown": unknown, "needs_context": needs_context})
            entry["surfaces"][u.surface] = entry["surfaces"].get(u.surface, 0) + 1
            if u.context not in entry["contexts"] and len(entry["contexts"]) < 3:
                entry["contexts"].append(u.context)

    # dominant foreign language of the text, voted by strong evidence
    votes: Dict[str, float] = {}
    for e in raw.values():
        g: LangGuess = e["ev"]
        if g.score >= 1.5:
            votes[g.language] = votes.get(g.language, 0.0) + g.score * sum(e["surfaces"].values())
    dominant = max(votes, key=votes.get) if votes else None
    dominant = None if dominant == base else dominant
    hint_langs = [h for h in hints] or ([dominant] if dominant else [])

    out: List[Candidate] = []
    for key, e in raw.items():
        if e["needs_context"] and not hint_langs:
            continue
        words = e["tokens"]
        g: LangGuess = e["ev"]
        reasons: List[str] = []
        if g.score > 0:
            lang = g.language
            reasons.append(f"{lang} spelling: {', '.join(g.reasons)}")
        elif e["kind"] == "word" or romance_plausible(words[0]) or any(romance_plausible(w) for w in words):
            lang = (hint_langs[0].split("-")[0] if hint_langs else "und")
            if hint_langs and not all(romance_plausible(w) or w.lower() in ALL_CONNECTORS for w in words):
                # mixed or English-shaped words: not safe to assume the project language
                lang = "und"
            if lang != "und":
                reasons.append(f"no spelling evidence; assumed project language {lang}")
        else:
            lang = "und"
        if e["diac"]:
            reasons.insert(0, "diacritics")
        if e["kind"] == "proper":
            reasons.insert(0, "capitalised, not an English dictionary word" if e["unknown"] else "proper name with foreign spelling")
        else:
            reasons.insert(0, "lowercase word not in the English dictionary")
        if lang == "und":
            reasons.append("language unknown")
        surface = max(e["surfaces"], key=lambda s: (e["surfaces"][s], s))
        out.append(Candidate(word=surface, language_guess=lang, reason="; ".join(reasons),
                             occurrences=sum(e["surfaces"].values()), score=g.score + (0.5 if e["diac"] else 0.0),
                             kind=e["kind"], contexts=e["contexts"]))
    out.sort(key=lambda c: (-c.score, -c.occurrences, c.word.lower()))
    return out
