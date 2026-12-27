"""Token and phrase language guessing from orthography, with no external model.

Evidence comes from generic spelling features: diacritics, digraphs, word endings and
function words per language. A project can also pass ``hints`` (its likely foreign
languages) which break ties for words with no evidence of their own, and the detector
adds a data-driven ``dominant`` language voted from the strongest words in the same text.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# language -> list of (regex on lowercased token, weight, label)
_RULES: Dict[str, List[Tuple[str, float, str]]] = {
    "pt": [
        (r"[ãõ]", 3.0, "tilde vowel"), (r"ç", 1.5, "cedilla"), (r"ão|ões|ães", 3.0, "-ão/-ões ending"),
        (r"nh|lh", 1.5, "nh/lh digraph"), (r"dade(s)?$", 2.0, "-dade ending"), (r"[êô]", 1.0, "circumflex"),
        (r"inho$|inha$|inhos$|inhas$", 1.5, "-inho ending"), (r"[áíú]", 0.5, "acute vowel"), (r"gem$|agem$", 0.5, "-agem"),
        (r"çã", 2.0, "-ção"), (r"(eir[ao]s?)$", 1.0, "-eira/-eiro ending"),
    ],
    "es": [
        (r"ñ", 3.0, "enye"), (r"[¿¡]", 3.0, "inverted punctuation"), (r"ción$|ciones$|sión$", 3.0, "-ción ending"),
        (r"ll", 0.7, "ll digraph"), (r"[áéíóú]", 0.5, "acute vowel"), (r"(ez|iz)$", 0.8, "-ez ending"),
        (r"(ito|ita|itos|itas)$", 0.8, "-ito ending"), (r"üe|üi", 1.5, "diaeresis"),
    ],
    "fr": [
        (r"[èêàùûîôœëï]", 2.0, "french diacritic"), (r"eau(x)?$", 3.0, "-eau ending"), (r"(ette|oux|aire|ois|oise)$", 1.5, "french ending"),
        (r"ç", 1.0, "cedilla"), (r"[a-z]ée?s?$", 1.0, "-ée ending"), (r"(ou|ai|eu)x$", 1.0, "-x ending"), (r"ille$", 1.0, "-ille"),
        (r"(ment|tion)$", 0.2, "-ment"), (r"qu[ei]", 0.5, "que/qui"),
    ],
    "it": [
        (r"zione$|zioni$", 3.0, "-zione ending"), (r"(ello|ella|etto|etta|ini|ino|ina)$", 1.0, "italian ending"),
        (r"cch|ggi|gli|sci", 1.5, "italian digraph"), (r"[àèìòù]", 1.0, "grave vowel"), (r"gn[aeiou]", 0.5, "gn"),
    ],
    "de": [
        (r"[äöüß]", 3.0, "umlaut/eszett"), (r"sch", 1.5, "sch"), (r"(berg|burg|stein|heim|dorf|bach|feld)$", 2.0, "german place ending"),
        (r"tz|pf", 1.0, "tz/pf"), (r"(ung|keit|heit)$", 1.5, "-ung ending"), (r"^(schl|schm|schn|schr)", 1.0, "sch cluster"),
    ],
    "nl": [(r"(ij|oe|uu)", 1.0, "dutch digraph"), (r"(?:vliet|dijk|veld|burg)$", 1.5, "dutch ending")],
    "ca": [(r"l·l|ny$|ix$", 2.0, "catalan"), (r"[àèòéíóú]", 0.5, "accent")],
    "pl": [(r"[ąęłńśźż]", 3.0, "polish letter"), (r"(cz|sz|rz)", 1.0, "polish digraph")],
    "cs": [(r"[ěřůčšž]", 3.0, "czech letter")],
    "tr": [(r"[ğışİ]", 3.0, "turkish letter")],
    "da": [(r"[æøå]", 2.0, "nordic letter")],
}

# Function words that join proper-noun phrases ("Pico do Facho", "Plaza de Armas"). Languages
# share some, so each vote is weak but they add up with the neighbours' own evidence.
FUNCTION_WORDS: Dict[str, Tuple[str, ...]] = {
    "pt": ("do", "da", "dos", "das", "de", "e"),
    "es": ("del", "de", "la", "las", "los", "el", "y"),
    "fr": ("du", "des", "de", "le", "la", "les", "sur", "sous", "en"),
    "it": ("di", "del", "della", "dei", "delle", "da", "al"),
    "de": ("von", "zu", "der", "am", "im", "an", "bei"),
    "nl": ("van", "de", "het", "ter"),
}
# Words that indicate a language only because of that one function word (strong cases)
_STRONG_FUNCTION = {"pt": {"do", "da", "dos", "das"}, "es": {"del", "los", "las"}, "fr": {"du", "des", "sur"},
                    "it": {"della", "dei", "delle"}, "de": {"von", "zu"}, "nl": {"van", "ter"}}
ALL_CONNECTORS = frozenset(w for ws in FUNCTION_WORDS.values() for w in ws)

# Typical English-only letter patterns; a token with one of these is unlikely to be a Romance place name
_ENGLISH_SHAPE = re.compile(r"(th|ght|ough|wh|oo|ee|ck|sh|wr|kn|dg|ph)|^[^aeiou]*$|[kwy]")

# Vowel-final or common-ending plausibility for dominant-language inference
_ROMANCE_END = re.compile(r"(o|a|as|os|es|e|ão|ões|ar|al|el|il|ol|ul|ado|ada|idos?|idas?|ejo)$")


@dataclass
class LangGuess:
    language: str
    score: float
    reasons: List[str] = field(default_factory=list)


def strip_diacritics(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def has_diacritics(s: str) -> bool:
    return strip_diacritics(s) != unicodedata.normalize("NFC", s) and any(ord(c) > 127 for c in s)


def score_token(token: str) -> Dict[str, LangGuess]:
    """Per-language evidence for one token (lowercased orthography)."""
    t = unicodedata.normalize("NFC", token.lower())
    out: Dict[str, LangGuess] = {}
    for lang, rules in _RULES.items():
        total = 0.0
        reasons: List[str] = []
        for pat, w, label in rules:
            if re.search(pat, t):
                total += w
                reasons.append(label)
        if t in _STRONG_FUNCTION.get(lang, ()):
            total += 1.5
            reasons.append("function word")
        if total:
            out[lang] = LangGuess(lang, total, reasons)
    return out


def guess_phrase(tokens: Sequence[str], hints: Sequence[str] = (), dominant: Optional[str] = None) -> LangGuess:
    """Best language for a phrase, summing evidence over tokens.

    With no evidence at all it falls back to the first hint, then the dominant language of the
    text, then ``und`` (unknown).
    """
    totals: Dict[str, LangGuess] = {}
    for tok in tokens:
        for lang, g in score_token(tok).items():
            cur = totals.setdefault(lang, LangGuess(lang, 0.0, []))
            cur.score += g.score
            cur.reasons.extend(r for r in g.reasons if r not in cur.reasons)
    # Tie-break and boost with project hints
    for h in hints:
        base = h.split("-")[0].lower()
        if base in totals:
            totals[base].score += 0.25
    if totals:
        best = max(totals.values(), key=lambda g: g.score)
        return best
    for h in hints:
        return LangGuess(h.split("-")[0].lower(), 0.0, ["project language hint"])
    if dominant:
        return LangGuess(dominant, 0.0, ["dominant language in this text"])
    return LangGuess("und", 0.0, [])


def english_shaped(token: str) -> bool:
    """True when the spelling has patterns that are English-only (so a bare unknown word is
    probably English, not a foreign word we would have to respell)."""
    return bool(_ENGLISH_SHAPE.search(token.lower()))


_ROMANCE_END_STRICT = re.compile(r"(o|a|as|os|ão|ões|ado|ada|ido|ida)$")


def romance_plausible(token: str, strict: bool = False) -> bool:
    t = strip_diacritics(token.lower())
    return bool((_ROMANCE_END_STRICT if strict else _ROMANCE_END).search(t)) and not english_shaped(t)
