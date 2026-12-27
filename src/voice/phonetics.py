"""Pronunciation derivation: IPA from espeak-ng (and optionally Wiktionary), then an
English-readable respelling tuned for a character-level TTS model (F5-TTS).

Pipeline for one word or phrase in language L:

  1. ``ipa_for(text, language)``: Wiktionary IPA when online and found, else espeak-ng with
     the language voice (``pt`` / ``pt-pt`` is European Portuguese, the default for ``pt``).
  2. ``respellings_from_ipa(ipa, language)``: parse the IPA into phones, apply language
     rules (European Portuguese drops unstressed ``ɨ``/``ə`` and says final ``-s`` as "sh",
     French drops a final schwa, etc.), syllabify, spell each syllable with English
     digraphs. Returns up to three alternatives, best first, in three styles:

       * ``spaced``    syllables separated by spaces (e.g. ``Vee luh vayrd``). Best first: in ASR
                       checks of F5 output this was read most reliably
       * ``faithful``  joined syllables (e.g. ``Veeluh vayrd``); F5 sometimes fuses them into
                       a different word, so it ranks last
       * ``english``   what an English ear tends to hear: open ``a`` as ``o``, ``dsh`` as
                       ``dge`` (e.g. ``Set vayr dodge`` for the Portuguese *Sete Verdades*)

Everything here is generic. There are no place lists. Only phoneme and orthography tables.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# espeak-ng
# ---------------------------------------------------------------------------

# Lexicon language code -> espeak-ng voice. ``pt`` means European Portuguese (the espeak
# ``pt`` voice is pt-PT), ``pt-br`` is Brazilian.
ESPEAK_VOICES: Dict[str, str] = {
    "pt": "pt", "pt-pt": "pt", "pt-br": "pt-br",
    "es": "es", "es-es": "es", "es-419": "es-419", "es-mx": "es-419",
    "fr": "fr", "it": "it", "de": "de", "nl": "nl", "ca": "ca", "gl": "es",
    "pl": "pl", "sv": "sv", "da": "da", "nb": "nb", "fi": "fi", "tr": "tr", "cs": "cs",
    "ru": "ru", "el": "el", "hu": "hu", "ro": "ro", "la": "la", "eu": "eu",
    "en": "en-us", "en-us": "en-us", "en-gb": "en-gb",
}


def espeak_available() -> bool:
    return shutil.which("espeak-ng") is not None


def espeak_ipa(text: str, language: str) -> str:
    """IPA from espeak-ng for ``text`` in ``language``. Empty string if unavailable."""
    exe = shutil.which("espeak-ng")
    if not exe:
        return ""
    voice = ESPEAK_VOICES.get(language.lower(), language.lower())
    try:
        out = subprocess.run([exe, "-v", voice, "-q", "--ipa", text], capture_output=True, text=True, timeout=15)
    except Exception as exc:  # pragma: no cover - environment dependent
        logger.warning("espeak-ng failed for %r: %s", text, exc)
        return ""
    if out.returncode != 0:
        return ""
    return re.sub(r"\s+", " ", out.stdout.replace("_", " ")).strip()


# ---------------------------------------------------------------------------
# Wiktionary (optional, cached, graceful offline)
# ---------------------------------------------------------------------------

_WIKT_LANG = {"en": "English", "pt": "Portuguese", "pt-pt": "Portuguese", "pt-br": "Portuguese", "es": "Spanish", "fr": "French",
              "it": "Italian", "de": "German", "nl": "Dutch", "ca": "Catalan", "gl": "Galician"}
_WIKT_API = "https://en.wiktionary.org/w/api.php"


def _http_get(url: str, timeout: float = 4.0) -> str:  # pragma: no cover - network
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "movie-maker-lexicon/1.0 (local pronunciation lookup)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", "replace")


def parse_wiktionary_ipa(html: str, language_name: str, prefer_region: Optional[str] = None) -> Optional[str]:
    """Pull the first IPA transcription from the section of ``language_name`` in rendered HTML.

    ``prefer_region`` (e.g. ``Portugal``) picks the line whose label mentions it, if any.
    """
    m = re.search(r'id="%s"' % re.escape(language_name), html)
    if not m:
        return None
    section = html[m.end():]
    nxt = re.search(r"<h2", section)
    if nxt:
        section = section[: nxt.start()]
    lines = re.findall(r"<li>(.*?)</li>", section, flags=re.S)
    cands: List[Tuple[str, str]] = []
    for line in lines:
        ipas = re.findall(r'<span class="IPA[^"]*"[^>]*>(.*?)</span>', line, flags=re.S)
        if not ipas:
            continue
        label = re.sub(r"<[^>]+>", "", line.split('<span class="IPA')[0])
        ipa = re.sub(r"<[^>]+>", "", ipas[0]).strip()
        ipa = ipa.strip("/[]").replace("(", "").replace(")", "")
        if ipa:
            cands.append((label, ipa))
    if not cands:
        return None
    if prefer_region:
        for label, ipa in cands:
            if prefer_region.lower() in label.lower():
                return ipa
    return cands[0][1]


class WiktionaryIPA:
    """Cached Wiktionary IPA lookups. Offline or missing entries are cached negatively for
    the process and persisted only when a real answer (or a clean miss) came back."""

    def __init__(self, cache_path: Optional[Path] = None, fetcher: Optional[Callable[[str], str]] = None,
                 enabled: bool = True):
        self.cache_path = Path(cache_path) if cache_path else None
        self.fetcher = fetcher or _http_get
        self.enabled = enabled
        self._offline = False
        self._cache: Dict[str, Optional[str]] = {}
        if self.cache_path and self.cache_path.exists():
            try:
                self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}

    def has_english_entry(self, word: str) -> bool:
        """True when Wiktionary has an English section with a pronunciation for ``word`` (offline: False)."""
        return bool(self.lookup(word, "en"))

    def lookup(self, word: str, language: str) -> Optional[str]:
        lang_name = _WIKT_LANG.get(language.lower())
        if not self.enabled or not lang_name or " " in word.strip():
            return None
        key = f"{language.lower()}:{word}"
        if key in self._cache:
            return self._cache[key]
        if self._offline:
            return None
        title = word[0].lower() + word[1:] if word[:1].isupper() and word.lower() != word else word
        result: Optional[str] = None
        try:
            for t in dict.fromkeys([word, title]):
                url = f"{_WIKT_API}?action=parse&format=json&prop=text&redirects=1&page={_quote(t)}"
                data = json.loads(self.fetcher(url))
                html = data.get("parse", {}).get("text", {}).get("*", "")
                region = "Portugal" if language.lower() in ("pt", "pt-pt") else None
                result = parse_wiktionary_ipa(html, lang_name, region)
                if result:
                    break
        except Exception as exc:
            if "HTTP Error 404" not in str(exc):
                logger.info("Wiktionary unavailable (%s); using espeak-ng only", exc)
                self._offline = True
                return None
        self._cache[key] = result
        if self.cache_path:
            try:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(json.dumps(self._cache, ensure_ascii=False, indent=1), encoding="utf-8")
            except OSError:
                pass
        return result


def _quote(s: str) -> str:
    from urllib.parse import quote

    return quote(s.replace(" ", "_"))


def ipa_for(text: str, language: str, wiktionary: Optional[WiktionaryIPA] = None) -> Tuple[str, str]:
    """Return ``(ipa, source)`` where source is ``wiktionary``, ``espeak`` or ``none``."""
    if wiktionary is not None:
        got = wiktionary.lookup(text, language)
        if got:
            return got, "wiktionary"
    ipa = espeak_ipa(text, language)
    return (ipa, "espeak") if ipa else ("", "none")


# ---------------------------------------------------------------------------
# IPA parsing
# ---------------------------------------------------------------------------

_VOWEL_BASES = set("aeiouyɑɐɒɔəɛɜɨɪʊʏøœæɵɯɘɤɞ")
_COMBINING = {"̃", "̩", "̯", "͡", "͜", "ː", "ˑ", "ʰ", "ʲ", "ʷ", "̥", "̆"}
_DIPHTHONGS = {"aɪ": "eye", "eɪ": "ay", "aʊ": "ow", "ɔɪ": "oy", "oʊ": "oh", "əʊ": "oh", "ɐɪ": "eye", "ɐʊ": "ow",
               "ɛɪ": "ay", "ɐ̃ʊ̃": "ow", "ɐ̃ɪ̃": "eye", "õɪ̃": "oy", "ʊɐ": "oo-uh", "ɪə": "ee-uh", "ɛə": "air",
               "ɔʊ": "oh", "aɪ̯": "eye", "aʊ̯": "ow"}
_AFFRICATES = {"tʃ": "ch", "dʒ": "j", "ts": "ts", "dz": "dz", "tɕ": "ch", "dʑ": "j"}


@dataclass
class Phone:
    sym: str
    stress: int = 0  # 0 none, 1 primary, 2 secondary (set on the vowel of a stressed syllable)

    @property
    def is_vowel(self) -> bool:
        base = unicodedata.normalize("NFD", self.sym)[0]
        return base in _VOWEL_BASES or self.sym in _DIPHTHONGS


def _tokenize_ipa(word_ipa: str) -> List[Phone]:
    """Split one IPA word into phones, attaching stress marks to the next vowel."""
    s = unicodedata.normalize("NFD", word_ipa.replace("ç", "x"))
    s = s.replace("ˈ", " ˈ").replace("ˌ", " ˌ")  # markers sit before a syllable
    phones: List[Phone] = []
    pending = 0
    i = 0
    chars = list(s)
    # group base char with its modifiers
    groups: List[str] = []
    while i < len(chars):
        c = chars[i]
        if c in (" ", "."):
            i += 1
            continue
        if c in ("ˈ", "ˌ"):
            groups.append(c)
            i += 1
            continue
        g = c
        i += 1
        while i < len(chars) and chars[i] in _COMBINING:
            g += chars[i]
            i += 1
        groups.append(g)
    # merge diphthongs / affricates
    merged: List[str] = []
    i = 0
    while i < len(groups):
        pair = "".join(groups[i:i + 2])
        pair_plain = pair.replace("͡", "").replace("͜", "")
        if i + 1 < len(groups) and (pair in _DIPHTHONGS or pair_plain in _DIPHTHONGS):
            merged.append(pair_plain if pair_plain in _DIPHTHONGS else pair)
            i += 2
        elif i + 1 < len(groups) and pair_plain in _AFFRICATES:
            merged.append(pair_plain)
            i += 2
        else:
            merged.append(groups[i])
            i += 1
    for g in merged:
        if g == "ˈ":
            pending = 1
            continue
        if g == "ˌ":
            pending = max(pending, 2) if pending == 0 else pending
            continue
        ph = Phone(g)
        if ph.is_vowel and pending:
            ph.stress = pending
            pending = 0
        phones.append(ph)
    return phones


# ---------------------------------------------------------------------------
# Spelling tables
# ---------------------------------------------------------------------------

_CONS = {
    "p": "p", "b": "b", "t": "t", "d": "d", "k": "k", "ɡ": "g", "g": "g", "f": "f", "v": "v", "s": "s", "z": "z",
    "ʃ": "sh", "ʒ": "zh", "m": "m", "n": "n", "ɲ": "ny", "ŋ": "ng", "l": "l", "ɫ": "l", "ʎ": "ly", "ɾ": "r", "r": "r",
    "ʁ": "r", "ʀ": "r", "ɹ": "r", "ɻ": "r", "h": "h", "x": "kh", "χ": "kh", "ç": "sh", "θ": "th", "ð": "d", "β": "b",
    "ɣ": "g", "ʝ": "y", "j": "y", "w": "w", "ʔ": "", "c": "ky", "ɟ": "gy", "q": "k", "ɸ": "f", "ʋ": "v",
    "ɕ": "sh", "ʑ": "zh", "ɳ": "n", "ɭ": "l", "ʈ": "t", "ɖ": "d", "ɽ": "r", "ɦ": "h", "ʕ": "", "ħ": "h",
    "ch": "ch", "j_aff": "j",
}
_CONS.update({"tʃ": "ch", "dʒ": "j", "ts": "ts", "dz": "dz", "tɕ": "ch", "dʑ": "j"})

# vowel -> (open syllable spelling, closed syllable spelling)
_VOW = {
    "i": ("ee", "ee"), "ɪ": ("ih", "i"), "e": ("ay", "ay"), "ɛ": ("eh", "e"), "æ": ("a", "a"), "a": ("ah", "ah"),
    "ɑ": ("ah", "ah"), "ɐ": ("uh", "u"), "ɒ": ("o", "o"), "ɔ": ("aw", "o"), "o": ("oh", "oh"), "ʊ": ("oo", "oo"),
    "u": ("oo", "oo"), "ə": ("uh", "uh"), "ɜ": ("er", "er"), "ɨ": ("uh", "uh"), "y": ("ew", "ew"), "ʏ": ("ew", "ew"),
    "ø": ("uh", "uh"), "œ": ("uh", "uh"), "ɯ": ("oo", "oo"), "ɵ": ("uh", "uh"), "ɘ": ("uh", "uh"),
}
_NASAL_CODA = {"ɐ": "uhn", "a": "ahn", "ɑ": "ahn", "e": "ayn", "ɛ": "en", "i": "een", "o": "ohn", "ɔ": "awn", "u": "oon",
               "ɨ": "in", "ɪ": "in", "ə": "uhn", "ʊ": "oon"}


def _strip(sym: str) -> Tuple[str, bool, bool]:
    """Return (base symbol, nasal, long)."""
    d = unicodedata.normalize("NFD", sym)
    nasal = "̃" in d
    long_ = "ː" in d
    base = "".join(ch for ch in d if ch not in _COMBINING and ch != "ː")
    return base, nasal, long_


@dataclass
class Syllable:
    onset: List[Phone]
    nucleus: List[Phone]
    coda: List[Phone]

    @property
    def stress(self) -> int:
        return max((p.stress for p in self.nucleus), default=0)


def _syllabify(phones: List[Phone]) -> List[Syllable]:
    vowel_idx = [i for i, p in enumerate(phones) if p.is_vowel]
    if not vowel_idx:
        return [Syllable(phones, [], [])] if phones else []
    # nuclei: adjacent vowels stay together only if they form a listed diphthong (already merged)
    syls: List[Syllable] = []
    bounds: List[int] = [0]
    for a, b in zip(vowel_idx, vowel_idx[1:]):
        cluster = phones[a + 1:b]
        if not cluster:
            split = b  # hiatus
        elif len(cluster) == 1:
            split = a + 1
        else:
            # two or more consonants: keep a valid onset (stop/fricative + l/r, s + stop) with the next vowel
            last2 = (_strip(cluster[-2].sym)[0], _strip(cluster[-1].sym)[0])
            valid = (last2[0] in "pbtdkɡgfv" and last2[1] in "lɾrɹ") or (last2[0] == "s" and last2[1] in "ptk")
            split = b - 2 if valid else b - 1
            split = max(split, a + 1)
        bounds.append(split)
    bounds.append(len(phones))
    for k, a in enumerate(vowel_idx):
        start = bounds[k] if k else 0
        end = bounds[k + 1]
        seg = phones[start:end]
        rel = a - start
        syls.append(Syllable(seg[:rel], [seg[rel]], seg[rel + 1:]))
    return syls


@dataclass
class Style:
    name: str
    drop_reduced: bool = True       # European Portuguese / French elision of ɨ, ə
    syllable_sep: str = ""
    open_a_as_o: bool = False       # english-ear style: stressed closed "a" heard as "o"
    affricate_dsh: bool = False     # d+ʃ at a word end heard as "dge"
    keep_reduced_as: str = ""       # what to write for kept reduced vowels


STYLES = {
    "faithful": Style("faithful", drop_reduced=True, syllable_sep=""),
    "spaced": Style("spaced", drop_reduced=True, syllable_sep=" "),
    "english": Style("english", drop_reduced=True, syllable_sep=" ", open_a_as_o=True, affricate_dsh=True),
}

_REDUCING_LANGS = {"pt", "pt-pt", "fr"}


def _spell_cons(seq: List[Phone]) -> str:
    out = []
    for p in seq:
        base, _, _ = _strip(p.sym)
        out.append(_CONS.get(p.sym, _CONS.get(base, base)))
    return "".join(out)


def _spell_nucleus(ph: Phone, closed: bool, nasal_follow: bool, style: Style) -> str:
    """``nasal_follow``: a nasal consonant follows, so a nasal vowel needs no extra "n"."""
    if ph.sym in _DIPHTHONGS:
        return _DIPHTHONGS[ph.sym]
    base, nasal, _ = _strip(ph.sym)
    if nasal:
        if nasal_follow:
            return _VOW.get(base, ("uh", "u"))[1 if closed else 0]
        return _NASAL_CODA.get(base, _VOW.get(base, ("uh", "u"))[0] + "n")
    spell = _VOW.get(base, (base, base))[1 if closed else 0]
    if style.open_a_as_o and base in ("a", "ɑ") and closed and ph.stress:
        return "o"
    return spell


def _word_to_phones(word_ipa: str, language: str, style: Style) -> List[Phone]:
    phones = _tokenize_ipa(word_ipa)
    lang = language.lower()
    if lang in _REDUCING_LANGS and style.drop_reduced:
        keep: List[Phone] = []
        for i, p in enumerate(phones):
            base, nasal, _ = _strip(p.sym)
            if base in ("ɨ", "ə") and p.stress == 0 and not nasal:
                # final reduced vowel is dropped. A medial one is dropped when it sits between
                # consonants (European Portuguese elision), kept as a mark-free vowel otherwise.
                prev_c = i > 0 and not phones[i - 1].is_vowel
                next_c = i + 1 < len(phones) and not phones[i + 1].is_vowel
                consonants_only = all(not q.is_vowel for j, q in enumerate(phones) if j != i)
                hard_cluster = i == len(phones) - 1 and i >= 2 and not phones[i - 1].is_vowel and not phones[i - 2].is_vowel \
                    and _strip(phones[i - 1].sym)[0] not in "sʃzʒ" \
                    and _strip(phones[i - 2].sym)[0] not in "sʃzʒ"
                if consonants_only or hard_cluster:
                    pass  # dropping would leave nothing readable
                elif i == len(phones) - 1 or (prev_c and next_c):
                    continue
            keep.append(p)
        if keep:
            phones = keep
    return phones


def _spell_word(word_ipa: str, language: str, style: Style) -> str:
    phones = _word_to_phones(word_ipa, language, style)
    if not phones:
        return ""
    if style.affricate_dsh:
        # word-final d+ʃ (European Portuguese -des/-dos) is heard by English ears as "dge"
        if len(phones) >= 2 and _strip(phones[-2].sym)[0] == "d" and _strip(phones[-1].sym)[0] == "ʃ":
            phones = phones[:-2] + [Phone("dʒ")]
    phones = [Phone("n", p.stress) if (_strip(p.sym)[0] == "ŋ" and i + 1 < len(phones)
                                       and _strip(phones[i + 1].sym)[0] in "tdsʃzʒ") else p
              for i, p in enumerate(phones)]
    syls = _syllabify(phones)
    if not syls:
        return ""
    parts: List[str] = []
    for k, s in enumerate(syls):
        closed = bool(s.coda)
        onset = _spell_cons(s.onset)
        coda = _spell_cons(s.coda)
        if not s.nucleus:
            parts.append(onset + coda)
            continue
        follow = (s.coda[:1] or (syls[k + 1].onset[:1] if k + 1 < len(syls) else []))
        nasal_follow = bool(follow) and _strip(follow[0].sym)[0] in ("n", "m", "ɲ", "ŋ")
        nuc = _spell_nucleus(s.nucleus[0], closed, nasal_follow, style)
        # a trailing nasal consonant after an already-spelled nasal vowel would double up
        text = onset + nuc + coda
        # English-ear dge: "j" after a vowel at a word end reads better as "dge"
        if style.affricate_dsh and k == len(syls) - 1 and text.endswith("j") and not text.endswith("dj"):
            text = text[:-1] + "dge"
        parts.append(text)
    sep = style.syllable_sep
    out = parts[0]
    for prev, cur in zip(parts, parts[1:]):
        out += (sep if sep else (" " if _needs_split(prev, cur) else "")) + cur
    return out


def _needs_split(prev: str, cur: str) -> bool:
    """Joined syllables need a break where the letters would fuse into a different sound."""
    if not prev or not cur:
        return False
    return prev[-1] in "aeiouy" and cur[0] in "aeiouy"


def respellings_from_ipa(ipa: str, language: str, max_alternatives: int = 3) -> List[str]:
    """Up to ``max_alternatives`` distinct English-readable respellings, best first.

    ``ipa`` may hold several space-separated words (a phrase). Word boundaries are kept.
    """
    words = [w for w in re.split(r"\s+", ipa.strip()) if w]
    if not words:
        return []
    out: List[str] = []
    for name in ("spaced", "english", "faithful"):
        style = STYLES[name]
        text = " ".join(t for t in (_spell_word(w, language, style) for w in words) if t)
        if text and text not in out:
            out.append(text)
    return out[:max_alternatives]


def capitalise_like(source: str, respelling: str) -> str:
    """Give a respelling the capitalisation pattern of the written word (Title or UPPER)."""
    if not respelling:
        return respelling
    src_words = source.split()
    rs_words = respelling.split()
    if len(src_words) == len(rs_words):
        return " ".join(_cap_word(s, r) for s, r in zip(src_words, rs_words))
    return respelling[0].upper() + respelling[1:] if source[:1].isupper() else respelling


def _cap_word(src: str, rs: str) -> str:
    if src[:1].isupper() and len(src) > 1 and src.isupper():
        return rs.upper()
    if src[:1].isupper():
        return rs[:1].upper() + rs[1:]
    return rs
