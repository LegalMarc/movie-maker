"""Per-project pronunciation lexicon: the shared interface for the voice engine, the review
page (Pronunciation tab) and the planner.

File: ``projects/<name>/lexicon.yaml``::

    version: 1
    languages: [pt-pt]            # optional hints: likely foreign languages of this project
    entries:
      - word: Vila Verde          # exact surface form, multiword allowed, matched case-insensitively
        language: pt-pt
        ipa: vˈilɐ vˈeɾdɨ
        respelling: Veeluh vayrd # what the TTS is given instead of ``word``
        alternatives: [Vee luh vayrd]
        status: needs_review      # auto | needs_review | approved | rejected
        source: espeak            # espeak | wiktionary | manifest | human
        notes: ""

Statuses: ``approved`` and ``auto`` entries are applied to narration. ``needs_review`` entries
are applied only when ``include_unreviewed=True`` (the review page's preview does). ``rejected``
means "leave this word as written" and also stops the scanner from flagging it again.

Public API (stable): ``Lexicon.load / save / entries / get / upsert / respell / apply_to``,
``detect_candidates`` and ``Candidate`` (from ``src.voice.detect``), ``Lexicon.derive``.
Backward compatible: ``pronunciations:`` in the manifest is migrated in as approved entries
with ``source: manifest``; a ``lexicon.yaml`` entry for the same word wins.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

import yaml

from src.voice.detect import Candidate, detect_candidates  # noqa: F401  (re-exported)
from src.voice.phonetics import WiktionaryIPA, capitalise_like, ipa_for, respellings_from_ipa

logger = logging.getLogger(__name__)

STATUSES = ("auto", "needs_review", "approved", "rejected")
APPLIED_STATUSES = ("auto", "approved")
LEXICON_VERSION = 1


@dataclass
class Entry:
    word: str
    language: str = ""
    ipa: str = ""
    respelling: str = ""
    alternatives: List[str] = field(default_factory=list)
    status: str = "needs_review"
    source: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"invalid status {self.status!r} for {self.word!r}; one of {STATUSES}")
        self.alternatives = [a for a in (self.alternatives or []) if a and a != self.respelling]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Entry":
        known = {k: d[k] for k in ("word", "language", "ipa", "respelling", "alternatives", "status", "source", "notes") if k in d}
        known["alternatives"] = list(known.get("alternatives") or [])
        for k in ("language", "ipa", "respelling", "source", "notes"):
            if known.get(k) is None:
                known[k] = ""
        return cls(**known)

    @property
    def applies(self) -> bool:
        return bool(self.respelling) and self.respelling != self.word


def _norm(word: str) -> str:
    return re.sub(r"\s+", " ", word.strip()).lower()


def _match_case(matched: str, entry: Entry) -> str:
    """Respelling in the casing of the matched text (exact match keeps the stored respelling)."""
    r = entry.respelling
    if matched == entry.word:
        return r
    letters = [c for c in matched if c.isalpha()]
    if len(letters) > 1 and all(c.isupper() for c in letters):
        return r.upper()
    if matched[:1].isupper():
        return r[:1].upper() + r[1:]
    return r.lower()


class Lexicon:
    """Ordered collection of :class:`Entry`, keyed case-insensitively by ``word``."""

    def __init__(self, path: Optional[Path] = None, entries: Optional[Iterable[Entry]] = None,
                 languages: Optional[Sequence[str]] = None):
        self.path = Path(path) if path else None
        self.languages: List[str] = list(languages or [])
        self._entries: Dict[str, Entry] = {}
        self._regex_cache: Dict[tuple, Optional[re.Pattern]] = {}
        for e in entries or []:
            self._entries[_norm(e.word)] = e

    # ----- persistence -------------------------------------------------------------

    @staticmethod
    def resolve_path(project_root: Union[str, Path]) -> Path:
        p = Path(project_root)
        if p.is_file():
            p = p.parent
        return p / "lexicon.yaml"

    @classmethod
    def load(cls, project_root: Union[str, Path], manifest_pronunciations: Optional[Dict[str, str]] = None) -> "Lexicon":
        """Load ``<project_root>/lexicon.yaml`` (``project_root`` may also be a ``story.yaml`` path).

        The manifest's ``pronunciations`` map (passed in, or read from ``story.yaml`` next to the
        lexicon) is merged in as approved entries unless the lexicon already has that word.
        """
        path = cls.resolve_path(project_root)
        entries: List[Entry] = []
        languages: List[str] = []
        if path.exists():
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            languages = list(data.get("languages") or [])
            entries = [Entry.from_dict(d) for d in data.get("entries") or []]
        lex = cls(path, entries, languages)
        mp = manifest_pronunciations if manifest_pronunciations is not None else _read_manifest_pronunciations(path.parent)
        lex.migrate_pronunciations(mp or {})
        return lex

    def save(self, path: Optional[Path] = None) -> Path:
        target = Path(path) if path else self.path
        if target is None:
            raise ValueError("Lexicon has no path; pass one to save()")
        target.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": LEXICON_VERSION, "languages": self.languages, "entries": [e.to_dict() for e in self.entries]}
        tmp = target.with_suffix(".yaml.tmp")
        tmp.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=100), encoding="utf-8")
        tmp.replace(target)  # atomic: the review page and the watcher never see a half-written file
        self.path = target
        return target

    # ----- access ------------------------------------------------------------------

    @property
    def entries(self) -> List[Entry]:
        return list(self._entries.values())

    def get(self, word: str) -> Optional[Entry]:
        return self._entries.get(_norm(word))

    def __contains__(self, word: str) -> bool:
        return _norm(word) in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def upsert(self, entry: Entry, overwrite_approved: bool = False) -> Entry:
        """Add or replace an entry. An approved entry is never replaced unless asked to."""
        cur = self.get(entry.word)
        if cur is not None and cur.status == "approved" and not overwrite_approved:
            return cur
        self._entries[_norm(entry.word)] = entry
        self._regex_cache.clear()
        return entry

    def remove(self, word: str) -> None:
        self._entries.pop(_norm(word), None)
        self._regex_cache.clear()

    def migrate_pronunciations(self, mapping: Dict[str, str]) -> int:
        """Merge the manifest's ``pronunciations`` map as approved entries. Returns how many were added."""
        added = 0
        for word, resp in (mapping or {}).items():
            if _norm(word) not in self._entries:
                self._entries[_norm(word)] = Entry(word=word, respelling=str(resp), status="approved", source="manifest",
                                                   notes="migrated from manifest pronunciations")
                added += 1
        if added:
            self._regex_cache.clear()
        return added

    def to_dict(self) -> dict:
        return {"version": LEXICON_VERSION, "languages": self.languages, "entries": [e.to_dict() for e in self.entries]}

    # ----- applying ----------------------------------------------------------------

    def _pattern(self, include_unreviewed: bool) -> Optional[re.Pattern]:
        key = (include_unreviewed, tuple((e.word, e.respelling, e.status) for e in self._entries.values()))
        if key in self._regex_cache:
            return self._regex_cache[key]
        statuses = APPLIED_STATUSES + (("needs_review",) if include_unreviewed else ())
        words = [e.word for e in self._entries.values() if e.status in statuses and e.applies]
        if not words:
            self._regex_cache[key] = None
            return None
        words.sort(key=lambda w: (-len(w), w))  # longest match first
        alts = "|".join(r"\s+".join(re.escape(part) for part in w.split()) for w in words)
        pat = re.compile(rf"(?<![\w]){'(?:' + alts + ')'}(?![\w])", re.IGNORECASE | re.UNICODE)
        self._regex_cache = {key: pat}
        return pat

    def respell(self, text: str, include_unreviewed: bool = False) -> str:
        """Return ``text`` with every applicable entry respelled. Whole words and phrases only,
        longest match first, casing of the original preserved. Idempotent on its own output
        unless a respelling contains another entry's word."""
        pat = self._pattern(include_unreviewed)
        if pat is None:
            return text

        def sub(m: re.Match) -> str:
            e = self._entries.get(_norm(m.group(0)))
            return _match_case(m.group(0), e) if e else m.group(0)

        return pat.sub(sub, text)

    apply_to = respell

    def changed_words(self, text: str, include_unreviewed: bool = False) -> List[str]:
        """Surface forms in ``text`` that :meth:`respell` would change."""
        pat = self._pattern(include_unreviewed)
        return [m.group(0) for m in pat.finditer(text)] if pat else []

    # ----- derivation --------------------------------------------------------------

    def derive(self, word: str, language: str = "", wiktionary: Optional[WiktionaryIPA] = None,
               status: str = "needs_review") -> Entry:
        """Build an entry for ``word``: IPA (Wiktionary, else espeak-ng with the language voice)
        and up to three respelling alternatives tuned for F5. Does not store it."""
        lang = language or (self.languages[0] if self.languages else "")
        if not lang or lang == "und":
            return Entry(word=word, language=lang if lang else "und", respelling="", status=status, source="",
                         notes="language unknown: set a language or type a respelling")
        ipa, source = ipa_for(word, lang, wiktionary)
        alts = [capitalise_like(word, r) for r in respellings_from_ipa(ipa, lang)] if ipa else []
        return Entry(word=word, language=lang, ipa=ipa, respelling=alts[0] if alts else "", alternatives=alts[1:],
                     status=status, source=source if ipa else "", notes="" if ipa else "no IPA available (is espeak-ng installed?)")


def _read_manifest_pronunciations(project_dir: Path) -> Dict[str, str]:
    story = Path(project_dir) / "story.yaml"
    if not story.exists():
        return {}
    try:
        data = yaml.safe_load(story.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}
    pr = data.get("pronunciations") or {}
    return {str(k): str(v) for k, v in pr.items()} if isinstance(pr, dict) else {}
