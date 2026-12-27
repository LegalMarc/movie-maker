"""Scan a project's narration for foreign words and fill the lexicon.

``scan_project`` finds candidates in every narration script, derives IPA and respellings, and adds
them as ``needs_review`` entries. Approved and rejected entries are never touched. It can also
pre-render the audio the review page plays, using this naming convention in ``review/pron_audio``:

    lex_<slug>.wav          the entry's current respelling
    lex_<slug>_a<N>.wav     alternative N (1-based)
    each with a sibling .json status file, and ``index.json`` mapping word -> files.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import yaml

from src.voice.detect import Candidate, detect_candidates
from src.voice.langid import strip_diacritics
from src.voice.lexicon import Entry, Lexicon
from src.voice.phonetics import WiktionaryIPA
from src.voice.word_render import DEFAULT_CARRIER


def slug(word: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", strip_diacritics(word).lower()).strip("_") or "word"
    return f"{base[:40]}_{hashlib.md5(word.encode('utf-8')).hexdigest()[:4]}"


def project_dir_of(project) -> Path:
    p = Path(project)
    return p.parent if p.is_file() else p


def project_scripts(project_dir: Path) -> List[Tuple[str, str]]:
    """``[(label, text)]`` for every ``script`` field in story.yaml (chapters, cold open, reprise, ...)."""
    story = Path(project_dir) / "story.yaml"
    data = yaml.safe_load(story.read_text(encoding="utf-8")) or {}
    out: List[Tuple[str, str]] = []

    def walk(node, label: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k in ("script", "narration") and isinstance(v, str):
                    out.append((node.get("id", label), v))
                else:
                    walk(v, node.get("id", label) if isinstance(node.get("id"), str) else label)
        elif isinstance(node, list):
            for v in node:
                walk(v, label)

    walk(data, "story")
    return out


@dataclass
class ScanResult:
    candidates: List[Candidate] = field(default_factory=list)
    added: List[Entry] = field(default_factory=list)
    skipped_existing: int = 0
    rendered: int = 0


def scan_project(project, lexicon: Optional[Lexicon] = None, wiktionary: Optional[WiktionaryIPA] = None,
                 refresh: bool = False, save: bool = True) -> ScanResult:
    project_dir = project_dir_of(project)
    lex = lexicon or Lexicon.load(project_dir)
    from src.voice.markup import strip_markup

    texts = [strip_markup(t) for _, t in project_scripts(project_dir)]
    from src.voice.detect import is_exonym

    for e in list(lex.entries):  # drop unreviewed auto entries that turn out to be English names
        if e.status == "needs_review" and e.source in ("espeak", "wiktionary") and is_exonym(e.word):
            lex.remove(e.word)
    existing = {e.word for e in lex.entries}
    # entries we derived ourselves and nobody has reviewed may be re-derived on request
    refreshable = {e.word for e in lex.entries if refresh and e.status == "needs_review" and e.source in ("espeak", "wiktionary", "")}
    cands = detect_candidates(texts, hints=[h.split("-")[0] for h in lex.languages],
                              skip=[w for w in existing if w not in refreshable],
                              known_english=[e.word for e in lex.entries if e.status == "rejected"])
    res = ScanResult(candidates=cands, skipped_existing=len(existing))
    for c in cands:
        # no spelling evidence of its own: an established English word or name (Wiktionary) stays English
        if wiktionary is not None and c.score == 0 and wiktionary.has_english_entry(c.word):
            continue
        lang = c.language_guess
        if lang == "pt" and not any(h.lower() == "pt-br" for h in lex.languages):
            lang = "pt-pt"  # European Portuguese unless the project says otherwise
        entry = lex.derive(c.word, lang, wiktionary=wiktionary)
        entry.notes = (entry.notes + " " if entry.notes else "") + f"auto-detected: {c.reason}; {c.occurrences} use(s)"
        lex.upsert(entry)
        res.added.append(entry)
    if save:
        lex.save()
    return res


def prerender(project, lexicon: Lexicon, renderer: Callable[[dict, Path], float], statuses=("needs_review", "auto"),
              carrier: str = DEFAULT_CARRIER) -> int:
    """Render audio for each matching entry's respelling and alternatives (see module docstring). Returns files rendered."""
    from src.voice.pron_watch import _atomic_json

    out_dir = project_dir_of(project) / "review" / "pron_audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    index: Dict[str, dict] = {}  # word -> {"main"|"a1"..: {"respelling", "file"}}, the review page looks up by word and respelling
    n = 0
    for e in lexicon.entries:
        if e.status not in statuses:
            continue
        texts = [("main", e.respelling)] + [(f"a{i}", a) for i, a in enumerate(e.alternatives, 1)]
        files = {}
        for tag, text in texts:
            if not text:
                continue
            name = f"lex_{slug(e.word)}" + ("" if tag == "main" else f"_{tag}")
            wav = out_dir / f"{name}.wav"
            try:
                dur = renderer({"id": name, "word": e.word, "respelling": text, "carrier": carrier}, wav)
                _atomic_json(out_dir / f"{name}.json", {"id": name, "status": "done", "duration": round(float(dur), 3), "message": ""})
                n += 1
            except Exception as exc:
                _atomic_json(out_dir / f"{name}.json", {"id": name, "status": "error", "duration": 0.0, "message": str(exc)})
            files[tag] = {"respelling": text, "file": f"{name}.wav"}
        index[e.word] = files
    _atomic_json(out_dir / "index.json", index)
    return n
