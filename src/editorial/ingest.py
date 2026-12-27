"""Merge the review page's ``decisions.json`` into the database and the lexicon.

    movie-maker review ingest --project projects/sample_trip [--file path/to/decisions.json] [--dry-run]

Idempotent: every field carries its own timestamp and the newer side wins, so running it twice, or on
an older save, changes nothing. Asset decisions, shot order and comments go to ``edit.sqlite``
(``decisions``, ``comments``, with every change logged in ``decision_log``). Pronunciation edits go to
``lexicon.yaml`` through the voice stream's ``Lexicon`` (an edit applies only when it is newer than the
lexicon file, so a later edit made with the voice tools is never overwritten by an older save).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Union

from src.editorial import decisions as D
from src.editorial import history as H
from src.editorial import ratings as RT
from src.editorial.db import connect, db_path, jdump, jload, now_iso

logger = logging.getLogger(__name__)

LEX_FIELDS = ("respelling", "alternatives", "status", "notes", "language")


@dataclass
class IngestReport:
    source: str = ""
    changes: List[D.Change] = field(default_factory=list)
    lexicon_changes: List[str] = field(default_factory=list)
    history: List[str] = field(default_factory=list)   # history files written (R8)
    skipped_lexicon: List[str] = field(default_factory=list)
    story: object = None   # SourceReport: what happened to the edits of story.yaml
    dry_run: bool = False

    @property
    def failed(self) -> bool:
        return bool(self.story and self.story.errors)

    @property
    def total(self) -> int:
        return len(self.changes) + len(self.lexicon_changes) + (len(self.story.changes) if self.story else 0)

    def summary(self) -> str:
        kept = [f"  history: kept {x}" for x in self.history]
        if self.total == 0 and not self.failed:
            return "\n".join([f"{self.source}: nothing new to ingest"] + kept)
        lines = [f"{self.source}: {len(self.changes)} decision change(s), {len(self.lexicon_changes)} pronunciation change(s)"
                 + (" (dry run, nothing written)" if self.dry_run else "")]
        lines += ["  " + c.line() for c in self.changes[:60]]
        if len(self.changes) > 60:
            lines.append(f"  ... and {len(self.changes) - 60} more")
        lines += ["  lexicon " + x for x in self.lexicon_changes]
        if self.story and (self.story.changes or self.story.errors or self.story.skipped):
            lines.append(self.story.summary())
        lines += ["  skipped (lexicon.yaml is newer) " + x for x in self.skipped_lexicon]
        return "\n".join(lines + kept)


def _lexicon_apply(project_root: Path, edits: dict, dry_run: bool, rep: IngestReport, conn=None) -> None:
    if not edits:
        return
    try:
        from src.voice.lexicon import Entry, Lexicon
    except Exception as e:
        rep.skipped_lexicon.append(f"(voice lexicon module unavailable: {e})")
        return
    lex = Lexicon.load(project_root)
    file_mtime = datetime.fromtimestamp(lex.path.stat().st_mtime, timezone.utc) if lex.path and lex.path.exists() else None
    dirty = False
    for key, e in edits.items():
        word = (e.get("word") or key).strip()
        if not word:
            continue
        ts = D.parse_ts(e.get("ts"))
        cur = lex.get(word)
        if cur is not None and file_mtime is not None and ts is not None and ts <= file_mtime:
            if any(e.get(f) not in (None, getattr(cur, f)) for f in LEX_FIELDS):
                rep.skipped_lexicon.append(word)
            continue
        seed = {"word": word, "status": "needs_review"}
        if cur is None and conn is not None:  # a detected candidate that is not in lexicon.yaml yet: start from what the page showed
            r = conn.execute("SELECT language, ipa, alternatives, notes FROM lexicon WHERE word=?", (key,)).fetchone()
            if r:
                seed.update(language=r["language"] or "", ipa=r["ipa"] or "", alternatives=jload(r["alternatives"], []), notes=r["notes"] or "")
        new = Entry.from_dict({**(cur.to_dict() if cur else seed),
                               **{f: e[f] for f in LEX_FIELDS if f in e and e[f] is not None}})
        if new.status not in ("auto", "needs_review", "approved", "rejected"):
            new.status = "needs_review"
        if cur is not None and all(getattr(cur, f) == getattr(new, f) for f in LEX_FIELDS):
            continue
        if new.respelling and (cur is None or cur.respelling != new.respelling):
            new.source = "human"
            new.ipa = new.ipa if cur and cur.respelling == new.respelling else (cur.ipa if cur else "")
        what = ", ".join(f"{f} {getattr(cur, f, None)!r} -> {getattr(new, f)!r}" for f in LEX_FIELDS if cur is None or getattr(cur, f) != getattr(new, f))
        rep.lexicon_changes.append(f"{word}: {what}" if cur else f"{word}: added ({new.respelling or 'no respelling'}, {new.status})")
        if not dry_run:
            lex.upsert(new, overwrite_approved=True)
            dirty = True
    if dirty:
        lex.save()


def ingest(project_root: Union[str, Path], file: Optional[Union[str, Path]] = None, dry_run: bool = False, allow_reformat: bool = False) -> IngestReport:
    root = Path(project_root)
    if root.is_file():
        root = root.parent
    path = Path(file) if file else root / "review" / "decisions.json"
    rep = IngestReport(source=str(path), dry_run=dry_run)
    if not path.exists():
        raise FileNotFoundError(f"no decisions file at {path}: save from the review page first")
    raw = path.read_bytes()
    doc = D.validate_doc(json.loads(raw.decode("utf-8")))
    conn = connect(db_path(root))
    try:
        if not dry_run:  # R8: keep the exact content before anything is merged; a failure here stops the ingest
            review = root / "review"
            current = review / "decisions.json"
            if file and current.exists() and current.resolve() != path.resolve():
                _keep(rep, H.record(review, conn, current.read_bytes(), "ingest-current", str(current)))
            _keep(rep, H.record(review, conn, raw, "ingest", str(path)))
        state = D.load_state(conn)
        new_state, changes = D.merge(state, doc)
        rep.changes = changes
        _lexicon_apply(root, doc.get("lexicon") or {}, dry_run, rep, conn)
        if new_state.get("edits") and (root / "story.yaml").exists():
            from src.editorial.sources import apply_edits
            rep.story = apply_edits(root, new_state["edits"], dry_run=dry_run, allow_reformat=allow_reformat)
        if not dry_run:
            if changes:
                D.save_state(conn, new_state, changes, source="ingest", author=doc.get("author") or "owner")
            if rep.lexicon_changes:
                _mirror_lexicon(conn, root)
            RT.refresh_human_stars(conn)
    finally:
        conn.close()
    return rep


def _keep(rep: IngestReport, res: "H.HistoryResult") -> None:
    if res.file is not None:
        rep.history.append(str(res.file))


def _mirror_lexicon(conn, project_root: Path) -> None:
    """Refresh the database's lexicon rows from lexicon.yaml, keeping detected candidates the file does not hold."""
    try:
        from src.voice.lexicon import Lexicon
    except Exception:
        return
    lex = Lexicon.load(project_root)
    ts = datetime.fromtimestamp(lex.path.stat().st_mtime, timezone.utc).astimezone().isoformat(timespec="seconds") if lex.path and lex.path.exists() else now_iso()
    conn.execute("BEGIN")
    try:
        for e in lex.entries:
            conn.execute("INSERT INTO lexicon(word,display_word,language,ipa,respelling,alternatives,status,notes,source,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?) "
                         "ON CONFLICT(word) DO UPDATE SET display_word=excluded.display_word, language=excluded.language, ipa=excluded.ipa, respelling=excluded.respelling, "
                         "alternatives=excluded.alternatives, status=excluded.status, notes=excluded.notes, source=excluded.source, updated_at=excluded.updated_at",
                         (e.word.lower(), e.word, e.language, e.ipa, e.respelling, jdump(e.alternatives), e.status, e.notes, e.source or "lexicon", ts))
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
