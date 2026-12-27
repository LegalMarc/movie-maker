"""The edit database: one SQLite file per project (``projects/<name>/edit.sqlite``).

Plan decision E1: it is the source of truth for assets, ratings, shots (source slice, order, section,
reasons, scores, alternatives), narration sentences with timings, clip dialogue, the pronunciation
lexicon mirror and human decisions. The schema is versioned; ``migrate`` applies every pending
migration in order inside a transaction and records it in ``schema_migrations``.

Add a schema change by appending ``(version, name, sql)`` to ``MIGRATIONS``; never edit an applied one.

Plan-derived tables (``chapters``, ``shots``, ``sentences``, ``shot_dialogue``) are keyed by ``run_id`` so
an earlier cut stays comparable; ``decisions``, ``comments``, ``lexicon`` and the asset-level tables
outlive any run.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Tuple, Union

DB_NAME = "edit.sqlite"

_V1 = """
CREATE TABLE runs (
    run_id          TEXT PRIMARY KEY,           -- render id, e.g. the output stem
    label           TEXT,
    storyboard_path TEXT,
    render_path     TEXT,
    output_path     TEXT,
    manifest_hash   TEXT,
    storyboard_hash TEXT,
    duration_sec    REAL,
    shot_count      INTEGER,
    master_json     TEXT,
    created_at      TEXT NOT NULL,              -- when the render happened (file mtime), else build time
    built_at        TEXT NOT NULL,              -- when this database was populated from it
    is_current      INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE assets (
    asset_id           TEXT PRIMARY KEY,
    path               TEXT NOT NULL,
    media_type         TEXT,
    camera             TEXT,
    captured_at        TEXT,
    gps_lat            REAL,
    gps_lon            REAL,
    gps_inferred       INTEGER,
    altitude_m         REAL,
    width              INTEGER,
    height             INTEGER,
    duration_sec       REAL,
    fps                REAL,
    is_hdr             INTEGER,
    slowmo             INTEGER,                 -- NULL = unknown
    timelapse          INTEGER,                 -- NULL = unknown
    sharpness          REAL,
    sharp_peak         REAL,
    faces              INTEGER,
    face_area          REAL,
    humans             INTEGER,
    agent_stars        REAL,
    agent_reasons      TEXT,                    -- JSON list
    file_rating        INTEGER,                 -- EXIF/XMP Rating read from the original or its sidecar
    file_rating_source TEXT,
    human_stars        INTEGER,                 -- effective human rating: review decision, else file rating
    rating_source      TEXT,                    -- 'review' | 'exif' | 'xmp' | 'sidecar' | NULL
    updated_at         TEXT
);

CREATE TABLE chapters (
    run_id         TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    chapter_id     TEXT NOT NULL,               -- chapter id, or 'cold_open' / 'reprise'
    ord            INTEGER NOT NULL,
    kind           TEXT NOT NULL,               -- 'cold_open' | 'chapter' | 'reprise'
    title          TEXT,
    card_kicker    TEXT,
    card_title     TEXT,
    card_subtitle  TEXT,
    script         TEXT,
    spoken_script  TEXT,                        -- script after pronunciation respellings
    tl_start       REAL,
    tl_end         REAL,
    vo_path        TEXT,
    vo_start       REAL,
    vo_dur         REAL,
    vo_heard       TEXT,                        -- what ASR heard in the narration audio
    PRIMARY KEY (run_id, chapter_id)
);

CREATE TABLE shots (
    run_id             TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    clip_id            TEXT NOT NULL,
    ord                INTEGER NOT NULL,
    group_id           TEXT NOT NULL,           -- chapter_id / 'cold_open' / 'reprise'
    section            TEXT,
    asset_id           TEXT NOT NULL,
    media_type         TEXT,
    shot_kind          TEXT,
    src_in             REAL,
    src_out            REAL,
    tl_in              REAL,
    tl_out             REAL,
    duration           REAL,
    motion             TEXT,
    transition_in      TEXT,
    is_breathing       INTEGER,
    reasons            TEXT,                    -- JSON list of strings
    scores             TEXT,                    -- JSON object name -> number
    alternatives       TEXT,                    -- JSON list
    matched_sentence   TEXT,                    -- JSON
    decision_json      TEXT,                    -- the planner's raw TimelineClip.decision, if any
    speech_in_slice    INTEGER,                 -- NULL = not transcribed
    PRIMARY KEY (run_id, clip_id)
);
CREATE INDEX shots_asset ON shots(asset_id);

CREATE TABLE sentences (
    run_id       TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    chapter_id   TEXT NOT NULL,
    idx          INTEGER NOT NULL,
    text         TEXT NOT NULL,                 -- as written in the script
    spoken_text  TEXT,                          -- as sent to the voice (respelled)
    start        REAL,                          -- absolute seconds on the film timeline
    end          REAL,
    heard_text   TEXT,                          -- what ASR heard for this span
    match_ratio  REAL,                          -- share of script words the ASR heard as written
    words        TEXT,                          -- JSON [{text, spoken, heard, start, end, ok}]
    PRIMARY KEY (run_id, chapter_id, idx)
);

CREATE TABLE word_uses (
    run_id     TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    word       TEXT NOT NULL,                   -- lower-case lexicon / candidate key
    chapter_id TEXT NOT NULL,
    sent_idx   INTEGER NOT NULL,
    tok_start  INTEGER NOT NULL,                -- token range inside the sentence
    tok_end    INTEGER NOT NULL,
    surface    TEXT,
    heard      TEXT,                            -- what the recogniser heard where the voice said it
    start      REAL,                            -- absolute seconds on the film timeline
    end        REAL,
    PRIMARY KEY (run_id, word, chapter_id, sent_idx, tok_start)
);

CREATE TABLE transcribed_assets (
    asset_id       TEXT PRIMARY KEY,
    language       TEXT,
    audible        INTEGER,
    segment_count  INTEGER,
    model          TEXT,
    transcribed_at TEXT
);

CREATE TABLE dialogue_segments (
    asset_id       TEXT NOT NULL,
    idx            INTEGER NOT NULL,
    start          REAL,                        -- seconds in the source file
    end            REAL,
    text           TEXT,
    language       TEXT,
    avg_logprob    REAL,
    no_speech_prob REAL,
    confident      INTEGER,
    words          TEXT,                        -- JSON [{start, end, text, prob}]
    PRIMARY KEY (asset_id, idx)
);

CREATE TABLE shot_dialogue (
    run_id      TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    clip_id     TEXT NOT NULL,
    asset_id    TEXT NOT NULL,
    seg_idx     INTEGER NOT NULL,
    overlap_sec REAL,
    inside      INTEGER,                        -- 1 when the whole segment lies inside the shot's slice
    used        INTEGER,                        -- 1 when the cut plays this speech (overlap > 0.3 s)
    PRIMARY KEY (run_id, clip_id, seg_idx)
);

CREATE TABLE lexicon (
    word         TEXT PRIMARY KEY,              -- lower-case key
    display_word TEXT,
    language     TEXT,
    ipa          TEXT,
    respelling   TEXT,
    alternatives TEXT,                          -- JSON list
    status       TEXT,                          -- auto | needs_review | approved | rejected
    notes        TEXT,
    source       TEXT,
    updated_at   TEXT
);

CREATE TABLE decisions (
    target_kind TEXT NOT NULL,                  -- 'asset' | 'film'
    target_id   TEXT NOT NULL,                  -- asset id, or 'main'
    field       TEXT NOT NULL,                  -- stars | must | never | slice | group | shot_order
    value       TEXT,                           -- JSON, 'null' clears the decision
    author      TEXT,
    updated_at  TEXT NOT NULL,
    PRIMARY KEY (target_kind, target_id, field)
);

CREATE TABLE comments (
    id          TEXT PRIMARY KEY,
    target_kind TEXT NOT NULL,                  -- shot | asset | chapter | sentence | word | film
    target_id   TEXT NOT NULL,
    asset_id    TEXT,
    text        TEXT NOT NULL,
    author      TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    deleted     INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX comments_target ON comments(target_kind, target_id);

CREATE TABLE decision_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    at          TEXT NOT NULL,
    source      TEXT,                           -- 'ingest' | 'ratings' | ...
    target_kind TEXT,
    target_id   TEXT,
    field       TEXT,
    old_value   TEXT,
    new_value   TEXT,
    author      TEXT
);
"""

_V2 = """
ALTER TABLE runs ADD COLUMN kind TEXT;
ALTER TABLE runs ADD COLUMN notes_json TEXT;
ALTER TABLE shots ADD COLUMN extra TEXT;
ALTER TABLE sentences ADD COLUMN meta TEXT;
ALTER TABLE chapters ADD COLUMN map_json TEXT
"""
# v2: plan-only runs (kind 'plan', planner notes), shot extras (speed, dialogue feature, reaction pair, sync review),
# the planner's per-sentence picture match, and each chapter's map card.

_V3 = """
CREATE TABLE library (
    run_id     TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    asset_id   TEXT NOT NULL,
    status     TEXT NOT NULL,
    reason     TEXT,
    ref_asset  TEXT,
    chapter_id TEXT,
    PRIMARY KEY (run_id, asset_id)
)
"""
# v3: the media library: every asset of the project with why it is or is not in a run's cut
# (status: in_cut, unused, junk, near_duplicate, out_of_focus, excluded, moment, never).

_V4 = """
CREATE TABLE decisions_history (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at TEXT NOT NULL,
    source      TEXT NOT NULL,           -- 'ingest' (the file that was merged) | 'ingest-current' (review/decisions.json when another file was ingested)
    sha256      TEXT NOT NULL,           -- of the exact bytes in content
    prev_sha256 TEXT,                    -- the entry before this one (NULL for the first)
    bytes       INTEGER NOT NULL,
    file_name   TEXT,                    -- where the content came from
    content     TEXT NOT NULL            -- the exact decisions.json text
);
CREATE INDEX decisions_history_sha ON decisions_history(sha256);
CREATE TRIGGER decisions_history_no_update BEFORE UPDATE ON decisions_history
BEGIN
    SELECT RAISE(ABORT, 'decisions_history is append-only');
END;
CREATE TRIGGER decisions_history_no_delete BEFORE DELETE ON decisions_history
BEGIN
    SELECT RAISE(ABORT, 'decisions_history is append-only');
END;
"""
# v4: append-only history of every decisions.json that was ingested (R8). The same content is also kept as a file in
# review/history/ (src/editorial/history.py); the triggers make UPDATE and DELETE fail, so the table can only grow.

#: (version, name, sql). Append only.
MIGRATIONS: List[Tuple[int, str, str]] = [
    (1, "initial schema", _V1),
    (2, "plan runs, shot extras, sentence match, map cards", _V2),
    (3, "media library status per run", _V3),
    (4, "append-only decisions history", _V4),
]

LATEST_VERSION = MIGRATIONS[-1][0]


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def jdump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def jload(s: Optional[str], default: Any = None) -> Any:
    if s is None or s == "":
        return default
    try:
        return json.loads(s)
    except (TypeError, ValueError):
        return default


def db_path(project_root: Union[str, Path]) -> Path:
    return Path(project_root) / DB_NAME


def current_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def migrate(conn: sqlite3.Connection, migrations: Optional[Sequence[Tuple[int, str, str]]] = None) -> int:
    """Apply every migration newer than the database's ``user_version``. Returns the version reached."""
    migrations = list(MIGRATIONS if migrations is None else migrations)
    versions = [m[0] for m in migrations]
    if versions != sorted(set(versions)):
        raise ValueError("migrations must have strictly increasing, unique versions")
    conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, name TEXT, applied_at TEXT)")
    have = current_version(conn)
    if migrations and have > migrations[-1][0]:
        raise RuntimeError(f"database schema v{have} is newer than this code (v{migrations[-1][0]}); update movie-maker")
    for version, name, sql in migrations:
        if version <= have:
            continue
        try:
            conn.execute("BEGIN")
            for stmt in _split(sql):
                conn.execute(stmt)
            conn.execute("INSERT INTO schema_migrations(version, name, applied_at) VALUES (?,?,?)", (version, name, now_iso()))
            conn.execute(f"PRAGMA user_version = {int(version)}")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        have = version
    return have


def _split(sql: str) -> Iterable[str]:
    """Split migration SQL into statements. ``sqlite3.complete_statement`` keeps a trigger body (which has its own
    semicolons) in one piece and ignores semicolons inside comments and literals."""
    buf = ""
    for line in sql.splitlines(keepends=True):
        buf += line
        if sqlite3.complete_statement(buf):
            if buf.strip():
                yield buf
            buf = ""
    if buf.strip():
        yield buf


def connect(path: Union[str, Path], migrations: Optional[Sequence[Tuple[int, str, str]]] = None) -> sqlite3.Connection:
    """Open (creating if needed) and migrate the database at ``path``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), isolation_level=None)  # explicit transactions
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    migrate(conn, migrations)
    return conn


def open_project(project_root: Union[str, Path]) -> sqlite3.Connection:
    return connect(db_path(project_root))


def current_run(conn: sqlite3.Connection) -> Optional[sqlite3.Row]:
    return conn.execute("SELECT * FROM runs WHERE is_current = 1 ORDER BY built_at DESC LIMIT 1").fetchone()
