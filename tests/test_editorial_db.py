import sqlite3

import pytest

from src.editorial import db


def test_fresh_database_is_migrated_to_latest(tmp_path):
    conn = db.connect(tmp_path / "edit.sqlite")
    assert db.current_version(conn) == db.LATEST_VERSION
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for t in ("runs", "assets", "chapters", "shots", "sentences", "dialogue_segments", "shot_dialogue", "lexicon", "decisions", "comments",
              "decision_log", "word_uses", "transcribed_assets", "schema_migrations"):
        assert t in tables
    assert [r[0] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version")] == list(range(1, db.LATEST_VERSION + 1))


def test_migrate_is_idempotent(tmp_path):
    p = tmp_path / "edit.sqlite"
    db.connect(p).close()
    conn = db.connect(p)
    assert conn.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0] == len(db.MIGRATIONS)


def test_later_migrations_apply_in_order_and_keep_data(tmp_path):
    p = tmp_path / "edit.sqlite"
    conn = db.connect(p)
    conn.execute("INSERT INTO runs(run_id, created_at, built_at) VALUES ('r1','t','t')")
    conn.close()
    n = db.LATEST_VERSION
    more = list(db.MIGRATIONS) + [(n + 1, "add note", "ALTER TABLE runs ADD COLUMN note TEXT"), (n + 2, "index", "CREATE INDEX runs_note ON runs(note)")]
    conn = db.connect(p, more)
    assert db.current_version(conn) == n + 2
    assert conn.execute("SELECT run_id, note FROM runs").fetchone()[0] == "r1"
    assert [r[0] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version")] == list(range(1, n + 3))


def test_failed_migration_rolls_back(tmp_path):
    p = tmp_path / "edit.sqlite"
    db.connect(p).close()
    bad = list(db.MIGRATIONS) + [(db.LATEST_VERSION + 1, "broken", "ALTER TABLE runs ADD COLUMN ok TEXT; ALTER TABLE nope ADD COLUMN x TEXT")]
    with pytest.raises(sqlite3.Error):
        db.connect(p, bad)
    conn = db.connect(p)  # back on the good code: still the latest good version, the half-applied column is gone
    assert db.current_version(conn) == db.LATEST_VERSION
    assert "ok" not in [r[1] for r in conn.execute("PRAGMA table_info(runs)")]


def test_database_newer_than_code_is_refused(tmp_path):
    p = tmp_path / "edit.sqlite"
    conn = db.connect(p)
    conn.execute("PRAGMA user_version = 99")
    conn.close()
    with pytest.raises(RuntimeError, match="newer"):
        db.connect(p)


def test_migration_versions_must_increase(tmp_path):
    with pytest.raises(ValueError):
        db.connect(tmp_path / "x.sqlite", [(2, "a", "SELECT 1"), (1, "b", "SELECT 1")])


def test_deleting_a_run_cascades_its_plan_rows(tmp_path):
    conn = db.connect(tmp_path / "edit.sqlite")
    conn.execute("INSERT INTO runs(run_id, created_at, built_at) VALUES ('r1','t','t')")
    conn.execute("INSERT INTO shots(run_id, clip_id, ord, group_id, asset_id) VALUES ('r1','c1',1,'g','a1')")
    conn.execute("DELETE FROM runs WHERE run_id='r1'")
    assert conn.execute("SELECT COUNT(*) FROM shots").fetchone()[0] == 0


def test_a_version_1_database_upgrades_in_place_keeping_its_rows(tmp_path):
    p = tmp_path / "edit.sqlite"
    conn = db.connect(p, db.MIGRATIONS[:1])
    assert db.current_version(conn) == 1
    conn.execute("INSERT INTO runs(run_id, created_at, built_at) VALUES ('old','t','t')")
    conn.execute("INSERT INTO decisions(target_kind, target_id, field, value, updated_at) VALUES ('asset','a','must','true','t')")
    conn.close()
    conn = db.connect(p)
    assert db.current_version(conn) == db.LATEST_VERSION
    assert conn.execute("SELECT run_id, kind FROM runs").fetchone()[:] == ("old", None)
    assert conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 1
    assert "meta" in [r[1] for r in conn.execute("PRAGMA table_info(sentences)")]
