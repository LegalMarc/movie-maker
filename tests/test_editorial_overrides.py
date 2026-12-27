import json

import pytest

from src.editorial import decisions as D
from src.editorial import db
from src.editorial.overrides import load_overrides


def doc(**kw):
    d = D.empty_doc("demo")
    d.update(kw)
    return d


def write_review(proj, d):
    (proj / "review").mkdir(exist_ok=True)
    (proj / "review" / "decisions.json").write_text(json.dumps(d))


def test_no_files_means_no_decisions(tmp_path):
    ov = load_overrides(tmp_path)
    assert ov.is_empty() and ov.shot_order() is None and ov.comments() == [] and not ov.must("x") and ov.rating("x") is None


def test_reads_an_unsaved_decisions_file_without_ingest(tmp_path):
    t = "2026-10-04T10:00:00+00:00"
    write_review(tmp_path, doc(assets={"a": {"stars": 5, "must": True, "ts": {"stars": t, "must": t}},
                                       "b": {"never": True, "slice": [1.0, 2.5], "group": "ch2", "ts": {"never": t, "slice": t, "group": t}},
                                       "c": {"must": True, "never": True, "ts": {"must": t, "never": t}}},
                               order={"shots": ["b", "a", "c"], "ts": t},
                               comments=[{"id": "c1", "target_kind": "shot", "target_id": "clip_a", "asset_id": "a", "text": "too long",
                                          "created_at": t, "updated_at": t, "author": "owner"},
                                         {"id": "c2", "target_kind": "film", "target_id": "main", "text": "more music", "created_at": t, "updated_at": t, "deleted": True}]))
    ov = load_overrides(tmp_path)
    assert ov.must("a") and ov.rating("a") == 5 and not ov.never("a")
    assert ov.never("b") and ov.pinned_slices() == {"b": (1.0, 2.5)} and ov.moved_to("b") == "ch2"
    assert ov.never("c") and not ov.must("c"), "never wins"
    assert ov.shot_order() == ["b", "a", "c"]
    cs = ov.comments()
    assert [(c.target_kind, c.target_id, c.text, c.author) for c in cs] == [("shot", "clip_a", "too long", "owner")]
    assert len(ov.comments(include_deleted=True)) == 2


def test_database_and_file_merge_by_timestamp_and_file_rating_is_a_prior(tmp_path):
    conn = db.connect(db.db_path(tmp_path))
    conn.execute("INSERT INTO assets(asset_id, path, file_rating) VALUES ('a','/x/a.jpg',3), ('b','/x/b.jpg',4)")
    conn.execute("INSERT INTO decisions(target_kind, target_id, field, value, author, updated_at) VALUES ('asset','a','stars','2','owner','2026-10-04T09:00:00+00:00')")
    conn.close()
    write_review(tmp_path, doc(assets={"a": {"stars": 5, "ts": {"stars": "2026-10-04T11:00:00+00:00"}}}))
    ov = load_overrides(tmp_path)
    assert ov.rating("a") == 5          # the newer saved file beats the database
    assert ov.rating("b") == 4          # nobody decided: the file's own rating guides
    write_review(tmp_path, doc(assets={"a": {"stars": 1, "ts": {"stars": "2026-10-04T08:00:00+00:00"}}}))
    assert load_overrides(tmp_path).rating("a") == 2   # an older save loses


def test_a_cleared_rating_falls_back_to_the_file_rating(tmp_path):
    conn = db.connect(db.db_path(tmp_path))
    conn.execute("INSERT INTO assets(asset_id, path, file_rating) VALUES ('a','/x/a.jpg',3)")
    conn.close()
    write_review(tmp_path, doc(assets={"a": {"stars": None, "ts": {"stars": "2026-10-04T11:00:00+00:00"}}}))
    assert load_overrides(tmp_path).rating("a") == 3


def test_a_broken_decisions_file_never_blocks_planning(tmp_path):
    (tmp_path / "review").mkdir()
    (tmp_path / "review" / "decisions.json").write_text("{not json")
    assert load_overrides(tmp_path).is_empty()
    write_review(tmp_path, {"schema": "something else"})
    assert load_overrides(tmp_path).is_empty()
