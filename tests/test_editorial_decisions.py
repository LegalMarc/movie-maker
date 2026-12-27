import json

import pytest

from src.editorial import build as B
from src.editorial import db
from src.editorial import decisions as D
from src.editorial.ingest import ingest
from src.editorial.overrides import load_overrides
from test_editorial_fixtures import fake_transcriber, make_project

T1, T2, T3 = "2026-10-04T10:00:00+00:00", "2026-10-04T11:00:00+00:00", "2026-10-04T12:00:00+00:00"


def page_doc(**kw):
    d = D.empty_doc("demo")
    d.update(kw)
    return d


def test_validation_rejects_bad_documents():
    for bad in ({}, {"schema": D.SCHEMA_ID}, {"schema": D.SCHEMA_ID, "version": 99},
                page_doc(assets={"a": {"stars": 9}}), page_doc(assets={"a": {"slice": [3, 1]}}), page_doc(order={"shots": "x"})):
        with pytest.raises(D.DecisionsError):
            D.validate_doc(bad)
    D.validate_doc(page_doc(assets={"a": {"stars": None, "slice": [0, 1.5]}}))


def test_merge_is_last_write_wins_per_field_and_idempotent():
    st = D.empty_state()
    d1 = page_doc(assets={"a": {"stars": 4, "must": True, "ts": {"stars": T1, "must": T1}}}, saved_at=T1)
    st1, ch = D.merge(st, d1)
    assert {(c.field, c.new) for c in ch} == {("stars", 4), ("must", True)}
    st2, ch2 = D.merge(st1, d1)
    assert ch2 == [] and st2 == st1
    d2 = page_doc(assets={"a": {"stars": 2, "ts": {"stars": T3}}}, saved_at=T3)
    st3, ch3 = D.merge(st2, d2)
    assert st3["assets"]["a"]["stars"] == 2 and st3["assets"]["a"]["must"] is True
    old = page_doc(assets={"a": {"stars": 5, "ts": {"stars": T2}}}, saved_at=T2)
    st4, ch4 = D.merge(st3, old)
    assert ch4 == [] and st4["assets"]["a"]["stars"] == 2


def test_comments_merge_by_id_edit_and_delete():
    c = {"id": "c1", "target_kind": "shot", "target_id": "clip_a", "text": "one", "created_at": T1, "updated_at": T1}
    st, ch = D.merge(D.empty_state(), page_doc(comments=[c]))
    assert [(x.kind, x.field) for x in ch] == [("comment", "added")]
    st, ch = D.merge(st, page_doc(comments=[{**c, "text": "two", "updated_at": T2}]))
    assert ch[0].field == "edited" and st["comments"]["c1"]["text"] == "two"
    st, ch = D.merge(st, page_doc(comments=[{**c, "text": "two", "updated_at": T3, "deleted": True}]))
    assert ch[0].field == "deleted" and st["comments"]["c1"]["deleted"]


@pytest.fixture
def project(tmp_path):
    paths = make_project(tmp_path)
    B.build_project(paths["project"], storyboard=paths["storyboard"], render=paths["render"], transcribe_fn=fake_transcriber(),
                    scan_manifest=tmp_path / "none.json", read_ratings=False, say=lambda m: None)
    return paths


def test_save_ingest_roundtrip_is_idempotent_and_logged(project):
    proj = project["project"]
    saved = page_doc(run_id="demo", saved_at=T2, author="owner",
                     assets={"a.jpg": {"stars": 4, "must": True, "ts": {"stars": T1, "must": T2}},
                             "b.mov": {"never": True, "slice": [0.5, 2.0], "ts": {"never": T1, "slice": T2}}},
                     order={"shots": ["a.jpg", "c.jpg", "b.mov", "e.jpg", "d.mov"], "ts": T2},
                     comments=[{"id": "c:shot:clip_a.jpg", "target_kind": "shot", "target_id": "clip_a.jpg", "asset_id": "a.jpg",
                                "text": "hold this one longer", "author": "owner", "created_at": T1, "updated_at": T1}])
    (proj / "review").mkdir()
    (proj / "review" / "decisions.json").write_text(json.dumps(saved))
    rep = ingest(proj)
    text = rep.summary()
    assert len(rep.changes) == 6 and "stars" in text and "shot_order" in text and "hold this one longer" in text
    conn = db.connect(db.db_path(proj))
    assert conn.execute("SELECT value FROM decisions WHERE target_id='a.jpg' AND field='stars'").fetchone()[0] == "4"
    assert conn.execute("SELECT human_stars, rating_source FROM assets WHERE asset_id='a.jpg'").fetchone()[:] == (4, "review")
    assert conn.execute("SELECT COUNT(*) FROM decision_log").fetchone()[0] == 6
    conn.close()
    again = ingest(proj)
    assert again.total == 0 and "nothing new" in again.summary()
    assert db.connect(db.db_path(proj)).execute("SELECT COUNT(*) FROM decision_log").fetchone()[0] == 6
    ov = load_overrides(proj)
    assert ov.must("a.jpg") and ov.never("b.mov") and ov.rating("a.jpg") == 4
    assert ov.shot_order()[:2] == ["a.jpg", "c.jpg"] and ov.pinned_slices() == {"b.mov": (0.5, 2.0)}
    assert ov.comments()[0].text == "hold this one longer"


def test_dry_run_writes_nothing_and_old_saves_do_not_override_newer_ones(project):
    proj = project["project"]
    (proj / "review").mkdir()
    jp = proj / "review" / "decisions.json"
    jp.write_text(json.dumps(page_doc(assets={"a.jpg": {"stars": 5, "ts": {"stars": T2}}}, saved_at=T2)))
    rep = ingest(proj, dry_run=True)
    assert rep.total == 1 and "dry run" in rep.summary()
    assert db.connect(db.db_path(proj)).execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 0
    ingest(proj)
    jp.write_text(json.dumps(page_doc(assets={"a.jpg": {"stars": 1, "ts": {"stars": T1}}}, saved_at=T1)))
    assert ingest(proj).total == 0
    assert load_overrides(proj).rating("a.jpg") == 5


def test_ingest_without_a_file_is_a_clear_error(project):
    with pytest.raises(FileNotFoundError, match="save from the review page"):
        ingest(project["project"])


def test_lexicon_edits_are_written_to_lexicon_yaml_once(project):
    lexmod = pytest.importorskip("src.voice.lexicon")
    proj = project["project"]
    (proj / "review").mkdir()
    edit = {"lago azul": {"word": "Lago Azul", "language": "pt", "respelling": "Set vayr-dodge", "alternatives": ["Set vayrdahdsh"],
                             "status": "approved", "notes": "", "ts": "2999-01-01T00:00:00+00:00"}}
    (proj / "review" / "decisions.json").write_text(json.dumps(page_doc(lexicon=edit, saved_at=T2)))
    rep = ingest(proj)
    assert len(rep.lexicon_changes) == 1 and "added" in rep.lexicon_changes[0]
    lex = lexmod.Lexicon.load(proj)
    e = lex.get("Lago Azul")
    assert e.respelling == "Set vayr-dodge" and e.status == "approved" and e.source == "human"
    assert lex.get("Alex").respelling == "Allex", "other entries are untouched"
    assert ingest(proj).lexicon_changes == []      # second run: identical, nothing to do


def test_an_older_lexicon_edit_does_not_clobber_a_newer_lexicon_file(project):
    lexmod = pytest.importorskip("src.voice.lexicon")
    proj = project["project"]
    lex = lexmod.Lexicon.load(proj)
    lex.upsert(lexmod.Entry(word="Machico", language="pt", respelling="FOOR-nash", status="approved"))
    lex.save()
    (proj / "review").mkdir()
    edit = {"machico": {"word": "Machico", "respelling": "stale", "status": "approved", "ts": "2020-01-01T00:00:00+00:00"}}
    (proj / "review" / "decisions.json").write_text(json.dumps(page_doc(lexicon=edit)))
    rep = ingest(proj)
    assert rep.lexicon_changes == [] and rep.skipped_lexicon == ["Machico"]
    assert lexmod.Lexicon.load(proj).get("Machico").respelling == "FOOR-nash"
