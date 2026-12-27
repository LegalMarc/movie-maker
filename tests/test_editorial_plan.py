import json
import shutil

import pytest
from test_editorial_fixtures import fake_transcriber, make_plan, make_project

from src.editorial import build as B
from src.editorial import db
from src.editorial import decisions as D
from src.editorial.export import export_review
from src.editorial.overrides import load_overrides


def build(paths, sb=None, **kw):
    return B.build_project(paths["project"], storyboard=sb or paths["storyboard"], transcribe_fn=fake_transcriber({"b.mov": [(0.2, 1.0, "Look"), (1.0, 1.8, "at"), (1.8, 2.4, "that")]}),
                           scan_manifest=paths["root"] / "none.json", read_ratings=False, say=lambda m: None, **kw)


@pytest.fixture(autouse=True)
def fast_curation(monkeypatch):
    """No Vision analysis of the tiny fixture images."""
    from src.curate import dedupe
    monkeypatch.setattr(dedupe, "filter_assets", lambda assets, **k: (list(assets), dedupe.CurationReport(total=len(assets), kept=len(assets))))


@pytest.fixture
def two_runs(tmp_path):
    paths = make_project(tmp_path)
    build(paths)                                   # the rendered cut (render JSON found next to it)
    plan = make_plan(paths)
    rep = build(paths, plan, label="v6 plan")
    return paths, plan, rep


def test_plan_build_needs_no_render_json_and_computes_positions_from_the_layout(two_runs):
    paths, plan, rep = two_runs
    conn = db.connect(db.db_path(paths["project"]))
    runs = {r["run_id"]: r for r in conn.execute("SELECT * FROM runs")}
    assert runs["demo_v6"]["kind"] == "plan" and runs["demo_v6"]["label"] == "v6 plan" and runs["demo"]["kind"] == "render"
    assert runs["demo_v6"]["is_current"] == 1 and runs["demo"]["is_current"] == 0
    tl = [r["tl_in"] for r in conn.execute("SELECT tl_in FROM shots WHERE run_id='demo_v6' ORDER BY ord")]
    assert tl == sorted(tl) and tl[0] == 0.0 and len(set(tl)) == 5, "positions come from layout, not the stale zeros"
    vo = conn.execute("SELECT vo_start FROM chapters WHERE run_id='demo_v6' AND chapter_id='ch1'").fetchone()[0]
    assert vo == pytest.approx(conn.execute("SELECT tl_in FROM shots WHERE run_id='demo_v6' AND clip_id='clip_a.jpg'").fetchone()[0] + 0.8)
    assert any("layout moved" in w for w in rep.warnings)


def test_plan_sentences_take_planner_timing_and_match_data(two_runs):
    paths, plan, rep = two_runs
    conn = db.connect(db.db_path(paths["project"]))
    s = conn.execute("SELECT * FROM sentences WHERE run_id='demo_v6' ORDER BY idx").fetchall()
    vo = conn.execute("SELECT vo_start FROM chapters WHERE run_id='demo_v6' AND chapter_id='ch1'").fetchone()[0]
    assert s[0]["start"] == pytest.approx(vo) and s[1]["start"] == pytest.approx(vo + 3.2, abs=0.4)
    m0, m1 = json.loads(s[0]["meta"]), json.loads(s[1]["meta"])
    assert m0["best"] == "a.jpg" and m0["confidence"] == 0.9 and not m0["needs_review"]
    assert m1["needs_review"] and m1["clip_ids"] == ["clip_b.mov"]
    assert json.loads(conn.execute("SELECT meta FROM sentences WHERE run_id='demo' LIMIT 1").fetchone()[0] or "null") is None, "the old cut has no planner matches"
    assert json.loads(conn.execute("SELECT map_json FROM chapters WHERE run_id='demo_v6' AND chapter_id='ch1'").fetchone()[0])["title"] == "Crossing"


def test_new_shot_kinds_and_planner_decisions_are_recorded(two_runs):
    paths, plan, rep = two_runs
    conn = db.connect(db.db_path(paths["project"]))
    a = conn.execute("SELECT * FROM shots WHERE run_id='demo_v6' AND clip_id='clip_a.jpg'").fetchone()
    assert json.loads(a["alternatives"]) == ["d.mov", "e.jpg"] and json.loads(a["scores"])["sync_match"] == 0.9
    ex = json.loads(a["extra"])
    assert ex["pair_id"] == "rx_a_b" and ex["match_confidence"] == 0.9
    b = json.loads(conn.execute("SELECT extra FROM shots WHERE run_id='demo_v6' AND clip_id='clip_b.mov'").fetchone()[0])
    assert b["speed"] == 0.5 and b["speed_kind"] == "slow_motion" and b["dialogue_feature"] and b["dialogue_text"] == "Look at that" and b["needs_review"]
    assert json.loads(conn.execute("SELECT notes_json FROM runs WHERE run_id='demo_v6'").fetchone()[0])["pairs"][0][1] == "a.jpg"


def test_decisions_carry_across_runs_by_asset_id_and_order_is_scoped_to_its_run(two_runs):
    paths, plan, rep = two_runs
    T = "2026-10-04T10:00:00+00:00"
    doc = D.empty_doc("demo")
    doc.update(assets={"a.jpg": {"must": True, "swap": "d.mov", "ts": {"must": T, "swap": T}}}, order={"shots": ["c.jpg", "a.jpg"], "ts": T, "run_id": "demo"})
    (paths["project"] / "review").mkdir()
    (paths["project"] / "review" / "decisions.json").write_text(json.dumps(doc))
    ov = load_overrides(paths["project"])
    assert ov.must("a.jpg") and ov.swaps() == {"a.jpg": "d.mov"}
    assert ov.shot_order() == ["c.jpg", "a.jpg"] and ov.shot_order_run() == "demo"
    out = export_review(paths["project"], say=lambda m: None).parent
    js = (out / "snapshot.js").read_text()
    assert "REVIEW_SNAPSHOTS" in js and 'REVIEW_CURRENT = "demo_v6"' in js
    snaps = json.loads(js.split("window.REVIEW_SNAPSHOTS = ")[1].split(";\nwindow.REVIEW_CURRENT")[0])
    assert set(snaps) == {"demo", "demo_v6"}
    for s in snaps.values():   # the same decision is in both runs' pages
        assert s["decisions"]["assets"]["a.jpg"]["must"] is True and s["decisions"]["order"]["run_id"] == "demo"
        assert [r["id"] for r in s["runs"]] == ["demo", "demo_v6"]


def test_swap_validation():
    for bad in ("a.jpg", "", 3):
        d = D.empty_doc("x")
        d["assets"] = {"a.jpg": {"swap": bad}}
        with pytest.raises(D.DecisionsError):
            D.validate_doc(d)
    d = D.empty_doc("x")
    d["assets"] = {"a.jpg": {"swap": None}}
    D.validate_doc(d)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_plan_export_shows_alternatives_pairs_and_map_cards(tmp_path):
    paths = make_project(tmp_path, with_media=True)
    build(paths)
    build(paths, make_plan(paths), label="v6 plan")
    out = export_review(paths["project"], run_id="demo_v6", say=lambda m: None).parent
    snaps = json.loads((out / "snapshot.js").read_text().split("window.REVIEW_SNAPSHOTS = ")[1].split(";\nwindow.REVIEW_CURRENT")[0])
    s = snaps["demo_v6"]
    a = next(x for x in s["shots"] if x["id"] == "clip_a.jpg")
    assert [al["asset_id"] for al in a["alternatives"]] == ["d.mov", "e.jpg"]
    assert all(al["thumb"] and (out / al["thumb"]).exists() for al in a["alternatives"]), "alternatives get their own thumbnails"
    assert a["pair_partner"] == "clip_b.mov" and a["extra"]["pair_id"] == "rx_a_b"
    ch = next(c for c in s["chapters"] if c["id"] == "ch1")
    assert ch["map"]["pin_label"] == "Harbour" and ch["sentences"][1]["match"]["needs_review"]
    assert s["run"]["kind"] == "plan" and s["run"]["notes"]["pairs"]
    assert (out / next(x for x in s["shots"] if x["id"] == "clip_b.mov")["proxy"]).exists()


def test_the_planners_human_decision_wrapper_reads_what_the_page_saves(tmp_path):
    H = pytest.importorskip("src.director.human")
    T = "2026-10-04T10:00:00+00:00"
    doc = D.empty_doc("x")
    doc.update(assets={"a": {"must": True, "stars": 5, "slice": [1, 2.5], "ts": {"must": T, "stars": T, "slice": T}}, "b": {"never": True, "ts": {"never": T}}},
               order={"shots": ["b", "a"], "ts": T, "run_id": "r"},
               comments=[{"id": "c1", "target_kind": "shot", "target_id": "clip_a", "asset_id": "a", "text": "too long", "created_at": T, "updated_at": T}])
    (tmp_path / "review").mkdir()
    (tmp_path / "review" / "decisions.json").write_text(json.dumps(doc))
    h = H.load(tmp_path)
    assert h.must("a") and h.never("b") and h.rating("a") == 5.0 and h.shot_order() == ["b", "a"]
    assert h.comments() == {"a": "too long"}
    assert [(p.asset_id, p.start, p.end) for p in h.pinned_slices()] == [("a", 1.0, 2.5)]
