from src.director import human as H


class FakeOverrides:
    def must(self, i):
        return i == "m.jpg"

    def never(self, i):
        return i == "n.jpg"

    def rating(self, i):
        return {"r.jpg": 5}.get(i)

    def shot_order(self):
        return ["c.jpg", "a.jpg"]

    def comments(self):
        return {"a.jpg": "too long"}

    def pinned_slices(self):
        return [{"asset_id": "v.mov", "in": 2.0, "out": 6.5}, ("w.mov", 1.0, 3.0)]


def test_wrapper_reads_the_b1_interface():
    h = H._Bridge(FakeOverrides())
    assert h.must("m.jpg") and not h.must("x") and h.never("n.jpg") and h.rating("r.jpg") == 5.0 and h.rating("x") is None
    assert h.comments() == {"a.jpg": "too long"}
    ps = {p.asset_id: (p.start, p.end) for p in h.pinned_slices()}
    assert ps == {"v.mov": (2.0, 6.5), "w.mov": (1.0, 3.0)}
    assert h.pinned_for("v.mov").end == 6.5


def test_missing_editor_module_gives_a_noop(tmp_path):
    h = H.load(tmp_path)
    assert h.empty is True or isinstance(h, H.HumanDecisions)
    assert not h.never("anything") and not h.must("anything") and h.rating("a") is None and h.shot_order() == []


def test_human_order_is_respected_where_feasible_and_unnamed_shots_keep_their_places():
    h = H.HumanDecisions(_order=["c", "a"])
    assert h.apply_order(["a", "x", "b", "c", "y"]) == ["c", "x", "b", "a", "y"]
    assert h.apply_order(["x", "y"]) == ["x", "y"]


def test_planner_assert_clean_refuses_a_never_use_asset():
    import pytest
    from src.core.models import Chapter, MediaAsset, MediaType, NarrativeStoryboard, TimelineClip
    from src.director.planner import StoryPlanner

    sb = NarrativeStoryboard(title="t", theme="", user_prompt="")
    sb.chapters = [Chapter(chapter_id="c", title="c", location_name="c",
                           clips=[TimelineClip(clip_id="c1", asset_id="n.jpg", source_path="/x", media_type=MediaType.PHOTO)])]
    am = {"n.jpg": MediaAsset(id="n.jpg", file_path="/x", media_type=MediaType.PHOTO)}
    h = H.HumanDecisions(_never={"n.jpg"})
    with pytest.raises(AssertionError, match="never-use"):
        StoryPlanner.assert_clean(sb, am, None, None, h)


def _write_decisions(tmp_path):
    import json
    from src.editorial import decisions as D
    doc = D.empty_doc("p")
    ts = "2026-10-04T10:00:00Z"
    doc["assets"] = {
        "m.jpg": {"must": True, "stars": 5, "ts": {"must": ts, "stars": ts}},
        "n.jpg": {"never": True, "ts": {"never": ts}},
        "both.jpg": {"must": True, "never": True, "ts": {"must": ts, "never": ts}},
        "v.mov": {"slice": [2.0, 6.5], "ts": {"slice": ts}},
    }
    doc["order"] = {"shots": ["c.jpg", "a.jpg"], "ts": ts}
    doc["comments"] = [{"id": "c1", "target_kind": "shot", "target_id": "clip_m.jpg", "asset_id": "m.jpg", "text": "hold longer",
                        "author": "owner", "created_at": ts, "updated_at": ts}]
    (tmp_path / "review").mkdir()
    (tmp_path / "review" / "decisions.json").write_text(json.dumps(doc))


def test_wrapper_against_the_real_b1_overrides(tmp_path):
    _write_decisions(tmp_path)
    h = H.load(tmp_path)
    assert h.must("m.jpg") and h.rating("m.jpg") == 5 and not h.must("x.jpg")
    assert h.never("n.jpg")
    assert h.never("both.jpg") and not h.must("both.jpg")          # never wins over must
    assert set(h.must_ids()) == {"m.jpg"} and set(h.never_ids()) == {"n.jpg", "both.jpg"}
    assert h.shot_order() == ["c.jpg", "a.jpg"]
    assert h.comments() == {"m.jpg": "hold longer"}
    p = h.pinned_for("v.mov")
    assert (p.start, p.end) == (2.0, 6.5)
    assert h.apply_order(["a.jpg", "x", "c.jpg"]) == ["c.jpg", "x", "a.jpg"]
    assert not h.empty


def test_a_project_without_decisions_plans_normally(tmp_path):
    h = H.load(tmp_path)
    assert not h.must("a") and not h.never("a") and h.shot_order() == []


def test_swaps_and_order_lineage_from_the_real_overrides(tmp_path):
    import json
    from src.editorial import decisions as D
    ts = "2026-10-04T10:00:00Z"
    doc = D.empty_doc("p")
    doc["assets"] = {"x.jpg": {"swap": "y.jpg", "ts": {"swap": ts}}}
    doc["order"] = {"shots": ["c.jpg", "a.jpg"], "ts": ts, "run_id": "sample_trip_v6_plan"}
    (tmp_path / "review").mkdir()
    (tmp_path / "review" / "decisions.json").write_text(json.dumps(doc))
    h = H.load(tmp_path)
    assert h.swaps() == {"x.jpg": "y.jpg"} and not h.empty
    assert h.order_run() == "sample_trip_v6_plan"
    assert h.order_applies(["sample_trip_v6_plan"])             # same plan lineage: a hard instruction
    assert not h.order_applies(["sample_trip_directors_cut_v5"])  # made on another run: a soft preference


def test_an_order_without_a_run_id_is_trusted():
    assert H.HumanDecisions(_order=["a"]).order_applies(["whatever"])
    assert not H.HumanDecisions().order_applies(["whatever"])


def test_planner_places_the_swapped_in_asset_and_drops_the_original():
    import numpy as np
    from datetime import datetime
    from src.core.models import LocationCluster, MediaAsset, MediaType
    from src.core.manifest import EditorialSettings
    from src.director.planner import Cand, ChapterPlan, StoryPlanner

    def cand(i, must=False):
        a = MediaAsset(id=i, file_path=f"/x/{i}", media_type=MediaType.PHOTO, created_at=datetime(2025, 5, 24, 12))
        c = Cand(a, "detail", 3.0, 0, 0, 1.5, 0, 0, 0, np.ones(4, dtype="float32"), a.created_at, 2.4, 1.6, 3.0)
        c.must = must
        return c

    cl = LocationCluster(cluster_id="c1", name="c1", lat=0, lon=0)
    c2 = LocationCluster(cluster_id="c2", name="c2", lat=0, lon=0)
    p1, p2 = ChapterPlan(cl, [cand("x"), cand("z")]), ChapterPlan(c2, [cand("y")])
    pl = StoryPlanner(450)
    pl.human = H.HumanDecisions(_swaps={"x": "y"})
    pl.notes = {"swaps": []}
    pl.must_seen, pl.swap_origin = set(), {}
    amap = {i: MediaAsset(id=i, file_path=f"/x/{i}", media_type=MediaType.PHOTO) for i in "xyz"}
    pl._apply_swaps([p1, p2], amap, EditorialSettings(), None)
    assert sorted(c.asset.id for c in p1.pool) == ["y", "z"] and p2.pool == []   # y moved into x's chapter, x gone
    y = next(c for c in p1.pool if c.asset.id == "y")
    assert y.must and pl.swap_origin == {"y": "x"} and "human swap" in y.reasons[-1]
    # a must-used original stays
    p1b = ChapterPlan(cl, [cand("x", must=True)])
    pl.human = H.HumanDecisions(_swaps={"x": "y"}, _must={"x"})
    pl._apply_swaps([p1b, ChapterPlan(c2, [cand("y")])], amap, EditorialSettings(), None)
    assert sorted(c.asset.id for c in p1b.pool) == ["x", "y"]
