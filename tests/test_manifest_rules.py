from datetime import datetime

import pytest
from pydantic import ValidationError

from src.core.manifest import ProjectManifest, Rule
from src.core.models import MediaAsset, MediaType


def asset(i, when=None, lat=None, lon=None):
    return MediaAsset(id=i, file_path=f"/x/{i}", media_type=MediaType.PHOTO, created_at=when, gps_lat=lat, gps_lon=lon)


def rule(d):
    return Rule.model_validate(d)


def test_date_rule_days_and_hours():
    r = rule({"date": {"days": ["2025-05-24"], "hour_lt": 15}})
    assert r.matches(asset("a", datetime(2025, 5, 24, 8)))
    assert not r.matches(asset("b", datetime(2025, 5, 24, 16)))
    assert not r.matches(asset("c", datetime(2025, 5, 25, 8)))
    assert not r.matches(asset("d"))


def test_date_range_rule_ignores_gps():
    r = rule({"date": {"start": "2025-05-28T16:50:00", "end": "2025-05-28T21:00:00"}})
    assert r.matches(asset("a", datetime(2025, 5, 28, 17, 0)))
    assert not r.matches(asset("b", datetime(2025, 5, 28, 21, 0)))


def test_gps_radius_and_lat_gt_require_a_fix():
    near = rule({"gps": {"center": [32.0, -16.0], "radius_km": 5}})
    assert near.matches(asset("a", lat=32.01, lon=-16.01))
    assert not near.matches(asset("b", lat=32.5, lon=-16.0))
    assert not near.matches(asset("c"))
    assert rule({"gps": {"lat_gt": 40.0}}).matches(asset("d", lat=41.0, lon=0.0))


def test_combinators_not_any_all():
    r = rule({"all": [{"gps": {"bbox": [32, 33, -17, -16]}}, {"not": {"gps": {"center": [32.5, -16.5], "radius_km": 10}}}]})
    assert not r.matches(asset("a", lat=32.5, lon=-16.5))
    assert r.matches(asset("b", lat=32.95, lon=-16.05))
    assert rule({"any": [{"no_gps": True}, {"anything": False}]}).matches(asset("c"))


def test_rule_needs_exactly_one_key():
    with pytest.raises(ValidationError):
        rule({"all": [], "any": []})
    with pytest.raises(ValidationError):
        rule({})


def test_exclude_globs_and_first_match_wins():
    m = ProjectManifest.model_validate({
        "title": "t", "exclude": ["IMG_26*.jpeg"],
        "chapters": [
            {"id": "a", "name": "A", "center": {"lat": 0, "lon": 0}, "match": {"date": {"days": ["2026-01-01"]}}},
            {"id": "b", "name": "B", "center": {"lat": 0, "lon": 0}, "match": {"anything": True}},
        ]})
    assert m.is_excluded("IMG_2627.jpeg") and not m.is_excluded("IMG_3000.HEIC")
    from src.geo.clusterer import GeoClusterer
    a1 = asset("x", datetime(2026, 1, 1, 9))
    a2 = asset("y", datetime(2026, 2, 2, 9))
    a3 = asset("IMG_2601.jpeg", datetime(2026, 1, 1, 9))
    cl = {c.cluster_id: c.media_ids for c in GeoClusterer().cluster([a1, a2, a3], m)}
    assert cl == {"a": ["x"], "b": ["y"]}


def test_fallback_min_assets_claims_leftovers():
    m = ProjectManifest.model_validate({
        "title": "t",
        "chapters": [{"id": "a", "name": "A", "center": {"lat": 0, "lon": 0}, "min_assets": 3,
                      "match": {"date": {"days": ["2026-01-01"]}},
                      "fallback_match": {"gps": {"center": [10, 10], "radius_km": 5}}}]})
    from src.geo.clusterer import GeoClusterer
    xs = [asset("p", datetime(2026, 1, 1), 1.0, 1.0), asset("q", datetime(2026, 3, 3), 10.0, 10.0)]
    assert GeoClusterer().cluster(xs, m)[0].media_ids == ["p", "q"]


def test_generic_clustering_without_manifest_names_days():
    from src.geo.clusterer import GeoClusterer
    xs = [asset(f"a{i}", datetime(2026, 5, 1, 9, i), 32.8, -16.7) for i in range(5)] + \
         [asset(f"b{i}", datetime(2026, 5, 3, 9, i), 33.2, -16.1) for i in range(5)]
    cl = GeoClusterer().cluster(xs)
    assert len(cl) == 2
    assert cl[0].name.startswith("Day 1 · ") and cl[1].name.startswith("Day 3 · ")
    assert cl[0].script == ""
