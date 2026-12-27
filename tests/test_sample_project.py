"""The bundled sample project loads, and its match rules put made-up assets in the chapters they describe."""
from datetime import datetime
from pathlib import Path

import pytest

from src.core.manifest import ProjectManifest
from src.core.models import MediaAsset, MediaType
from src.geo.clusterer import GeoClusterer

SAMPLE = Path(__file__).resolve().parents[1] / "projects" / "sample_trip"


def asset(name, when, lat=None, lon=None):
    return MediaAsset(id=name, file_path=f"/none/{name}", media_type=MediaType.PHOTO, created_at=datetime.fromisoformat(when), gps_lat=lat, gps_lon=lon)


def test_manifest_loads():
    m = ProjectManifest.load(SAMPLE)
    assert [c.id for c in m.chapters] == [f"cluster_{i}" for i in range(1, 10)]
    assert {c for mv in m.music.movements for c in mv.chapters} == {c.id for c in m.chapters}


@pytest.mark.parametrize("chapter,when,lat,lon", [
    ("cluster_1", "2025-05-12T19:00:00", 32.649, -16.909),
    ("cluster_1", "2025-05-12T20:00:00", None, None),            # a phone without GPS, placed by its day
    ("cluster_2", "2025-05-13T10:00:00", 32.648, -16.905),
    ("cluster_3", "2025-05-13T15:00:00", None, None),            # placed by its time window
    ("cluster_4", "2025-05-14T11:00:00", 32.7356, -16.929),
    ("cluster_5", "2025-05-15T12:00:00", 32.797, -17.045),
    ("cluster_6", "2025-05-15T17:00:00", 32.86, -17.17),         # in the region, near no other chapter
    ("cluster_7", "2025-05-17T17:00:00", 32.805, -16.88),
    ("cluster_8", "2025-05-18T14:00:00", None, None),
    ("cluster_9", "2025-05-19T09:00:00", 32.676, -16.902),
])
def test_match_rules_claim_the_asset(chapter, when, lat, lon):
    a = asset("a.jpg", when, lat, lon)
    clusters = GeoClusterer().cluster([a], ProjectManifest.load(SAMPLE))
    assert [c.cluster_id for c in clusters if a.id in c.media_ids] == [chapter]
