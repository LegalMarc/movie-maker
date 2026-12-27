"""Tests for src/curate/dedupe.py. Grouping logic uses synthetic distances;
the integration test needs macOS Vision and the real media folder."""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from src.core.models import MediaAsset, MediaType
from src.curate import dedupe
from src.curate.dedupe import (
    FrameInfo, build_groups, classify_junk, connected_components, is_edge,
    rank_key, select_keepers,
)

T0 = datetime(2025, 5, 26, 14, 40, 0)


def _dist(n, pairs):
    d = np.full((n, n), 1.0)
    np.fill_diagonal(d, 0.0)
    for (i, j), v in pairs.items():
        d[i, j] = d[j, i] = v
    return d


def _rank(star=4.0, video=False, px=1000, sharp=100.0, blurry=False, aid="a"):
    return rank_key(star, video, px, sharp, blurry, aid)


# ---- edge predicate -------------------------------------------------------

def test_edge_time_window():
    assert is_edge(0.40, 60)
    assert not is_edge(0.40, 3600)          # same look, an hour apart
    assert not is_edge(0.40, None)          # unknown time needs the strict threshold
    assert not is_edge(0.45, 10)            # above DUP_DISTANCE


def test_edge_strict_ignores_time():
    assert is_edge(dedupe.DUP_DISTANCE_STRICT - 0.01, 10 ** 6)
    assert is_edge(dedupe.DUP_DISTANCE_STRICT - 0.01, None)


# ---- components and selection ---------------------------------------------

def test_connected_components():
    comps = connected_components(5, [(0, 1), (1, 2)])
    assert sorted(map(tuple, comps)) == [(0, 1, 2), (3,), (4,)]


def test_select_keepers_chain_keeps_distinct_ends():
    # 0~1, 1~2, but 0 and 2 are not duplicates: both ends survive.
    edges = {(0, 1), (1, 2)}
    dup = lambda i, j: (min(i, j), max(i, j)) in edges
    leaders, supp = select_keepers([1, 0, 2], dup)   # 1 ranks best
    assert leaders == [1]                              # 1 suppresses both neighbours
    leaders, supp = select_keepers([0, 2, 1], dup)    # ends rank best
    assert leaders == [0, 2] and supp == {1: 0}


def test_build_groups_keeps_best_star_rating():
    n = 3
    d = _dist(n, {(0, 1): 0.1, (0, 2): 0.1, (1, 2): 0.1})
    times = [T0, T0 + timedelta(seconds=5), T0 + timedelta(seconds=9)]
    ranks = [_rank(4.0, aid="a"), _rank(4.8, aid="b"), _rank(4.3, aid="c")]
    g = build_groups(["a", "b", "c"], d, times, ranks)
    assert len(g) == 1 and g[0].kept == ["b"] and sorted(g[0].dropped) == ["a", "c"]


def test_tiebreak_prefers_moving_video_then_resolution():
    assert _rank(video=True, aid="v") > _rank(video=False, aid="p")
    assert _rank(px=2000, aid="a") > _rank(px=1000, aid="b")
    assert _rank(blurry=False, star=3.0, aid="a") > _rank(blurry=True, star=5.0, aid="b")
    assert _rank(aid="a") > _rank(aid="b")           # deterministic on id


def test_build_groups_far_in_time_not_merged():
    d = _dist(2, {(0, 1): 0.40})
    g = build_groups(["a", "b"], d, [T0, T0 + timedelta(hours=2)], [_rank(aid="a"), _rank(aid="b")])
    assert g == []


def test_build_groups_unknown_time_needs_strict():
    d = _dist(2, {(0, 1): 0.40})
    assert build_groups(["a", "b"], d, [None, None], [_rank(aid="a"), _rank(aid="b")]) == []
    d = _dist(2, {(0, 1): 0.20})
    assert len(build_groups(["a", "b"], d, [None, None], [_rank(aid="a"), _rank(aid="b")])) == 1


def test_build_groups_cross_type_pair():
    # video frame and still of the same moment: the better-rated one is kept
    d = _dist(2, {(0, 1): 0.30})
    g = build_groups(["vid", "still"], d, [T0, T0],
                     [_rank(4.0, video=True, aid="vid"), _rank(4.3, aid="still")])
    assert g[0].kept == ["still"] and g[0].dropped == ["vid"]


def test_distance_matrix_handles_missing_vectors():
    v = np.array([1.0, 0.0], dtype=np.float32)
    w = np.array([0.0, 1.0], dtype=np.float32)
    m = dedupe.distance_matrix([v, None, w])
    assert m[0, 2] == pytest.approx(np.sqrt(2))
    assert np.isinf(m[0, 1]) and m[1, 1] == 0


# ---- junk rules -----------------------------------------------------------

def _info(labels=None, faces=0, humans=0, chars=0):
    return FrameInfo(asset_id="x", thumb_path="", labels=labels or {}, faces=faces, humans=humans, text_chars=chars)


def test_junk_map_board_rejected():
    assert classify_junk(_info({"document": 0.9, "map": 0.9})).reason == "document_or_map"


def test_junk_screenshot_rejected():
    assert classify_junk(_info({"screenshot": 0.85, "document": 0.85})).reason == "screenshot"


def test_junk_person_holding_document_kept():
    assert classify_junk(_info({"document": 0.65, "people": 0.9}, faces=1)) is None


def test_junk_supermarket_aisle_rejected_busy_shop_kept():
    assert classify_junk(_info({"interior_shop": 0.97}, humans=1)).reason == "store"
    assert classify_junk(_info({"interior_shop": 0.91}, humans=4)) is None


def test_junk_food_whitelisted():
    assert classify_junk(_info({"food": 0.86, "document": 0.6})) is None


def test_junk_machine_veto_keeps_typewriter():
    assert classify_junk(_info({"machine": 0.97, "document": 0.44})) is None


def test_junk_scenic_plaque_kept_text_board_rejected():
    assert classify_junk(_info({"outdoor": 0.68}, chars=58)) is None
    assert classify_junk(_info({"structure": 0.7}, chars=80)).reason == "text_heavy"


def test_junk_empty_hotel_room_rejected():
    assert classify_junk(_info({"curtain": 0.62, "outdoor": 0.54})).reason == "plain_interior"


# ---- integration (Vision + real media) ------------------------------------

MEDIA = Path(__file__).resolve().parent.parent / "data" / "inputs" / "media"
NEED = [MEDIA / n for n in ("IMG_1334.DNG", "IMG_1335.DNG", "IMG_1340.DNG", "IMG_1223.HEIC")]
needs_real = pytest.mark.skipif(
    not (dedupe.vision_available() and all(p.exists() for p in NEED)),
    reason="needs macOS Vision and the real media folder",
)


def _asset(name, when):
    p = MEDIA / name
    return MediaAsset(id=name, file_path=str(p), media_type=MediaType.PHOTO, created_at=when,
                      width=4032, height=3024, star_rating=4.8)


@pytest.mark.slow
@needs_real
def test_integration_real_duplicates_and_junk():
    a = _asset("IMG_1334.DNG", datetime(2025, 5, 26, 14, 41, 34))
    b = _asset("IMG_1335.DNG", datetime(2025, 5, 26, 14, 41, 36))
    c = _asset("IMG_1340.DNG", datetime(2025, 5, 26, 14, 42, 17))
    m = _asset("IMG_1223.HEIC", datetime(2025, 5, 25, 13, 43, 0))

    assert dedupe.feature_distance(a, b) < dedupe.DUP_DISTANCE_STRICT      # same couple pose
    assert dedupe.feature_distance(a, c) > dedupe.DUP_DISTANCE             # couple vs empty view
    assert dedupe.feature_distance(a, b) == dedupe.feature_distance(b, a)
    assert dedupe.is_duplicate_pair(a, b) and not dedupe.is_duplicate_pair(a, c)

    kept, rep = dedupe.filter_assets([a, b, c, m])
    ids = [x.id for x in kept]
    assert "IMG_1223.HEIC" not in ids                       # trail map board is junk
    assert "IMG_1340.DNG" in ids                            # distinct framing survives
    assert len([i for i in ids if i in ("IMG_1334.DNG", "IMG_1335.DNG")]) == 1
    assert rep.total == 4 and rep.kept == 2 and rep.junk[0].reason == "document_or_map"


@pytest.mark.slow
@needs_real
def test_vision_distance_matches_numpy():
    """Our numpy L2 equals VNFeaturePrintObservation.computeDistance."""
    import objc
    import Vision
    from Foundation import NSURL
    objc.registerMetaDataForSelector(b"VNFeaturePrintObservation",
                                     b"computeDistance:toFeaturePrintObservation:error:",
                                     {"arguments": {2: {"type": b"o^f", "null_accepted": True}}})

    def fp(p):
        h = Vision.VNImageRequestHandler.alloc().initWithURL_options_(NSURL.fileURLWithPath_(str(p)), None)
        r = Vision.VNGenerateImageFeaturePrintRequest.alloc().init()
        h.performRequests_error_([r], None)
        return r.results()[0]

    oa, ob = fp(NEED[0]), fp(NEED[2])
    ok, native = oa.computeDistance_toFeaturePrintObservation_error_(None, ob, None)
    va, vb = (np.frombuffer(bytes(o.data()), dtype=np.float32) for o in (oa, ob))
    assert ok and float(np.linalg.norm(va - vb)) == pytest.approx(native, rel=1e-4)


def test_new_junk_rules():
    from src.curate.dedupe import FrameInfo, classify_junk

    def info(labels, **kw):
        return FrameInfo(asset_id="x", thumb_path="", labels=labels, **kw)

    assert classify_junk(info({"license_plate": 0.8, "machine": 0.9})).reason == "license_plate"
    assert classify_junk(info({"atm": 0.44, "keypad": 0.38}, text_chars=23)).reason == "payment_display"
    assert classify_junk(info({"kitchen": 0.7})).reason == "kitchen"
    assert classify_junk(info({"machine": 0.9, "wheel": 0.9, "tire": 0.8, "outdoor": 0.7})).reason == "vehicle_closeup"
    assert classify_junk(info({"art": 0.85, "frame": 0.85, "decoration": 0.85}, text_chars=37)).reason == "framed_sign"
    # people and scenery are never touched
    assert classify_junk(info({"license_plate": 0.8}, faces=1)) is None
    assert classify_junk(info({"outdoor": 0.97, "sky": 0.97, "hill": 0.8})) is None


def test_framework_names_are_bound_before_the_analysis_threads_start():
    """pyobjc binds names lazily and a cold start with parallel workers failed on 'CGImageSourceCreateWithURL' (assets left
    unanalyzable). The warm-up touches every name the thumbnail writer uses, serially."""
    from src.curate import dedupe
    try:
        import Quartz
    except ImportError:
        pytest.skip("Quartz is macOS only")
    dedupe._warm_frameworks()
    assert all(getattr(Quartz, n, None) is not None for n in dedupe._WARM_NAMES)
