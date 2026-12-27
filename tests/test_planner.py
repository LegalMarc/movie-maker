from datetime import datetime, timedelta

import numpy as np

from src.core.models import (Chapter, MapSceneSpec, MediaAsset, MediaType, MotionEffect, NarrativeStoryboard,
                             TimelineClip)
from src.director import layout as L
from src.director import planner as P


def cand(i, star=3.0, vec=None, kind="detail", faces=0, minute=0, camera="A"):
    a = MediaAsset(id=f"a{i}", file_path=f"/x/{i}", media_type=MediaType.VIDEO if kind == "video" else MediaType.PHOTO,
                   created_at=datetime(2025, 5, 24, 12, 0) + timedelta(minutes=minute), camera_model=camera)
    lo, base, hi = P.DURATIONS[kind]
    return P.Cand(a, kind, star, faces, 0, 1.5, 0.5, 0.5, 0.0, vec if vec is not None else np.eye(8)[i % 8].astype("float32"),
                  a.created_at, base, lo, hi, (0.0, 3.0) if kind == "video" else None)


def test_mmr_prefers_diverse_over_near_duplicates():
    same = np.ones(8, dtype="float32")
    twins = [cand(i, star=4.8, vec=same, minute=i * 30) for i in range(3)]
    other = cand(5, star=4.0, vec=-same, minute=300)
    order = P.mmr_order(twins + [other])
    assert order[1] is other  # after the best twin, the different shot beats the other twins


def test_face_bonus_is_mild():
    plain, face = cand(1, star=4.0), cand(2, star=3.9, faces=1)
    face.pface = 1
    assert P.relevance(face) > P.relevance(plain)
    far_better = cand(3, star=5.0)
    assert P.relevance(far_better) > P.relevance(face)


def test_camera_band_pulls_in_a_minority_camera_without_a_quota():
    jon = [cand(i, star=4.5, camera="M", minute=i * 40) for i in range(6)]
    elin = [cand(10 + i, star=4.0, camera="K", minute=500 + i * 40) for i in range(3)]
    order = P.mmr_order(jon + elin, limit=6, balance_cameras=True)
    k = sum(1 for c in order if c.asset.camera_model == "K")
    assert 1 <= k <= 2           # inside the 15 to 35 % band, not forced up to a quota


def test_camera_band_pushes_back_a_secondary_camera_that_would_swamp_the_cut():
    jon = [cand(i, star=3.0, camera="M", minute=i * 40) for i in range(8)]
    elin = [cand(10 + i, star=4.6, camera="K", minute=500 + i * 40) for i in range(6)]
    order = P.mmr_order(jon + elin, limit=8, balance_cameras=True)
    # the primary camera is the one with the most footage; the better secondary shots still get in on merit,
    # but the soft penalty above the band keeps them from taking every slot
    k = sum(1 for c in order if c.asset.camera_model == "K")
    assert 2 <= k <= 6


def test_fit_durations_hits_target_within_ranges():
    items = [cand(i, kind=k) for i, k in enumerate(["video", "people", "detail", "pano", "video"])]
    P.fit_durations(items, 12.0)
    assert abs(sum(c.base_dur for c in items) - 12.0) < 0.1
    assert all(c.min_dur - 1e-6 <= c.base_dur <= c.max_dur + 1e-6 for c in items)
    P.fit_durations(items, 9.0, overlap_each=0.4)  # dissolves overlap, so more footage is needed
    assert abs(sum(c.base_dur for c in items) - 0.4 * 5 - 9.0) < 0.1


def test_same_subject_stills_are_not_adjacent():
    same = np.ones(8, dtype="float32")
    a, b = cand(1, vec=same), cand(2, vec=same)
    c = cand(3, vec=-same)
    order = [a, b, c]
    P.separate_same_subject(order)
    assert order[1] is c


def _clip(i, dur, tin="cut", breathing=False):
    return TimelineClip(clip_id=f"c{i}", asset_id=f"a{i}", source_path="/x", media_type=MediaType.PHOTO,
                        duration_sec=dur, transition_in=tin, is_breathing=breathing)


def test_layout_overlap_arithmetic():
    sb = NarrativeStoryboard(title="t", theme="", user_prompt="")
    sb.cold_open = [_clip(0, 2.0), _clip(1, 2.0)]
    sb.opening_card = {"title": "T"}
    ch = Chapter(chapter_id="c", title="c", location_name="c",
                 map_scene=MapSceneSpec(scene_id="m", title="m", from_lat=0, from_lon=0, to_lat=0, to_lon=0, pin_label="p", duration_sec=3.0),
                 clips=[_clip(2, 2.0), _clip(3, 2.0), _clip(4, 5.0, "dissolve", True), _clip(5, 2.0, "dissolve")])
    sb.chapters = [ch]
    sb.reprise = [_clip(6, 2.0), _clip(7, 2.0)]
    sb.end_card = {"title": "E"}
    segs, trans, starts, total = L.layout(sb)
    pol = L.DEFAULT_POLICY
    # sum of durations minus overlaps: title dip, map dip, 2 calm dissolves, reprise dissolve, end dip
    dur = 4.0 + 4.5 + 3.0 + 11.0 + 4.0 + 6.0
    overlaps = pol.title_dip_sec + pol.map_dip_sec + 2 * pol.calm_dissolve_sec + pol.reprise_dissolve_sec + pol.end_dip_sec
    assert abs(total - (dur - overlaps)) < 0.07
    L.apply_layout(sb)
    assert abs(sb.actual_duration_sec - total) < 1e-6
    # VO starts 0.8 s after the first post-map shot
    ch.voiceover = None
    win = L.breathing_windows(sb)
    assert len(win) == 1 and abs((win[0][2] - win[0][1]) - (5.0 - 0.4)) < 1e-6


def test_stranger_only_faces_are_penalised_and_principals_rank_as_heroes():
    stranger, principal = cand(1, faces=1), cand(2, faces=1)
    principal.pface = 2
    assert P.relevance(stranger) < P.relevance(cand(3))
    assert P.hero(principal) > P.hero(stranger) + 0.8
    dim = cand(4)
    dim.luma = 40.0
    assert P.hero(dim) < P.hero(cand(5))


def test_blurry_still_gate_is_relative_to_camera():
    sharp = [cand(i, camera="A") for i in range(10)]
    for c in sharp:
        c.sharp_peak = 1000.0
    soft = cand(20, camera="A")
    soft.sharp_peak = 40.0
    other = [cand(30 + i, camera="B") for i in range(10)]
    for c in other:
        c.sharp_peak = 150.0
    assert P.mark_blurry(sharp + [soft] + other) == 1
    assert soft.blurry and not other[0].blurry


def test_moments_group_by_time_and_place_across_cameras():
    a = cand(1, minute=0, camera="A")
    b = cand(2, minute=1, camera="B")        # 1 min later, other camera: same moment
    c = cand(3, minute=10, camera="A")       # later: new moment
    d = cand(4, minute=1, camera="A")
    d.asset.gps_lat, d.asset.gps_lon = 32.0, -16.0
    e = cand(5, minute=1, camera="B")
    e.asset.gps_lat, e.asset.gps_lon = 32.1, -16.0   # 11 km away: not the same moment
    a.asset.gps_lat, a.asset.gps_lon = 32.0, -16.0
    n = P.assign_moments([a, b, c, d, e])
    assert a.moment == b.moment and c.moment != a.moment
    assert d.moment == a.moment and e.moment != a.moment and n >= 3


def test_moments_do_not_chain_across_a_long_run():
    run = [cand(i, minute=i * 2) for i in range(30)]   # a photo every 2 minutes for an hour
    P.assign_moments(run)
    assert len({c.moment for c in run}) >= 10


def test_limit_per_moment_prefers_video_plus_still_and_counts_sections():
    v = cand(1, kind="video", minute=0, star=4.0)
    s1 = cand(2, kind="detail", minute=1, star=4.5)
    s2 = cand(3, kind="detail", minute=1, star=4.4, vec=s1.vec)   # near duplicate of s1
    for c in (v, s1, s2):
        c.moment = 7
    kept = P.limit_per_moment([v, s1, s2], 2)
    assert len(kept) == 2 and {c.kind for c in kept} == {"video", "detail"}
    assert P.limit_per_moment([v, s1, s2], 2, {7: 1}) and len(P.limit_per_moment([v, s1, s2], 2, {7: 1})) == 1
    assert P.limit_per_moment([v, s1, s2], 2, {7: 2}) == []


def test_storyboard_cards_may_carry_a_duration_without_a_serialisation_warning():
    """The manifest card holds a float duration_sec; the storyboard's card dicts used to be Dict[str, str] and warned on every dump."""
    import warnings
    from src.core.models import NarrativeStoryboard
    sb = NarrativeStoryboard(title="t", theme="t", user_prompt="t", opening_card={"title": "Forty", "duration_sec": 3.0},
                             end_card={"title": "End", "duration_sec": 3.0})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert NarrativeStoryboard.model_validate_json(sb.model_dump_json()).opening_card["duration_sec"] == 3.0
