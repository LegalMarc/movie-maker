from src.curate import motion_kind as MK
from src.director import mapcopy as MC
from src.director import pacing as PA


def test_energy_sets_the_rhythm():
    assert PA.mean_duration(2) > PA.mean_duration(8)
    assert 1.8 <= PA.mean_duration(10) and PA.mean_duration(0) <= 3.2


def test_weighted_fit_gives_the_earned_hold_the_time():
    d = PA.fit_weighted([1.3, 1.3, 1.3], [3.0, 3.0, 8.0], [1, 1, 3], 11.0)
    assert abs(sum(d) - 11.0) < 1e-6 and d[2] > 6.0 and d[0] < 3.1


def test_weighted_fit_clamps_when_the_target_is_out_of_reach():
    assert PA.fit_weighted([1, 1], [2, 2], [1, 1], 10) == [2, 2]
    assert PA.fit_weighted([1, 1], [2, 2], [1, 1], 1) == [1, 1]


def test_quantize_lands_on_half_beats_and_keeps_the_total():
    d = PA.quantize([2.5, 3.1, 3.4], [1, 1, 1], [5, 5, 8], 100.0, 9.0)
    assert abs(sum(d) - 9.0) < 1e-6
    assert sum(1 for x in d if abs(x / 0.3 - round(x / 0.3)) < 1e-6) >= 2   # 100 bpm: half a beat is 0.3 s


def test_earned_hold_needs_a_reason():
    assert PA.earned_hold("video", 0.0, 0.5, False, 3.0) == 0.0
    assert PA.earned_hold("video", 0.0, 2.2, False, 3.0) == 1.0
    assert PA.earned_hold("pano", 0.0, 0.0, True, 3.0) >= 0.7
    assert PA.earned_hold("video", 0.0, 3.0, False, 5.0, dialogue=True) == 0.0


def test_120_fps_is_slow_motion_and_a_busy_handheld_clip_is_not_a_time_lapse():
    meta = {"fps": 120.0, "avg_fps": 119.9, "has_audio": True}
    assert MK.classify("a", meta, None).kind == "slow_motion"
    walking = {"fps": 30.0, "avg_fps": 30.0, "has_audio": False}
    assert MK.classify("b", walking, 0.67, 17.4).kind == "normal"      # high ratio but the camera moves
    assert MK.classify("c", walking, 0.80, 4.0).kind == "time_lapse"   # silent, still camera, frames jump
    assert MK.classify("d", {"fps": 30.0, "avg_fps": 30.0, "has_audio": True}, 0.5, 3.0).kind == "normal"



def test_the_iphone_time_lapse_signature_decides_before_the_frame_measure():
    hyperlapse = {"fps": 30.0, "avg_fps": 30.0, "has_audio": False, "streams": 1, "apple": True, "playback_intent": False}
    mk = MK.classify("walk", hyperlapse, 0.67, 17.4)                  # the camera moves, the frame measure alone says normal
    assert mk.kind == "time_lapse" and "container signature" in mk.reasons[0]
    assert MK.classify("walk", hyperlapse, None).kind == "time_lapse"  # no measure needed
    normal = dict(hyperlapse, has_audio=True, streams=3, playback_intent=True)
    assert MK.classify("clip", normal, 0.3, 3.0).kind == "normal"
    for one_off in ({"apple": False}, {"has_audio": True}, {"streams": 2}, {"playback_intent": True}):
        assert not MK.apple_time_lapse(dict(hyperlapse, **one_off)), one_off
    assert MK.classify("fast", dict(hyperlapse, fps=240.0, avg_fps=240.0), None).kind == "slow_motion"   # a high frame rate is slow motion first
    assert not MK.apple_time_lapse({"fps": 30.0, "has_audio": False})  # older cached meta without the container facts

def test_map_copy_names_the_place_the_road_and_the_day():
    from datetime import datetime
    k, t, s = MC.map_copy(3, "CHAPTER III", "Sete Verdades", False, "auto", "Old Town", 21.4, False,
                          datetime(2025, 5, 25, 13, 20), datetime(2025, 5, 24, 8, 0))
    assert k == "CHAPTER III · BY ROAD" and t == "Sete Verdades" and s == "From Old Town · 21 km by road"
    k, t, s = MC.map_copy(1, "CHAPTER I", "Porto Moniz", True, "auto", None, 3200.0, False,
                          datetime(2025, 5, 24, 8, 0), datetime(2025, 5, 24, 8, 0))
    assert k.endswith("BY AIR") and s == "Day 1 · 24 May"
    assert "Transit" not in " ".join((k, t, s))
    # near neighbours: the route line says nothing, the day does
    _, _, s = MC.map_copy(2, "CHAPTER II", "Old Town", False, "auto", "Harbour", 1.2, False, datetime(2025, 5, 25, 9, 0), datetime(2025, 5, 24, 8, 0))
    assert s.startswith("Day 2")
    assert MC.map_copy(2, None, "X", False, "none", "A", 50.0, False, None, None)[2] == ""
    assert MC.map_copy(2, None, "X", False, "auto", "A", 50.0, False, None, None, override_subtitle="Custom")[2] == "Custom"
