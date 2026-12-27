from datetime import datetime, timedelta

import numpy as np

from src.director import reaction as RX

T0 = datetime(2025, 5, 29, 14, 0, 0)


def frame(i, cam, sec, vec=None, **kw):
    return RX.ReactionFrame(i, cam, T0 + timedelta(seconds=sec), vec=vec if vec is not None else np.eye(8, dtype="float32")[hash(i) % 8], **kw)


def test_scene_and_shooter_from_two_cameras_form_a_pair():
    scene = frame("flowers", "A", 0, vec=np.array([1, 0, 0, 0], dtype="float32"))
    shooter = frame("man_shooting", "B", 12, vec=np.array([0.6, 0.6, 0, 0], dtype="float32"), humans=1, shooting=0.8, prominent=1)
    pairs = RX.detect_pairs([scene, shooter])
    assert len(pairs) == 1
    assert (pairs[0].scene_id, pairs[0].shooter_id) == ("flowers", "man_shooting")
    assert "hand is raised" in " ".join(pairs[0].reasons)


def test_same_camera_is_never_a_pair():
    a = frame("a", "A", 0)
    b = frame("b", "A", 5, humans=1, shooting=0.9, prominent=1)
    assert RX.detect_pairs([a, b]) == []


def test_too_far_apart_in_time_or_space_is_not_a_pair():
    scene = frame("s", "A", 0, lat=32.0, lon=-16.0)
    far_t = frame("t", "B", 400, humans=1, shooting=0.9, prominent=1, lat=32.0, lon=-16.0)
    far_km = frame("k", "B", 5, humans=1, shooting=0.9, prominent=1, lat=32.2, lon=-16.0)
    assert RX.detect_pairs([scene, far_t]) == [] and RX.detect_pairs([scene, far_km]) == []


def test_a_near_duplicate_view_is_not_a_different_viewpoint():
    v = np.ones(4, dtype="float32")
    a = frame("a", "A", 0, vec=v)
    b = frame("b", "B", 4, vec=v + 0.01, humans=1, shooting=0.9, prominent=1)
    assert RX.detect_pairs([a, b]) == []


def test_two_people_posing_for_each_other_are_not_a_reaction_pair():
    a = frame("a", "A", 0, humans=1, faces=1, prominent=1)
    b = frame("b", "B", 6, humans=1, faces=1, prominent=1)
    assert RX.detect_pairs([a, b]) == []


def test_a_person_merely_walking_in_the_scene_is_not_a_reaction_pair():
    scene = frame("scene", "A", 0, vec=np.array([1, 0, 0, 0], dtype="float32"))
    back = frame("back", "B", 5, vec=np.array([0.7, 0.7, 0, 0], dtype="float32"), humans=1, faces=0, prominent=1)
    assert RX.detect_pairs([scene, back]) == []


def test_a_person_stooping_toward_the_subject_pairs_and_each_shot_belongs_to_one_pair():
    scene = frame("scene", "A", 0, vec=np.array([1, 0, 0, 0], dtype="float32"))
    stoop = frame("stoop", "B", 5, vec=np.array([0.7, 0.7, 0, 0], dtype="float32"), humans=1, faces=0, prominent=1, bent_over=True)
    stoop2 = frame("stoop2", "B", 9, vec=np.array([0.5, 0.8, 0, 0], dtype="float32"), humans=1, faces=0, prominent=1, bent_over=True)
    pairs = RX.detect_pairs([scene, stoop, stoop2])
    assert len(pairs) == 1 and pairs[0].scene_id == "scene"


def test_pose_scoring_recognises_a_raised_phone():
    from src.curate.pose import score_person
    raised = {"neck_1_joint": (0.5, 0.62), "root": (0.5, 0.5), "left_hand_joint": (0.48, 0.60), "right_hand_joint": (0.52, 0.61), "head_joint": (0.5, 0.68)}
    down = {"neck_1_joint": (0.5, 0.62), "root": (0.5, 0.5), "left_hand_joint": (0.4, 0.45), "right_hand_joint": (0.6, 0.45), "head_joint": (0.5, 0.68)}
    assert score_person(raised)[0] >= 0.7
    assert score_person(down)[0] == 0.0


def test_pose_scoring_flags_a_stooping_figure():
    from src.curate.pose import score_person
    stoop = {"neck_1_joint": (0.63, 0.68), "root": (0.76, 0.60), "left_hand_joint": (0.48, 0.56), "head_joint": (0.52, 0.68)}
    assert score_person(stoop)[1] is True
    upright = {"neck_1_joint": (0.5, 0.62), "root": (0.5, 0.5), "left_hand_joint": (0.4, 0.45), "head_joint": (0.5, 0.68)}
    assert score_person(upright)[1] is False
