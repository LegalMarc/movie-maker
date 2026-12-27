from src.curate import focus as F


def test_eyes_open_score_runs_from_shut_to_open():
    assert F.eyes_open_score([0.05, 0.3]) == 0.0
    assert F.eyes_open_score([0.3, 0.3]) == 1.0
    assert 0.0 < F.eyes_open_score([0.15]) < 1.0


def test_eye_aspect_ratio_of_an_outline():
    wide_open = [(0, 0.5), (0.3, 0.9), (0.7, 0.9), (1.0, 0.5), (0.7, 0.1), (0.3, 0.1)]
    shut = [(0, 0.5), (0.3, 0.52), (0.7, 0.52), (1.0, 0.5), (0.7, 0.48), (0.3, 0.48)]
    assert F.eye_aspect_ratio(wide_open) > 0.5 > F.eye_aspect_ratio(shut)


def test_smile_reads_lifted_corners():
    smile = [(0, 0.6), (0.2, 0.4), (0.5, 0.3), (0.8, 0.4), (1.0, 0.6), (0.5, 0.2)]
    frown = [(0, 0.2), (0.2, 0.4), (0.5, 0.5), (0.8, 0.4), (1.0, 0.2), (0.5, 0.6)]
    assert F.smile_score(smile) > 0 > F.smile_score(frown)


def face(**kw):
    base = dict(box=(0.3, 0.3, 0.5, 0.6), quality=0.7, eyes_open=1.0, smile=0.3, height=0.3, cropped=False)
    base.update(kw)
    return F.FaceGrade(**base)


def test_face_grade_prefers_open_eyes_big_uncropped_faces():
    good = F.grade_face(face())
    assert good > F.grade_face(face(eyes_open=0.0)) + 0.2
    assert good > F.grade_face(face(cropped=True))
    assert good > F.grade_face(face(height=0.08))


def test_two_shot_needs_both_faces_to_look_good():
    both = F.still_face_score([face(), face()])
    one_bad = F.still_face_score([face(), face(eyes_open=0.0, quality=0.2)])
    assert both > one_bad + 0.1
    assert F.still_face_score([face(height=0.01)]) == 0.0   # a bystander does not count


def test_gate_is_relative_to_the_cameras_median_and_has_no_exceptions():
    values = {f"a{i}": ("cam1", False, 1000.0) for i in range(10)}
    values.update({f"b{i}": ("cam2", False, 200.0) for i in range(10)})
    med = F.median_by_group(values)
    assert not F.out_of_focus(900, "cam1", False, med, 0.35)
    assert F.out_of_focus(200, "cam1", False, med, 0.35)         # soft for cam1
    assert not F.out_of_focus(200, "cam2", False, med, 0.35)     # normal for the other phone


def test_small_groups_fall_back_to_the_pooled_median():
    med = {("cam1", False): 1000.0}
    assert F.out_of_focus(100, "cam9", False, med, 0.35)
    assert not F.out_of_focus(100, "cam9", True, med, 0.35)      # no median for faces at all: not judged


def test_the_sharper_take_of_a_burst_wins_the_moment():
    import math
    from datetime import datetime, timedelta

    import numpy as np

    from src.core.models import MediaAsset, MediaType
    from src.director import planner as P

    def still(i, rel):
        a = MediaAsset(id=i, file_path=f"/x/{i}", media_type=MediaType.PHOTO, created_at=datetime(2025, 5, 24, 19, 32) + timedelta(seconds=len(i)))
        c = P.Cand(a, "people", 3.0, 2, 1, 1.3, 0.0, 0.0, 0.0, np.ones(8, dtype="float32"), a.created_at, 2.4, 1.8, 3.0, None)
        c.bonuses["sharpness"] = P.SHARP_W * max(-1.0, min(1.0, math.log2(rel) / 2.0))
        c.bonus = sum(c.bonuses.values())
        c.moment = 1
        return c

    soft, sharp = still("soft", 0.59), still("sharp", 0.98)
    kept = P.limit_per_moment([soft, sharp], 1)
    assert kept == [sharp]
