"""Tests for the camera match (C2): src/render/camera_match.py and its wiring (manifest, decisions, assembler, clean)."""
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.core.manifest import ProjectManifest
from src.core.models import Chapter, MediaType, MotionEffect, NarrativeStoryboard, TimelineClip
from src.render import camera_match as CM2, correction as C, correction_measure as M, working as W

LOOK = "atlantic"
T0 = datetime(2025, 5, 27, 12, 0, 0)


# ------------------------------------------------------------------ synthetic scenes

def scene(cast=(1.0, 1.0, 1.0), level=1.0, seed=0, patches=((0.10, 0.25, 0.60), (0.10, 0.30, 0.06), (0.40, 0.12, 0.08)), size=(96, 128)):
    """Source signal pixels (N, 3): a grey ramp (the neutral surfaces) and three coloured patches, the whole scene
    multiplied in scene-linear light by ``cast`` and ``level``, the way a camera that renders colour differently would see it."""
    rng = np.random.default_rng(seed)
    h, w = size
    lin = np.zeros((h, w, 3))
    lin[:, : w // 2] = np.linspace(0.08, 0.5, w // 2)[None, :, None]
    lin[: h // 2, w // 2:] = patches[0]
    lin[h // 2:, w // 2: 3 * w // 4] = patches[1]
    lin[h // 2:, 3 * w // 4:] = patches[2]
    lin = lin * level * np.asarray(cast)[None, None, :] * (1.0 + 0.01 * rng.standard_normal(lin.shape))
    # a photo: the scene and the cast are Rec.709 linear light, and it reaches the working space through the photo input transform
    return W.encode(np.clip(lin, 0, 1) @ W.M_709_TO_2020.T).astype(np.float32).reshape(-1, 3)


def thumbs(cast=(1.0, 1.0, 1.0), conf=1.0, seed=0, **kw):
    return CM2.Thumbs(scene(cast, seed=seed, **kw), False, C.Auto(confidence=conf))


def cap(aid, camera, dt=0.0, lat=None, lon=None, inferred=False):
    return CM2.Capture(aid, camera, T0 + timedelta(seconds=dt), lat, lon, inferred, f"/m/{aid}.jpg", False, 0.0)


def neutral_gap(sig_a, corr_a, sig_b, corr_b=None):
    a = CM2.neutral_of(sig_a, corr_a, LOOK)
    b = CM2.neutral_of(sig_b, corr_b, LOOK)
    return max(abs(a.lr - b.lr), abs(a.lb - b.lb))


class FakeSource(CM2.ThumbSource):
    """Thumbnails from a table keyed by asset id instead of from disk."""

    def __init__(self, table):
        super().__init__(LOOK, Path("."), None, None)
        self.table = table

    def get(self, item):
        return self.table.get(item.asset_id)

    def prefetch(self, items):
        pass


def shot(cid, camera="K", group="c1", asset=None):
    return CM2.Shot(cid, asset or cid, group, camera, f"/m/{cid}.jpg", False)


CAST = (1.08, 1.0, 0.93)   # a camera that renders 8 percent too red and 7 percent too blue-poor


# ------------------------------------------------------------------ the maths

def test_solve_wb_removes_a_known_cast_between_two_cameras():
    ref = thumbs()
    target = CM2.neutral_of(ref.sig, None, LOOK)
    for cast in ((1.08, 1.0, 0.93), (0.94, 1.0, 1.07), (1.0, 1.0, 0.90), (1.12, 1.0, 1.0)):
        other = thumbs(cast, seed=1)
        before = neutral_gap(other.sig, None, ref.sig)
        g = CM2.solve_wb(other.sig, None, LOOK, (target.lr, target.lb))
        corr = CM2._scaled(None, np.array([g[0], 0.0, g[1]]))        # g is a Rec.709 gain; a Correction's gain is a working-space gain
        after = neutral_gap(other.sig, corr, ref.sig)
        assert before > 0.05 and after < 0.01, f"cast {cast}: the neutral colours differ by {before:.3f} before and {after:.3f} after"
        # and it is the inverse of the cast (scene-linear gains, red and blue against green)
        assert abs(np.exp(g[0]) - 1.0 / cast[0]) < 0.02 and abs(np.exp(g[1]) - 1.0 / cast[2]) < 0.02


def test_the_neutral_statistic_follows_the_cast_not_the_content():
    base = CM2.neutral_of(scene(), None, LOOK)
    other_content = CM2.neutral_of(scene(patches=((0.45, 0.35, 0.10), (0.05, 0.08, 0.40), (0.20, 0.45, 0.15)), seed=3), None, LOOK)
    cast = CM2.neutral_of(scene(CAST), None, LOOK)
    assert abs(other_content.lr - base.lr) < 0.02 and abs(other_content.lb - base.lb) < 0.02, "different colours in the frame, same neutrals"
    assert cast.lr - base.lr > 0.05 and base.lb - cast.lb > 0.05, "a cast moves them"
    assert base.chroma < CM2.CHROMA_OK + 4


def test_solve_ev_matches_the_band_luma():
    ref = CM2.neutral_of(scene(), None, LOOK)
    for level in (0.6, 1.5):
        sig = scene(level=level)
        ev = CM2.solve_ev(sig, None, LOOK, ref.luma)
        corr = C.Correction(tuple(2.0 ** ev for _ in range(3)))
        got = CM2.neutral_of(sig, corr, LOOK).luma
        assert abs(np.log2(got / ref.luma)) < 0.05
        assert (ev > 0) == (level < 1.0), "a dark shot is brought up, a bright one down"


def test_split_gain_is_luma_normalised_white_balance_and_exposure():
    wb, ev = CM2.split_gain(np.log(np.array([1.2, 1.0, 0.8])))
    assert abs(float(np.dot(C.LUMA_709, wb)) - 1.0) < 1e-9
    assert wb[0] / wb[1] == pytest.approx(1.2) and wb[2] / wb[1] == pytest.approx(0.8)
    wb2, ev2 = CM2.split_gain(np.log(np.array([2.0, 2.0, 2.0])))
    assert ev2 == pytest.approx(1.0) and wb2 == pytest.approx((1.0, 1.0, 1.0))


# ------------------------------------------------------------------ same place, same moment

def test_partners_must_be_close_in_time_and_place():
    a = cap("a", "K", 0, 32.80, -16.60)
    assert CM2.same_moment(a, cap("b", "M", 170, 32.8003, -16.60)) == 170
    assert CM2.same_moment(a, cap("b", "M", 190, 32.80, -16.60)) is None, "more than three minutes"
    assert CM2.same_moment(a, cap("b", "M", 20, 32.81, -16.60)) is None, "1.1 km away"
    near = cap("n", "M", 20, 32.8015, -16.60)    # about 170 m
    assert CM2.same_moment(a, near) is None
    assert CM2.same_moment(cap("a", "K", 0, 32.80, -16.60, inferred=True), near) == 20, "a borrowed position gets 300 m"
    assert CM2.same_moment(cap("a", "K", 0), cap("b", "M", 20, 32.0, -16.0)) == 20, "no position at all: time decides"
    assert CM2.same_moment(CM2.Capture("x", "K", None), a) is None
    from datetime import timezone
    assert CM2.same_moment(CM2.Capture("x", "K", T0.replace(tzinfo=timezone.utc)), a) is None, "a clock with a time zone against one without"


def test_partner_candidates_are_the_reference_cameras_nearest_first():
    lib = {c.asset_id: c for c in [cap("k", "K", 0), cap("m1", "M", 100), cap("m2", "M", -30), cap("m3", "M", 400), cap("k2", "K", 5)]}
    got = CM2.partner_candidates(lib["k"], "M", lib)
    assert [c.asset_id for _, c in got] == ["m2", "m1"]
    assert CM2.partner_candidates(lib["k"], "Z", lib) == []


def test_the_capture_index_applies_clock_offsets_and_borrowed_positions(tmp_path):
    from src.core.models import MediaAsset
    def asset(i, cam, t, lat=None):
        return MediaAsset(id=i, file_path=f"/m/{i}", media_type=MediaType.PHOTO, created_at=T0 + timedelta(seconds=t), camera_model=cam, gps_lat=lat, gps_lon=-16.6 if lat else None)
    (tmp_path / "scan_manifest.json").write_text(json.dumps([a.model_dump(mode="json") for a in (asset("m", "M", 0, 32.8), asset("k", "K", 60))]))
    man = ProjectManifest.model_validate({"title": "t", "camera_offsets": {"K": -30.0}, "chapters": []})
    idx = CM2.load_capture_index(tmp_path, man)
    assert (idx["k"].created_at - T0).total_seconds() == 30 and idx["k"].inferred and idx["k"].lat == pytest.approx(32.8)
    assert CM2.load_capture_index(tmp_path / "nowhere") == {}


# ------------------------------------------------------------------ evidence from partners

def partners_for(n=3, cast=(1.0, 1.0, 1.0), conf=1.0, dt=20.0, seed0=10, **kw):
    return [CM2.Partner(f"m{i}", thumbs(cast, conf, seed=seed0 + i, **kw), None, dt) for i in range(n)]


def test_evidence_gives_the_shot_its_partners_neutral_colour():
    other = thumbs(CAST, conf=0.0, seed=1)
    ev, why = CM2.evidence_for(other.sig, None, LOOK, partners_for(4))
    assert ev is not None and why == "" and ev.n_eff == pytest.approx(4.0, abs=0.01) and ev.agree == 1.0
    assert abs(np.exp(ev.g[0]) - 1 / 1.08) < 0.02 and abs(np.exp(ev.g[1]) - 1 / 0.93) < 0.02
    assert set(ev.partners) == {"m0", "m1", "m2", "m3"}


def test_no_partner_no_evidence_and_the_reason_is_plain():
    other = thumbs(CAST, conf=0.0)
    ev, why = CM2.evidence_for(other.sig, None, LOOK, [])
    assert ev is None and "no trusted partner" in why


def test_partners_c1_did_not_trust_are_ignored():
    other = thumbs(CAST, conf=0.0, seed=1)
    ev, why = CM2.evidence_for(other.sig, None, LOOK, partners_for(3, conf=0.4))
    assert ev is None and "trusted partner" in why
    half = CM2.evidence_for(other.sig, None, LOOK, partners_for(3, conf=0.7))[0]
    assert half is not None and 0.0 < half.n_eff < 3.0 * 0.6, "a half-trusted partner counts for about half"


def test_a_partner_without_neutral_surface_is_ignored():
    meadow = [CM2.Partner("meadow", CM2.Thumbs(W.encode(np.clip(np.full((4000, 3), 0.3) * np.array([0.35, 1.0, 0.25]), 0, 1) @ W.M_709_TO_2020.T).astype(np.float32), False, C.Auto(confidence=1.0)), None, 10.0)]
    ev, why = CM2.evidence_for(thumbs(CAST, 0.0).sig, None, LOOK, meadow)
    assert ev is None and "trusted partner" in why


def test_a_shot_with_no_neutral_surface_of_its_own_is_left_to_the_pools():
    meadow = W.encode(np.clip(np.full((4000, 3), 0.3) * np.array([0.35, 1.0, 0.25]), 0, 1) @ W.M_709_TO_2020.T).astype(np.float32)
    ev, why = CM2.evidence_for(meadow, None, LOOK, partners_for(3))
    assert ev is None and "no neutral surface of its own" in why


def test_partners_that_disagree_weaken_the_evidence():
    other = thumbs(CAST, conf=0.0, seed=1)
    agree = CM2.evidence_for(other.sig, None, LOOK, partners_for(4))[0]
    mixed = partners_for(2, cast=(1.0, 1.0, 1.0)) + partners_for(2, cast=(1.12, 1.0, 0.88), seed0=30)
    ev = CM2.evidence_for(other.sig, None, LOOK, mixed)[0]
    assert agree.agree == 1.0 and ev.agree < 0.8


def test_the_nearer_partners_weigh_more():
    near = CM2.evidence_for(thumbs(CAST, 0.0).sig, None, LOOK, partners_for(1, dt=10.0))[0]
    far = CM2.evidence_for(thumbs(CAST, 0.0).sig, None, LOOK, partners_for(1, dt=170.0))[0]
    assert near.n_eff == pytest.approx(1.0, abs=0.01) and far.n_eff == pytest.approx(0.54, abs=0.02)


# ------------------------------------------------------------------ a storyboard: shots, partners, tiers

def world(n_k=4, cast=CAST, k_conf=0.0, m_conf=1.0, n_partners=4, with_far_partners=False):
    """A chapter shot mostly by M (reference camera) with n_k shots of K whose cameras differ by ``cast``. Each K shot has
    ``n_partners`` M partners in the library within a minute."""
    shots, table, lib = [], {}, {}
    for i in range(n_k + 3):
        m_id = f"mm{i}"
        shots.append(shot(m_id, "M", asset=m_id))
        table[m_id] = thumbs(conf=m_conf, seed=100 + i)
        lib[m_id] = cap(m_id, "M", dt=1000.0 * i)
    for j in range(n_k):
        k_id = f"kk{j}"
        shots.append(shot(k_id, "K", asset=k_id))
        table[k_id] = thumbs(cast, conf=k_conf, seed=200 + j)
        lib[k_id] = cap(k_id, "K", dt=10000.0 + 1000.0 * j)
        for p in range(n_partners):
            pid = f"pp{j}_{p}"
            table[pid] = thumbs(conf=m_conf, seed=300 + 10 * j + p)
            lib[pid] = cap(pid, "M", dt=10000.0 + 1000.0 * j + 10.0 + 5 * p)
    return shots, table, lib


def run_match(shots, table, lib, strength=1.0, corr=None, declared=None, disabled=None, skip=None):
    spec = C.CorrectionSpec()
    return CM2.match_storyboard(shots, corr or {}, spec, strength, LOOK, FakeSource(table), lib, declared, disabled, skip)


def test_a_known_cast_is_removed_for_a_shot_c1_was_unsure_about():
    shots, table, lib = world(n_k=1, n_partners=5)
    rep = run_match(shots, table, lib)
    m = rep.matches["kk0"]
    assert m.tier == "pair" and len(m.partners) >= 5 and "matched toward" in m.reasons[0]
    corr = CM2.apply(None, m)
    ref = thumbs(seed=0)
    before, after = neutral_gap(table["kk0"].sig, None, ref.sig), neutral_gap(table["kk0"].sig, corr, ref.sig)
    assert after < 0.45 * before, f"neutral gap {before:.3f} to {after:.3f}"
    assert m.wb[0] < 1.0 < m.wb[2] or m.wb[0] / m.wb[1] < 1.0, "the red-heavy camera is pulled back in red"
    assert "kk0" not in rep.skipped and not any(c.startswith("mm") for c in rep.matches), "only the other camera's shots are matched"


def test_the_share_applied_follows_how_many_partners_and_how_unsure_c1_was():
    def red_pct(**kw):
        shots, table, lib = world(n_k=1, **kw)
        rep = run_match(shots, table, lib)
        m = rep.matches.get("kk0")
        return 0.0 if m is None else abs(m.wb[0] / m.wb[1] - 1.0)
    full, one, c1_half, c1_sure = red_pct(n_partners=5), red_pct(n_partners=1), red_pct(n_partners=5, k_conf=0.5), red_pct(n_partners=5, k_conf=1.0)
    assert full > 0.05
    assert one < 0.75 * full and one > 0.3 * full, "one partner is a noisy witness: about half"
    assert 0.35 * full < c1_half < 0.65 * full, "C1 already applied half of what it believed"
    assert c1_sure == 0.0, "a shot C1 was sure about is left alone"


def test_the_match_is_bounded_and_snapped_to_c1_steps():
    shots, table, lib = world(n_k=1, cast=(1.14, 1.0, 0.88), n_partners=6)
    m = run_match(shots, table, lib).matches["kk0"]
    assert abs(m.wb[0] / m.wb[1] - 1.0) <= CM2.WB_MAX + 0.005 and abs(m.wb[2] / m.wb[1] - 1.0) <= CM2.WB_MAX + 0.005
    r, b = m.wb[0] / m.wb[1], m.wb[2] / m.wb[1]
    assert abs(r * 100 - round(r * 100)) < 1e-6 and abs(b * 100 - round(b * 100)) < 1e-6, "red and blue against green are whole percents"
    assert abs(float(np.dot(C.LUMA_709, m.wb)) - 1.0) < 1e-6 and m.ev == 0.0


def test_a_difference_too_big_for_two_phones_is_the_light_and_is_not_applied():
    m, why = CM2.to_match(np.array([0.30, 0.20]), 1.0, 0.0, 0.0, "pair", ("p",), None)
    assert m is None and "light changing" in why
    m, why = CM2.to_match(np.zeros(2), 1.0, 0.7, 1.0, "profile", (), None)
    assert m is None and "light changing" in why, "and the same for an exposure no camera explains"
    # a cast so strong that the shot's least coloured pixels are not neutral any more gives no evidence at all
    shots, table, lib = world(n_k=1, cast=(1.35, 1.0, 0.70), n_partners=5)
    rep = run_match(shots, table, lib)
    assert "kk0" not in rep.matches and "no neutral surface of its own" in rep.skipped["kk0"]


def test_a_difference_below_the_smallest_step_is_not_applied():
    shots, table, lib = world(n_k=1, cast=(1.004, 1.0, 0.998), n_partners=5)
    rep = run_match(shots, table, lib)
    assert "kk0" not in rep.matches and "below the smallest step" in rep.skipped["kk0"]


def test_without_partners_in_time_there_is_no_match_and_the_reason_is_recorded():
    shots, table, lib = world(n_k=1, n_partners=0)
    rep = run_match(shots, table, lib)
    assert rep.matches == {} and "no trusted partner" in rep.skipped["kk0"] and "neither the chapter nor the project" in rep.skipped["kk0"]


def test_strength_scales_the_match_and_zero_turns_it_off():
    shots, table, lib = world(n_k=1, n_partners=5)
    full = run_match(shots, table, lib).matches["kk0"]
    half = run_match(shots, table, lib, strength=0.5).matches["kk0"]
    assert abs(half.wb[0] / half.wb[1] - 1.0) < abs(full.wb[0] / full.wb[1] - 1.0)
    assert run_match(shots, table, lib, strength=0.0).matches == {}


def test_a_chapter_or_a_shot_can_be_switched_out():
    shots, table, lib = world(n_k=2, n_partners=5)
    rep = run_match(shots, table, lib, disabled={"c1"})
    assert rep.matches == {} and "switched off" in rep.skipped["kk0"] and "switched off" in rep.skipped["kk1"]
    rep2 = run_match(shots, table, lib, skip={"kk1": "the shot's grade replaces the automatic correction"})
    assert set(rep2.matches) == {"kk0"} and "grade replaces" in rep2.skipped["kk1"]


def test_the_chapter_pool_serves_a_shot_with_no_partners_of_its_own():
    shots, table, lib = world(n_k=5, n_partners=5)
    lonely = shot("kk_lonely", "K")
    shots.append(lonely)
    table["kk_lonely"] = thumbs(CAST, conf=0.0, seed=999)
    lib["kk_lonely"] = cap("kk_lonely", "K", dt=500000.0)       # nowhere near anyone
    rep = run_match(shots, table, lib)
    m = rep.matches["kk_lonely"]
    assert m.tier == "chapter" and m.partners == ()
    assert m.wb[0] / m.wb[1] < 1.0 and rep.matches["kk0"].tier == "pair"


def test_a_pool_that_is_not_significant_or_not_one_population_is_not_used():
    shots, table, lib = world(n_k=5, cast=(1.0, 1.0, 1.0), n_partners=5)
    lonely = shot("kk_lonely", "K")
    shots.append(lonely)
    table["kk_lonely"] = thumbs(CAST, conf=0.0, seed=999)
    lib["kk_lonely"] = cap("kk_lonely", "K", dt=500000.0)
    rep = run_match(shots, table, lib)
    assert "kk_lonely" not in rep.matches and "neither the chapter nor the project" in rep.skipped["kk_lonely"], "the cameras agree: nothing to apply"
    # half the shots one way, half the other: not one population
    shots, table, lib = world(n_k=6, n_partners=5)
    for j in range(3):
        table[f"kk{j}"] = thumbs((0.92, 1.0, 1.07), conf=0.0, seed=200 + j)
    shots.append(shot("kk_lonely", "K"))
    table["kk_lonely"] = thumbs(CAST, conf=0.0, seed=999)
    lib["kk_lonely"] = cap("kk_lonely", "K", dt=500000.0)
    assert "kk_lonely" not in run_match(shots, table, lib).matches


def test_the_project_profile_is_the_fallback_when_a_chapter_has_no_pair_and_needs_enough_shots():
    # a library with many close pairs outside the film, a film shot with none of its own
    shots, table, lib = world(n_k=0)
    for j in range(12):
        k_id, m_id = f"lk{j}", f"lm{j}"
        table[k_id], table[m_id] = thumbs(CAST, 0.0, seed=500 + j), thumbs(conf=1.0, seed=600 + j)
        lib[k_id], lib[m_id] = cap(k_id, "K", 20000.0 + 900 * j), cap(m_id, "M", 20000.0 + 900 * j + 15)
    shots.append(shot("film_k", "K"))
    table["film_k"] = thumbs(CAST, 0.0, seed=700)
    lib["film_k"] = cap("film_k", "K", dt=900000.0)
    rep = run_match(shots, table, lib)
    m = rep.matches["film_k"]
    assert m.tier == "profile" and m.wb[0] / m.wb[1] < 1.0
    pr = rep.profiles["K -> M"]["unsure"]
    assert pr["significant"] is True and pr["shots"] >= CM2.PROFILE_MIN_SHOTS - 0.5 and pr["red_pct"] < -3.0
    few = {k: v for k, v in lib.items() if not k.startswith(("lk1", "lm1")) or k in ("lk0", "lm0")}     # too few pairs left
    few = {k: v for k, v in few.items() if k not in {f"lk{j}" for j in range(3, 12)} | {f"lm{j}" for j in range(3, 12)}}
    rep2 = run_match(shots, table, few)
    assert "film_k" not in rep2.matches and rep2.profiles["K -> M"].get("shots") == 0


def test_an_exposure_difference_found_project_wide_is_applied_bounded():
    shots, table, lib = world(n_k=0)
    for j in range(12):
        k_id, m_id = f"lk{j}", f"lm{j}"
        table[k_id], table[m_id] = thumbs((1.0, 1.0, 1.0), 1.0, seed=500 + j, level=0.75), thumbs(conf=1.0, seed=600 + j)
        lib[k_id], lib[m_id] = cap(k_id, "K", 20000.0 + 900 * j), cap(m_id, "M", 20000.0 + 900 * j + 15)
    shots.append(shot("film_k", "K"))
    table["film_k"] = thumbs(conf=0.9, seed=700, level=0.75)
    lib["film_k"] = cap("film_k", "K", dt=900000.0)
    rep = run_match(shots, table, lib)
    m = rep.matches["film_k"]
    assert 0.0 < m.ev <= CM2.EV_MAX + 1e-9 and abs(round(m.ev * 10) - m.ev * 10) < 1e-6, "brighter, bounded, in tenths of a stop"
    assert rep.profiles["K -> M"]["sure"]["ev"] > 0.25


# ------------------------------------------------------------------ the reference of a chapter

def autos(**conf):
    return {k: C.Auto(confidence=v) for k, v in conf.items()}


def test_the_reference_is_the_most_trusted_shot_of_the_camera_with_more_shots_in_the_chapter():
    shots = [shot("a", "M"), shot("b", "M"), shot("c", "M"), shot("d", "K"), shot("e", "K")]
    ref = CM2.choose_references(shots, autos(a=0.4, b=0.95, c=0.9, d=1.0, e=1.0))["c1"]
    assert (ref.camera, ref.asset_id, ref.source) == ("M", "b", "auto") and ref.confidence == pytest.approx(0.95)
    first = CM2.choose_references(shots, autos(a=1.0, b=1.0, c=0.2, d=1.0, e=1.0))["c1"]
    assert first.asset_id == "a", "ties go to the first shot"


def test_a_tie_in_a_chapter_goes_to_the_camera_with_more_shots_in_the_film_then_to_the_name():
    shots = [shot("a", "M"), shot("b", "K"), shot("c", "M", group="c2"), shot("d", "M", group="c2"), shot("e", "K", group="c2")]
    refs = CM2.choose_references(shots, autos(a=1, b=1, c=1, d=1, e=1))
    assert refs["c1"].camera == "M", "two cameras, one shot each: M has three shots in the film"
    tie = CM2.choose_references([shot("a", "K"), shot("b", "M")], autos(a=1, b=1))
    assert tie["c1"].camera == "K", "everything equal: by name"


def test_a_named_reference_wins_even_from_the_other_camera_and_an_unknown_one_falls_back_with_a_note():
    shots = [shot("a", "M"), shot("b", "M"), shot("d", "K")]
    ref = CM2.choose_references(shots, autos(a=1, b=1, d=0.2), {"c1": "d"})["c1"]
    assert (ref.camera, ref.asset_id, ref.source) == ("K", "d", "declared")
    bad = CM2.choose_references(shots, autos(a=1, b=1, d=0.2), {"c1": "zz"})["c1"]
    assert bad.source == "auto" and "not a shot of this chapter" in bad.note


def test_cold_open_and_reprise_have_no_reference_and_a_chapter_without_cameras_has_none():
    shots = [shot("a", "M", group="cold_open"), shot("b", "M"), shot("c", None, group="c2")]
    refs = CM2.choose_references(shots, autos(a=1, b=1))
    assert "cold_open" not in refs and refs["c1"].asset_id == "b"


def test_a_named_reference_flips_the_direction_of_the_match():
    shots, table, lib = world(n_k=3, n_partners=0)
    for j in range(3):                          # K shots now have K partners at the same moment; M shots lack neutral trust
        lib[f"kp{j}"] = cap(f"kp{j}", "K", dt=10000.0 + 1000.0 * j + 12)
        table[f"kp{j}"] = thumbs(conf=1.0, seed=900 + j)
    rep = run_match(shots, table, lib, declared={"c1": "kk0"})
    assert rep.references["c1"].camera == "K"
    assert set(rep.matches) <= {s.clip_id for s in shots if s.camera == "M"}, "the M shots are now the other camera"


def test_the_reference_shot_is_a_partner_when_close_in_time_and_always_when_named():
    shots, table, lib = world(n_k=1, n_partners=0)
    lib["mm0"] = cap("mm0", "M", dt=10000.0 + 100.0)                 # the chapter's reference is close to the K shot
    table["mm0"] = thumbs(conf=1.0, seed=100)
    refs = run_match(shots, table, lib, corr={}).references
    assert refs["c1"].asset_id == "mm0"
    rep = run_match(shots, table, lib)
    assert rep.matches["kk0"].partners == ("mm0",) and rep.matches["kk0"].reference == "mm0"
    lib["mm0"] = cap("mm0", "M", dt=10000.0 + 100000.0)              # far away in time
    assert "kk0" not in run_match(shots, table, lib).matches
    rep = run_match(shots, table, lib, declared={"c1": "mm0"})
    assert rep.references["c1"].source == "declared" and "kk0" in rep.matches, "a person who names a reference vouches for it"


def test_declared_references_come_from_the_manifest_and_the_decisions_which_win():
    man = ProjectManifest.model_validate({"title": "t", "chapters": [
        {"id": "c1", "name": "c1", "center": {"lat": 0, "lon": 0}, "match": {"date": {"days": ["2026-01-01"]}}, "camera_match": {"reference": "a"}},
        {"id": "c2", "name": "c2", "center": {"lat": 0, "lon": 0}, "match": {"date": {"days": ["2026-01-02"]}}, "camera_match": {"enabled": False}},
        {"id": "c3", "name": "c3", "center": {"lat": 0, "lon": 0}, "match": {"date": {"days": ["2026-01-03"]}}}]})
    shots = [shot("a", "M"), shot("b", "K"), shot("c", "M", group="c2")]
    declared, off = CM2.declared_references(man, shots)
    assert declared == {"c1": "a"} and off == {"c2"}
    declared, _ = CM2.declared_references(man, shots, ["b"])
    assert declared == {"c1": "b"}


# ------------------------------------------------------------------ composing with C1

def test_apply_multiplies_the_match_into_c1_and_leaves_other_shots_alone():
    c1 = C.Correction((1.1, 1.0, 0.9), 1.2)
    m = CM2.Match((1.05, 0.98, 0.97), 0.1, 0.5, "pair")
    out = CM2.apply(c1, m)
    assert out is not None and out.saturation == 1.2
    assert np.allclose(out.gain, np.asarray(c1.gain) * np.asarray(m.gain()))
    assert CM2.apply(c1, None) is c1 and CM2.apply(None, None) is None
    assert CM2.apply(c1, CM2.Match()) is c1, "an identity match changes nothing"
    assert CM2.apply(None, m).gain == pytest.approx(m.gain())
    assert CM2.Match.from_json(m.to_json()) == m


# ------------------------------------------------------------------ settings in the manifest and the decisions

def test_the_manifest_chapter_setting_and_project_strength():
    ch = {"id": "c1", "name": "c1", "center": {"lat": 0, "lon": 0}, "match": {"date": {"days": ["2026-01-01"]}}}
    bare = ProjectManifest.model_validate({"title": "t", "chapters": [ch]})
    assert "camera_match" not in bare.model_dump(mode="json")["chapters"][0], "a chapter without the setting dumps as it did before"
    on = ProjectManifest.model_validate({"title": "t", "chapters": [{**ch, "camera_match": {"reference": "IMG_1.HEIC"}}]})
    assert on.model_dump(mode="json")["chapters"][0]["camera_match"] == {"reference": "IMG_1.HEIC", "enabled": True}
    with pytest.raises(ValueError):
        ProjectManifest.model_validate({"title": "t", "chapters": [{**ch, "camera_match": {"referance": "x"}}]})
    assert C.CorrectionSpec().camera_match == 0.0 and C.CorrectionSpec(camera_match=1.0).camera_match == 1.0   # off by default
    with pytest.raises(ValueError):
        C.CorrectionSpec(camera_match=1.5)


def test_decisions_carry_the_match_reference_and_it_never_replans(tmp_path):
    from src.editorial import decisions as D
    from src.editorial.overrides import load_overrides

    doc = D.empty_doc("p")
    doc["assets"]["IMG_1133.MOV"] = {"match_reference": True, "ts": {"match_reference": "2026-10-07T10:00:00+00:00"}}
    D.validate_doc(doc)
    bad = D.empty_doc("p")
    bad["assets"]["IMG_1133.MOV"] = {"match_reference": "yes"}
    with pytest.raises(D.DecisionsError):
        D.validate_doc(bad)
    (tmp_path / "review").mkdir()
    (tmp_path / "review" / "decisions.json").write_text(json.dumps(doc))
    ov = load_overrides(tmp_path)
    assert ov.match_references() == ["IMG_1133.MOV"]
    assert ov.is_empty() and ov.fingerprint() == load_overrides(tmp_path / "nowhere").fingerprint(), "a reference alone is not a planning decision"
    state, changes = D.merge(D.empty_state(), doc)
    assert any(c.field == "match_reference" for c in changes)


def test_a_reference_or_a_chapter_setting_does_not_change_what_the_plan_stage_hashes(tmp_path):
    from src.editorial import decisions as D
    from src.render.checkpoint import project_inputs

    def make(root, ref=None, doc_ref=False):
        root.mkdir(parents=True, exist_ok=True)
        (root / "review").mkdir(exist_ok=True)
        ch = {"id": "c1", "name": "c1", "center": {"lat": 0, "lon": 0}, "match": {"date": {"days": ["2026-01-01"]}}}
        if ref:
            ch["camera_match"] = {"reference": ref}
        import yaml
        (root / "story.yaml").write_text(yaml.safe_dump({"title": "t", "chapters": [ch]}, sort_keys=False))
        d = D.empty_doc("p")
        d["assets"]["a.jpg"] = {"stars": 4, "ts": {"stars": "2026-10-07T10:00:00+00:00"}}
        if doc_ref:
            d["assets"]["a.jpg"].update(match_reference=True)
            d["assets"]["a.jpg"]["ts"]["match_reference"] = "2026-10-07T10:00:00+00:00"
        (root / "review" / "decisions.json").write_text(json.dumps(d))
        m = ProjectManifest.load(root)
        return project_inputs(m)
    a, b, c = make(tmp_path / "a"), make(tmp_path / "b", ref="x.jpg"), make(tmp_path / "c", doc_ref=True)
    for other in (b, c):
        assert other["manifest"] == a["manifest"] and other["story.yaml"] == a["story.yaml"] and other["decisions.json"] == a["decisions.json"] and other["decisions"] == a["decisions"]
        assert other["correction"] != a.get("correction"), "the picture stage knows"
    assert "correction" not in a


# ------------------------------------------------------------------ thumbnails and the cache

def test_thumbnails_are_measured_once_and_kept(tmp_path, monkeypatch):
    src = tmp_path / "a.jpg"
    Image.fromarray((np.random.default_rng(0).random((120, 160, 3)) * 255).astype(np.uint8)).save(src)
    calls = []
    real = M.analyse
    monkeypatch.setattr(M, "analyse", lambda *a, **k: calls.append(1) or real(*a, **k))
    load = lambda p: Image.open(p)  # noqa: E731
    cache = tmp_path / "cache"
    t1 = CM2.measure_thumbs(src, False, 0.0, 0.0, 1.0, LOOK, cache, None, load)
    t2 = CM2.measure_thumbs(src, False, 0.0, 0.0, 1.0, LOOK, cache, None, load)
    assert len(calls) == 1 and t1 is not None and t2 is not None and np.allclose(t1.sig, t2.sig, atol=1e-3) and t1.auto == t2.auto
    assert t1.sig.shape[1] == 3 and len(list((cache / "match").glob("*.npz"))) == 1
    other = tmp_path / "b.jpg"
    Image.new("RGB", (64, 48), (90, 128, 110)).save(other)
    assert CM2.measure_thumbs(other, False, 0.0, 0.0, 1.0, LOOK, cache, None, load, measure=False) is None
    k = lambda **kw: CM2.thumbs_key(src, "video", kw.get("t", 0.0), kw.get("d", 3.0), kw.get("s", 1.0), LOOK)  # noqa: E731
    assert k() == k() and k() != k(t=1.0) and k() != k(d=2.0) and k() != k(s=0.5)
    assert CM2.canonical_range(120.0) == (28.5, 3.0) and CM2.canonical_range(1.0) == (0.0, 1.0)


def test_a_source_that_cannot_be_read_is_none_and_cache_only_runs_record_what_was_missing(tmp_path):
    src = CM2.ThumbSource(LOOK, tmp_path, lambda p: (_ for _ in ()).throw(RuntimeError("no")), lambda p: (_ for _ in ()).throw(RuntimeError("no")))
    assert src.get(shot("a")) is None and not src.missing
    ro = CM2.ThumbSource(LOOK, tmp_path, None, None, measure=False)
    assert ro.get(shot("a")) is None and ro.missing


# ------------------------------------------------------------------ in the assembler

def make_manifest(camera_match=None, correction=None):
    chapters = [{"id": "c1", "name": "c1", "center": {"lat": 0, "lon": 0}, "match": {"date": {"days": ["2026-01-01"]}}}]
    corr = dict(correction or {})
    corr["camera_match"] = 1.0 if camera_match is None else camera_match   # the feature is off by default; these tests turn it on
    return ProjectManifest.model_validate({"title": "t", "chapters": chapters, **({"correction": corr} if corr else {})})


def clip(src, cid, camera):
    return TimelineClip(clip_id=cid, asset_id=cid, source_path=str(src), media_type=MediaType.PHOTO, duration_sec=2.0,
                        motion_effect=MotionEffect.KEN_BURNS_ZOOM_IN, camera_model=camera)


@pytest.fixture
def two_cameras(tmp_path, monkeypatch):
    """A chapter of three M shots and two K shots with five M partners each, thumbnails stubbed, the capture index written to
    the scan cache the assembler reads."""
    from src.core.models import MediaAsset
    shots, table, lib = world(n_k=2, n_partners=5)
    files = {}
    for k in table:
        p = tmp_path / f"{k}.jpg"
        p.write_bytes(b"1" * 100)
        files[k] = p
    assets = [MediaAsset(id=a, file_path=str(files[a]), media_type=MediaType.PHOTO, created_at=c.created_at, camera_model=c.camera) for a, c in lib.items()]
    cache = tmp_path / "c"
    cache.mkdir()
    (cache / "scan_manifest.json").write_text(json.dumps([a.model_dump(mode="json") for a in assets]))
    by_path = {str(p): table[k] for k, p in files.items()}
    monkeypatch.setattr(CM2, "measure_thumbs", lambda path, *a, **k: by_path.get(str(path)))
    monkeypatch.setattr(M, "measure_clip", lambda c, look, cache_dir, probe, load_still, measure=True: by_path[str(c.source_path)].auto)
    sb = NarrativeStoryboard(title="t", theme="t", user_prompt="t", chapters=[
        Chapter(chapter_id="c1", title="a", location_name="a", clips=[clip(files[s.clip_id], s.clip_id, s.camera) for s in shots])])
    return tmp_path, sb, table


def bind(tmp_path, manifest, sb, only=None):
    from src.render.assembler import VideoAssembler
    a = VideoAssembler(tmp_path / "c", tmp_path / "o", manifest=manifest)
    a.bind_moods(sb)
    a.bind_corrections(sb, only=only)
    return a


def test_only_the_matched_shots_change_their_keys(two_cameras):
    tmp_path, sb, _ = two_cameras
    off = bind(tmp_path, make_manifest(0.0), sb)
    on = bind(tmp_path, make_manifest(), sb)
    default = bind(tmp_path, make_manifest(correction={"enabled": True}), sb)
    assert off.match_report is None or off.match_report.matches == {}
    matched = set(on.match_report.matches)
    assert matched == {"kk0", "kk1"}
    ks = lambda a: {c.clip_id: a.clip_key(c) for c in sb.chapters[0].clips}  # noqa: E731
    k_off, k_on = ks(off), ks(on)
    assert {k for k in k_off if k_off[k] != k_on[k]} == matched, "a shot with no match keeps today's key"
    assert ks(default) == k_on
    assert all(on.correction_for(c) is not None for c in sb.chapters[0].clips if c.clip_id in matched)
    again = bind(tmp_path, make_manifest(), sb)
    assert ks(again) == k_on, "keys are stable from one run to the next"


def test_the_match_without_c1_or_without_a_library_is_exactly_c1(two_cameras, tmp_path):
    tmp, sb, _ = two_cameras
    no_c1 = bind(tmp, make_manifest(correction={"enabled": False}), sb)
    assert no_c1._clip_corrections == {} and no_c1.match_report is None
    (tmp / "c" / "scan_manifest.json").unlink()
    bare = bind(tmp, make_manifest(), sb)
    assert bare.match_report is not None and bare.match_report.matches == {}
    ref = bind(tmp, make_manifest(0.0), sb)
    assert {c.clip_id: bare.clip_key(c) for c in sb.chapters[0].clips} == {c.clip_id: ref.clip_key(c) for c in sb.chapters[0].clips}


def test_a_preview_of_one_shot_gets_the_same_match_as_the_film(two_cameras):
    tmp_path, sb, _ = two_cameras
    full = bind(tmp_path, make_manifest(), sb)
    one = bind(tmp_path, make_manifest(), sb, only={"kk1"})
    assert set(one._clip_corrections) <= {"kk1"} and one._clip_corrections["kk1"] == full._clip_corrections["kk1"]


def test_a_manual_grade_that_replaces_the_automatic_correction_is_not_matched(two_cameras):
    tmp_path, sb, _ = two_cameras
    from src.render.assembler import VideoAssembler
    a = VideoAssembler(tmp_path / "c", tmp_path / "o", manifest=make_manifest())
    a.bind_moods(sb)
    a.manual_grades = lambda: {"kk0": C.Grade(exposure_ev=0.3, auto=False)}     # type: ignore[method-assign]
    a.bind_corrections(sb)
    assert "kk0" not in a.match_report.matches and "grade replaces" in a.match_report.skipped["kk0"] and "kk1" in a.match_report.matches
    assert abs(a._clip_corrections["kk0"].ev - 0.3) < 0.03


def test_clean_leaves_two_camera_chapters_unresolved_when_thumbnails_are_missing(tmp_path, monkeypatch):
    """`movie-maker clean` reads caches only. Without the thumbnails it cannot know which shots are matched, so every shot of a
    chapter with two cameras is reported as missing (its cached files are kept); a one-camera chapter is not."""
    files = {}
    for name in ("m1", "m2", "k1", "z1", "z2"):
        files[name] = tmp_path / f"{name}.jpg"
        files[name].write_bytes(b"1" * 100)
    sb = NarrativeStoryboard(title="t", theme="t", user_prompt="t", chapters=[
        Chapter(chapter_id="c1", title="a", location_name="a", clips=[clip(files["m1"], "m1", "M"), clip(files["m2"], "m2", "M"), clip(files["k1"], "k1", "K")]),
        Chapter(chapter_id="c2", title="b", location_name="b", clips=[clip(files["z1"], "z1", "M"), clip(files["z2"], "z2", "M")])])
    monkeypatch.setattr(M, "corrections_for", lambda clips, *a, **k: ({}, set()))   # C1 is not the subject here
    man = make_manifest()
    corr, missing, rep = CM2.resolve_storyboard(sb, man, None, C.settings(man), {}, set(), LOOK, tmp_path / "cold", None, None, measure=False, library={})
    assert rep is not None and rep.missing and missing == {"m1", "m2", "k1"}
    # one camera everywhere: nothing to match, nothing unresolved
    one = NarrativeStoryboard(title="t", theme="t", user_prompt="t", chapters=[
        Chapter(chapter_id="c1", title="a", location_name="a", clips=[clip(files["m1"], "m1", "M"), clip(files["m2"], "m2", "M")])])
    corr, missing, rep = CM2.resolve_storyboard(one, man, None, C.settings(man), {}, set(), LOOK, tmp_path / "cold", None, None, measure=False, library={})
    assert missing == set()


def test_with_the_thumbnails_cached_clean_resolves_the_same_matches_as_the_render(two_cameras):
    tmp_path, sb, _ = two_cameras
    live = bind(tmp_path, make_manifest(), sb)
    man = make_manifest()
    corr, missing, rep = CM2.resolve_storyboard(sb, man, None, C.settings(man), {}, set(), LOOK, tmp_path / "c", None, None, measure=False,
                                                library=CM2.load_capture_index(tmp_path / "c", man))
    assert missing == set() and set(rep.matches) == set(live.match_report.matches)
    assert {k: v.signature() for k, v in corr.items()} == {k: v.signature() for k, v in live._clip_corrections.items()}


def test_a_match_that_fails_leaves_the_shots_with_their_c1_correction(two_cameras, monkeypatch):
    tmp_path, sb, _ = two_cameras
    monkeypatch.setattr(CM2, "match_storyboard", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    a = bind(tmp_path, make_manifest(), sb)
    assert a.match_report is None
    base = bind(tmp_path, make_manifest(0.0), sb)
    assert {c.clip_id: a.clip_key(c) for c in sb.chapters[0].clips} == {c.clip_id: base.clip_key(c) for c in sb.chapters[0].clips}


def test_the_profile_serves_only_shots_the_statistic_can_describe():
    shots, table, lib = world(n_k=0)
    for j in range(12):
        k_id, m_id = f"lk{j}", f"lm{j}"
        table[k_id], table[m_id] = thumbs(CAST, 0.0, seed=500 + j), thumbs(conf=1.0, seed=600 + j)
        lib[k_id], lib[m_id] = cap(k_id, "K", 20000.0 + 900 * j), cap(m_id, "M", 20000.0 + 900 * j + 15)
    meadow = W.encode(np.clip(np.full((4000, 3), 0.3) * np.array([0.35, 1.0, 0.25]), 0, 1) @ W.M_709_TO_2020.T).astype(np.float32)
    shots += [shot("film_meadow", "K"), shot("film_k", "K")]
    table["film_meadow"], table["film_k"] = CM2.Thumbs(meadow, False, C.Auto(confidence=0.0)), thumbs(CAST, 0.0, seed=700)
    lib["film_meadow"], lib["film_k"] = cap("film_meadow", "K", 900000.0), cap("film_k", "K", 910000.0)
    rep = run_match(shots, table, lib)
    assert "film_k" in rep.matches and "film_meadow" not in rep.matches
    assert "no neutral surface of its own" in rep.skipped["film_meadow"], "a shot without a neutral surface is outside what the pool describes"


# ------------------------------------------------------------------ the working space (C9): 709 terms, capture exposure

def test_the_neutral_statistic_does_not_depend_on_the_render_gain_or_the_shoulder(monkeypatch):
    """C2's gates were calibrated on pictures as the camera rendered them: the statistic is read at the capture exposure, so the render
    stage (its gain and its 0.5 shoulder, which compresses the red and blue gaps between two cameras) must not move it."""
    from src.render import working as Wk
    base = CM2.neutral_of(scene(CAST, seed=1), None, LOOK)
    monkeypatch.setattr(Wk, "RENDER_GAIN", 3.0)
    again = CM2.neutral_of(scene(CAST, seed=1), None, LOOK)
    assert (again.lr, again.lb, again.chroma, again.luma) == (base.lr, base.lb, base.chroma, base.luma)


def test_a_cast_reads_the_same_size_as_the_viewer_sees_it():
    """A 709 cast of 8 percent in red is an 8 percent (log 0.077) shift of the neutral's red against green as the viewer sees it, and a
    match gain is the Rec.709 gain that undoes it: applied to the shot as a working-space gain it brings the neutral back."""
    base = CM2.neutral_of(scene(), None, LOOK)
    cast = CM2.neutral_of(scene((1.08, 1.0, 1.0)), None, LOOK)
    assert cast.lr - base.lr == pytest.approx(np.log(1.08), abs=0.01)
    g = CM2.solve_wb(scene((1.08, 1.0, 1.0)), None, LOOK, (base.lr, base.lb))
    assert np.exp(g[0]) == pytest.approx(1 / 1.08, abs=0.01) and abs(g[1]) < 0.01
    m, _ = CM2.to_match(g, 1.0, 0.0, 0.0, "pair", ("p",), None)
    assert m is not None and m.wb[0] / m.wb[1] == pytest.approx(1 / 1.08, abs=0.011), "Match.wb is the Rec.709 gain, snapped to whole percents"
    fixed = CM2.apply(None, m)
    assert fixed is not None and CM2.neutral_of(scene((1.08, 1.0, 1.0)), fixed, LOOK).lr == pytest.approx(base.lr, abs=0.012)
    assert np.dot(C.LUMA_2020, fixed.gain) == pytest.approx(1.0, abs=1e-4), "a white balance does not change exposure (to the difference of the two luma weightings)"


# ------------------------------------------------------------------ one take is one witness

def _partner(pid, start, span=0.0, video=False, camera="M", cast=(1.0, 1.0, 1.0), seed=10):
    return CM2.Partner(pid, thumbs(cast, 1.0, seed=seed), None, 20.0, camera=camera, when=T0 + timedelta(seconds=start), span=span, video=video)


def _n_eff(partners):
    other = thumbs(CAST, conf=0.0, seed=1)
    ev, why = CM2.evidence_for(other.sig, None, LOOK, partners)
    assert ev is not None, why
    return ev.n_eff


def test_consecutive_video_clips_of_one_camera_are_one_witness():
    """A photo against two back-to-back clips of one source (IMG_1570 and IMG_1571 in the film) is one witness, not two."""
    two_takes = [_partner("a", 0, 12.0, True, seed=10), _partner("b", 400, 12.0, True, seed=11)]
    one_take = [_partner("a", 0, 12.0, True, seed=10), _partner("b", 74, 13.0, True, seed=11)]      # IMG_1570 and IMG_1571: the second starts 62 s after the first ends
    assert _n_eff(two_takes) == pytest.approx(2.0, abs=0.01)
    assert _n_eff(one_take) == pytest.approx(1.0, abs=0.01)
    chain = [_partner("a", 0, 12.0, True, seed=10), _partner("b", 74, 12.0, True, seed=11), _partner("c", 150, 12.0, True, seed=12)]
    assert _n_eff(chain) == pytest.approx(1.0, abs=0.01), "a chain of clips is one take"
    assert _n_eff(chain + [_partner("d", 900, 0.0, False, seed=13)]) == pytest.approx(2.0, abs=0.01)


def test_photos_and_other_cameras_are_not_merged_and_a_burst_is():
    spaced = [_partner("a", 0, seed=10), _partner("b", 5, seed=11)]                      # photos 5 s apart: two shots
    assert _n_eff(spaced) == pytest.approx(2.0, abs=0.01)
    burst = [_partner("a", 0, seed=10), _partner("b", 1, seed=11)]                       # 1 s apart: a burst
    assert _n_eff(burst) == pytest.approx(1.0, abs=0.01)
    cams = [_partner("a", 0, 12.0, True, camera="M", seed=10), _partner("b", 20, 12.0, True, camera="N", seed=11)]
    assert _n_eff(cams) == pytest.approx(2.0, abs=0.01), "two phones are two witnesses"
    mixed = [_partner("a", 0, 12.0, True, seed=10), _partner("b", 14, 0.0, False, seed=11)]
    assert _n_eff(mixed) == pytest.approx(2.0, abs=0.01), "a photo after a video is not the same take"
    named = [_partner("a", 0, 12.0, True, seed=10), CM2.Partner("ref", thumbs(), None, 0.0, named=True, camera="M", when=T0 + timedelta(seconds=14), span=0.0, video=True)]
    assert _n_eff(named) >= 1.5, "a named reference always stands on its own"


def test_a_thin_witness_is_not_enough_for_a_match():
    """The IMG_2590 case: a photo, two consecutive clips of one source as partners (each weighted 0.5 by C1's doubt): counted as two
    witnesses the effective partners were 0.84, over the 0.8 needed; as one they are 0.42 and the shot is left to C1."""
    weak = thumbs(conf=0.7, seed=20)
    other = thumbs(CAST, conf=0.0, seed=1)
    a = CM2.Partner("a", weak, None, 20.0, camera="M", when=T0, span=12.0, video=True)
    b = CM2.Partner("b", weak, None, 20.0, camera="M", when=T0 + timedelta(seconds=74), span=12.0, video=True)
    ev, _ = CM2.evidence_for(other.sig, None, LOOK, [a, b])
    assert ev is not None and ev.n_eff < CM2.MIN_NEFF
    apart = CM2.Partner("b", weak, None, 20.0, camera="M", when=T0 + timedelta(seconds=400), span=12.0, video=True)
    ev2, _ = CM2.evidence_for(other.sig, None, LOOK, [a, apart])
    assert ev2 is not None and ev2.n_eff > ev.n_eff * 1.8, "the same two clips, shot minutes apart, are two witnesses"
