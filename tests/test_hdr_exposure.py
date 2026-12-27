"""HDR master exposure: HLG diffuse white at 203 nits, equal to graphics white.

The HDR master used to carry the SDR master's exposure, which puts the camera's diffuse white (HLG signal 0.75) at 128 nits and so 0.66 stop
under graphics white (203 nits). The HDR grade now lifts the graded picture by `hdr.DIFFUSE_LIFT` after the look, so diffuse white is 203
nits, the look sees the same values as in the SDR master, and the film QA expects the deliberate offset.
"""
import math

import numpy as np
import pytest

from src.qa import hdr as qhdr
from src.qa.timeline import Timeline
from src.render import color, hdr, working as W
from tests.qa_fixtures import mk_shot


def _nits(sig):
    return float(np.atleast_2d(hdr.hlg_to_display(np.asarray(sig, dtype=np.float64)))[0] @ W.LUMA_2020 * hdr.PEAK_NITS)


def _lattice_at_hlg(level, rgb=None):
    """The HDR lattice's output for an HLG camera signal (neutral at `level`, or the given RGB)."""
    sig = np.array([[level] * 3]) if rgb is None else np.asarray(rgb, dtype=np.float64)[None]
    return hdr.lattice(W.encode(W.hlg_to_working(sig)))


def test_hlg_diffuse_white_lands_at_203_nits_through_the_whole_grade():
    nits = _nits(_lattice_at_hlg(0.75))
    assert abs(nits - hdr.GRAPHICS_WHITE_NITS) / hdr.GRAPHICS_WHITE_NITS < 0.01, nits


def test_video_diffuse_white_equals_graphics_white_not_two_thirds_of_a_stop_under():
    video = _nits(_lattice_at_hlg(0.75))
    graphics = _nits(hdr.graphics(np.array([1.0, 1.0, 1.0])))
    assert abs(math.log2(graphics / video)) < 0.02, (video, graphics)
    # the SDR master's exposure, which this replaced: video 128 nits, graphics 0.66 stop above it
    sdr_exposure = video / hdr.DIFFUSE_LIFT
    assert 120 < sdr_exposure < 135 and math.log2(graphics / sdr_exposure) > 0.6


def test_the_lift_is_a_constant_factor_on_the_sdr_grade_below_the_knee():
    """Same look, same hue: below the knee the HDR light is the SDR master's light times one factor, for neutrals and for colours."""
    rng = np.random.default_rng(11)
    w = rng.random((3000, 3)) * 0.30
    e = W.encode(w)
    sdr = color.lattice_transform(e)                                           # the SDR master's gamma 2.2 picture
    sdr_light = (sdr ** 2.2) @ W.M_709_TO_2020.T                                # BT.2020 light, SDR white = 1
    hdr_light = hdr.hlg_to_display(hdr.lattice(e)) / hdr.SDR_WHITE_REL          # BT.2020 light, 203 nits = 1
    ratio = hdr_light / np.maximum(sdr_light, 1e-6)
    sel = sdr_light.min(axis=1) > 0.01
    assert np.allclose(ratio[sel], hdr.DIFFUSE_LIFT, rtol=0.02), (ratio[sel].min(), ratio[sel].max())


def test_the_lifted_grade_is_monotone_and_ends_at_the_1000_nit_peak():
    sig = np.linspace(0.0, 1.0, 400)
    out = hdr.lattice(W.encode(W.hlg_to_working(sig[:, None] * np.ones(3))))
    nits = hdr.hlg_to_display(out) @ W.LUMA_2020 * hdr.PEAK_NITS
    assert (np.diff(nits) > 0).all(), "strictly increasing"
    assert nits.max() <= hdr.PEAK_NITS
    assert 600 < nits[-1], "the camera's peak keeps a long shoulder, well above the 203 nit diffuse white"
    bright = np.array([[8.0, 8.0, 8.0]])                                           # far above any source: the shoulder's asymptote
    top = hdr.hlg_to_display(hdr.lattice(W.encode(bright)))[0] @ W.LUMA_2020 * hdr.PEAK_NITS
    assert top <= hdr.PEAK_NITS + 1e-6 and top > 900


def test_the_lift_enters_the_fingerprint():
    saved = hdr.DIFFUSE_LIFT
    hdr.fingerprint.cache_clear()
    before = hdr.fingerprint()
    try:
        hdr.DIFFUSE_LIFT = 1.4
        hdr.fingerprint.cache_clear()
        assert hdr.fingerprint() != before
    finally:
        hdr.DIFFUSE_LIFT = saved
        hdr.fingerprint.cache_clear()


# ------------------------------------------------------------------ the QA expects the offset

def _qa_pair(monkeypatch, hdr_scale, n=4):
    """A fake SDR master and HDR master: SDR frames of flat grey at light 0.15 to 0.3, HDR frames that carry `hdr_scale` times that light."""
    levels = np.linspace(0.15, 0.30, n)
    sdr = [np.full((8, 8, 3), l ** (1 / 2.2)) for l in levels]
    hdr_frames = []
    for l in levels:
        d = np.full(3, l * hdr_scale * hdr.SDR_WHITE_REL)
        hdr_frames.append(np.full((8, 8, 3), float(hdr.display_to_hlg(d)[0])))
    calls = {"i": 0}

    def fake_frames(master, times, d, prefix):
        return sdr if prefix == "a" else hdr_frames

    monkeypatch.setattr(qhdr, "_frames", fake_frames)
    shots = [mk_shot(i, i * 5.0, 5.0) for i in range(n)]
    return Timeline(100.0, shots, [], [], [], [], {})


def test_the_matches_sdr_check_expects_the_exposure_offset(monkeypatch, tmp_path):
    assert abs(qhdr.expected_offset_stops() - math.log2(hdr.DIFFUSE_LIFT)) < 1e-12 and 0.6 < qhdr.expected_offset_stops() < 0.7
    tl = _qa_pair(monkeypatch, hdr.DIFFUSE_LIFT)
    ok = qhdr.check_matches_sdr(tmp_path / "s.mp4", tmp_path / "h.mp4", tl, tmp_path)
    assert ok.status == "PASS", ok.detail
    assert abs(ok.data["median_stops"]) < 0.02 and abs(ok.data["offset_stops"] - qhdr.expected_offset_stops()) < 1e-12


def test_a_master_without_the_offset_fails_it_by_design_of_the_new_level(monkeypatch, tmp_path):
    """An HDR master at the SDR master's exposure (offset zero) is now the departure the check reports."""
    tl = _qa_pair(monkeypatch, 1.0)
    bad = qhdr.check_matches_sdr(tmp_path / "s.mp4", tmp_path / "h.mp4", tl, tmp_path)
    assert bad.status == "FAIL", bad.detail
    assert bad.data["median_stops"] < -0.5


def test_a_shot_off_the_lift_by_a_quarter_stop_warns(monkeypatch, tmp_path):
    tl = _qa_pair(monkeypatch, hdr.DIFFUSE_LIFT * 2 ** 0.3)
    w = qhdr.check_matches_sdr(tmp_path / "s.mp4", tmp_path / "h.mp4", tl, tmp_path)
    assert w.status == "WARN", (w.status, w.detail)
