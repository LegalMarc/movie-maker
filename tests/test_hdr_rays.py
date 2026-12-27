"""O2 easing at SDR white on coloured rays: the grade's luminance slope is continuous across 1 for neutral, orange, skin, sky and green, not only for a
neutral ramp. The slope the easing matches is the luminance one (BT.709 weights, the look's domain), not the largest channel's, which steps on a
saturated ray whose channels clip at different points."""
import numpy as np
import pytest

from src.render import color, hdr, working as W

RAYS = {"neutral": (1.0, 1.0, 1.0), "orange": (1.0, 0.55, 0.2), "skin": (1.0, 0.75, 0.6), "sky": (0.5, 0.7, 1.0), "green": (0.3, 1.0, 0.35)}


_OLD_EPS = 0.02      # the step the first versions measured the slope with (kept so the tests can still build them)


def _plain(fn, v):
    v = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    m = np.maximum(v.max(axis=-1, keepdims=True), 1.0)
    return fn(v / m) * m


def _max_channel(fn, v):
    """The first version of the easing: ``a`` from the slope of the largest channel."""
    v = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    m = np.maximum(v.max(axis=-1, keepdims=True), 1.0)
    base, lo = fn(v / m), fn(v / m * (1.0 - _OLD_EPS))
    a = np.clip(1.0 - (base.max(axis=-1, keepdims=True) - lo.max(axis=-1, keepdims=True)) / _OLD_EPS, 0.0, 1.0)
    t = np.clip((m - 1.0) / hdr.EXT_RAMP, 0.0, 1.0)
    return base * (m - a * (m - 1.0) * (1.0 - t) ** 2)


def _ray(ext, c, lo, hi, n):
    m = np.linspace(lo, hi, n)
    v = m[:, None] * np.array(c)[None, :]
    return v @ W.LUMA_709, ext(color.atlantic_look, v) @ W.LUMA_709


def _slope(ext, c, lo, hi):
    yin, yout = _ray(ext, c, lo, hi, 40)
    return np.polyfit(np.log(yin), np.log(yout), 1)[0]


@pytest.mark.parametrize("name", list(RAYS))
def test_the_luminance_slope_is_continuous_across_sdr_white_on_every_ray(name):
    c = RAYS[name]
    left, right = _slope(hdr.extended, c, 0.97, 0.998), _slope(hdr.extended, c, 1.002, 1.03)
    assert abs(right - left) < 0.15, (name, left, right)
    m = np.arange(1.0, 1.25, 0.004)
    v = m[:, None] * np.array(c)[None, :]
    out = hdr.extended(color.atlantic_look, v)
    steps = np.diff(np.log(out @ W.LUMA_709)) / np.diff(np.log(v @ W.LUMA_709))
    assert np.abs(np.diff(steps)).max() < 0.06, "the slope changes gradually over the ramp"
    assert (np.diff(out @ W.LUMA_709) > 0).all(), "monotone"
    # no brightness is lost above the ramp: the plain extension from 1.17 up
    top = np.array(c)[None, :] * np.array([[1.3], [1.6], [2.0]])
    assert np.allclose(hdr.extended(color.atlantic_look, top), _plain(color.atlantic_look, top), rtol=1e-9)


def test_the_first_version_stepped_on_saturated_rays_and_the_plain_extension_everywhere():
    jumps = {n: {k: abs(_slope(e, RAYS[n], 1.002, 1.03) - _slope(e, RAYS[n], 0.97, 0.998)) for k, e in (("plain", _plain), ("max", _max_channel), ("new", hdr.extended))}
             for n in RAYS}
    assert jumps["orange"]["max"] > 0.2 and jumps["skin"]["max"] > 0.3, jumps
    assert all(jumps[n]["new"] < 0.15 for n in RAYS) and jumps["sky"]["plain"] > 0.3 and jumps["orange"]["plain"] > 0.3


def test_hue_and_the_sdr_range_are_kept_by_the_luminance_easing():
    f = color.atlantic_look
    v = np.random.default_rng(6).random((500, 3))
    assert np.allclose(hdr.extended(f, v), f(v))
    for c in RAYS.values():
        for m in (1.05, 1.1, 1.3):
            out = hdr.extended(f, np.array([c]) * m)[0]
            ref = f(np.array(c))
            assert np.allclose(out / out.max(), ref / ref.max(), atol=1e-9), "the ease is one scalar on the graded colour: hue and saturation stay the grade's"
