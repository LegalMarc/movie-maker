"""Title rendering: size, real alpha, auto-shrink, overlay filter shape."""
import numpy as np
import pytest
from PIL import Image

from src.render import titles as T


def load(p):
    return Image.open(p)


def test_lower_third_size_alpha_and_safe_area(tmp_path):
    p = T.render_lower_third("CHAPTER IV", "Pico do Facho", "Beacon Hill · Água de Pena Massif", tmp_path / "a.png")
    im = load(p)
    assert im.size == (1920, 1080) and im.mode == "RGBA"
    a = np.array(im)[..., 3]
    assert a[:200].max() == 0  # top of frame untouched
    assert a.max() == 255 and (a == 0).mean() > 0.5  # bright text, mostly transparent
    ys, xs = np.where(a > 200)
    assert xs.min() >= 96 - 4 and ys.max() <= 1080 - 54  # inside title safe area


def test_scrim_is_soft_not_a_box(tmp_path):
    im = np.array(load(T.render_lower_third("CHAPTER I", "Sete Verdades", None, tmp_path / "b.png")))
    a = im[..., 3]
    assert 0 < a[900, 300] < 255 or a[900:1000, 80:700].max() > 0
    assert a[0, 0] == 0
    # darkest scrim pixels are black, never opaque
    dark = (im[..., :3].sum(-1) == 0) & (a > 0)
    assert dark.any() and a[dark].max() < 255


def test_long_title_never_overflows(tmp_path):
    for title in ["Plantações de Chá Boaventura", "Quinta Velha Thermal Gardens",
                  "An Extraordinarily Long Chapter Title That Should Shrink To Fit"]:
        p = T.render_lower_third("CHAPTER VII", title, "Machico · Iron-Rich Waters", tmp_path / "c.png")
        a = np.array(load(p))[..., 3]
        ys, xs = np.where(a > 200)
        assert xs.max() <= 1920 * 0.95  # right title-safe edge


def test_auto_shrink():
    big = T.fit_font_size("Quinta Velha Thermal Gardens", T.DIDOT, 64, 10_000)
    small = T.fit_font_size("Quinta Velha Thermal Gardens", T.DIDOT, 64, 500)
    assert big == 64 and small < 64
    assert T.text_width("Quinta Velha Thermal Gardens", T.DIDOT, small) <= 500 or small == 34


def test_title_card_variants(tmp_path):
    t = load(T.render_title_card(out_path=tmp_path / "t.png"))
    k = load(T.render_title_card(out_path=tmp_path / "tb.png", background="black"))
    assert t.size == k.size == (1920, 1080)
    assert np.array(t)[..., 3].min() == 0
    assert np.array(k)[..., 3].min() == 255 and np.array(k)[0, 0, :3].sum() == 0
    # N1: the scrim behind the card must not visibly darken the footage (corner alpha stays low)
    a = np.array(t)[..., 3]
    assert a[300:340, 100:140].max() <= 0.30 * 255


def test_end_card(tmp_path):
    im = load(T.render_end_card(out_path=tmp_path / "e.png"))
    assert im.size == (1920, 1080) and np.array(im)[..., 3].max() == 255


def test_overlay_filter_shape():
    f = T.lower_third_overlay_filter("v0", "1:v", 12.0, out_label="v1")
    assert "format=rgba,fade=t=in:st=0:d=0.800:alpha=1,fade=t=out:st=4.300:d=0.800:alpha=1" in f
    assert "setpts=PTS+12.000/TB" in f
    assert "[v0][ov]overlay" in f and f.endswith("[v1]")
    assert "between(t,12.000,17.100)" in f
    nodrift = T.lower_third_overlay_filter("v0", "1:v", 0.0, drift_px=0)
    assert "y=0:" in nodrift


def test_overlay_input_args():
    a = T.overlay_input_args("x.png")
    assert a[:2] == ["-loop", "1"] and "5.100" in a and a[-1] == "x.png"


def test_kicker_separator_gaps_are_even():
    # N2: a letterspaced kicker with a middle dot is drawn as parts with equal gaps either side
    w = T._sub_width("VICENTE · MADEIRA", T.GILL_REGULAR, 20, 0.30)
    parts = T._sub_parts("VICENTE · MADEIRA")
    solo = sum(T.text_width(p, T.GILL_REGULAR, 20, 0.30) for p in parts)
    assert abs((w - solo) - (2 * T.SEP_GAP_EM * 20 + 20 * 0.12)) < 1e-6


def test_typography_tokens_are_the_single_source():
    from src.render import typography as TY
    assert (T.W, T.H, T.SS) == (TY.W, TY.H, TY.SS)
    assert TY.MARGIN_X == 96 and TY.MARGIN_BOTTOM == 118 and TY.MAX_TITLE_W == int(1920 * 0.6)
    assert (TY.TITLE_SIZE, TY.KICKER_SIZE, TY.SUBTITLE_SIZE) == (64, 20, 28)
    assert TY.DIDOT[0].name == "Didot.ttc" and TY.GILL_LIGHT[0].name == "GillSans.ttc"
    assert len(TY.fingerprint()) == 8


def test_lower_third_uses_token_sizes(tmp_path):
    # the default sizes are the tokens (a caller overriding them still works)
    import inspect
    sig = inspect.signature(T.render_lower_third)
    from src.render import typography as TY
    assert sig.parameters["title_size"].default == TY.TITLE_SIZE
    assert sig.parameters["kicker_size"].default == TY.KICKER_SIZE
    assert sig.parameters["subtitle_size"].default == TY.SUBTITLE_SIZE
