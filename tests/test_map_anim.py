"""Map scenes: shared typography, beacon easing, label placement, safe areas, cache key, clip output."""
import math
import subprocess

import numpy as np
import pytest
from PIL import Image

from src.core.models import MapSceneSpec
from src.geo import map_anim as MA
from src.geo.map_anim import MapAnimator
from src.render import titles
from src.render import typography as TY

W, H = 1920, 1080
SPEC = MapSceneSpec(scene_id="m1", title="Transit to Sete Verdades", from_lat=32.74, from_lon=-16.67,
                    to_lat=32.84, to_lon=-16.76, duration_sec=0.4, pin_label="Sete Verdades")


class _Settings:
    hud_text = "MADEIRA EXPEDITION ARCHIPELAGO • SÃO VICENTE"
    ground = None
    flight = None


def _route(n=40):
    return [(int(900 + 8 * i), int(700 - 9 * i + 25 * math.sin(i / 4))) for i in range(n)]


@pytest.fixture
def animator(tmp_path):
    return MapAnimator(tmp_path, W, H, 30, settings=_Settings())


@pytest.fixture
def basemap():
    return Image.new("RGB", (W, H), (20, 40, 60))


# ---- typography tokens: the map is sized from the lower-third scale
def test_map_type_scale_matches_lower_third():
    assert TY.MAP_TITLE_SIZE == TY.TITLE_SIZE and TY.MAP_KICKER_SIZE == TY.KICKER_SIZE
    assert TY.MAP_SUBTITLE_SIZE == TY.SUBTITLE_SIZE
    # hierarchy: title > subtitle ~ pin label > coordinates ~ kicker, and nothing is tiny at 1080p
    assert TY.MAP_TITLE_SIZE > TY.MAP_PIN_LABEL_SIZE >= TY.MAP_SUBTITLE_SIZE > TY.MAP_COORD_SIZE >= TY.MAP_KICKER_SIZE
    assert min(TY.MAP_KICKER_SIZE, TY.MAP_COORD_SIZE) >= 20
    assert TY.MARGIN_X == int(W * 0.05)


def test_titles_use_the_shared_tokens(tmp_path):
    assert titles.DIDOT is TY.DIDOT and titles.OFF_WHITE is TY.OFF_WHITE and titles.MARGIN_X == TY.MARGIN_X
    assert titles.text_width("Sete", TY.DIDOT, 64) == TY.text_width("Sete", TY.DIDOT, 64)


def test_lower_third_image_matches_png(tmp_path):
    png = titles.render_lower_third("BY ROAD", "Transit", "Sub", tmp_path / "a.png")
    img = titles.lower_third_image("BY ROAD", "Transit", "Sub")
    assert np.array_equal(np.array(Image.open(png)), np.array(img))


# ---- coordinates, easing, arc length
def test_format_coords_hemispheres():
    assert MapAnimator.format_coords(32.7412, -16.6756) == "32.7412° N · 16.6756° W"
    assert MapAnimator.format_coords(-12.5, 130.25) == "12.5000° S · 130.2500° E"


def test_beacon_progress_is_a_gentle_glide():
    n = 300
    xs = [MapAnimator.beacon_progress(i / n) for i in range(n + 1)]
    assert xs[0] == 0.0 and xs[-1] == 1.0
    assert abs(MapAnimator.beacon_progress(MA.ARRIVE_AT) - 1.0) < 1e-9     # arrives, then holds
    assert all(b >= a - 1e-12 for a, b in zip(xs, xs[1:]))
    v = [(b - a) * n for a, b in zip(xs, xs[1:])]
    assert v[0] < 0.05 and max(v) < 1.6 / MA.ARRIVE_AT                      # soft start, no lurch


def test_beacon_moves_by_arc_length_not_vertex_count():
    # dense vertices in the first half, sparse in the second: equal distance steps stay equal
    route = [(float(x), 0.0) for x in range(0, 100, 1)] + [(float(x), 0.0) for x in range(100, 1000, 100)]
    cum = MapAnimator.arc_lengths(route)
    pts, head = MapAnimator.point_at(route, cum, 0.5 * cum[-1])
    assert abs(head[0] - 0.5 * cum[-1]) < 1e-6 and head[1] == 0.0
    pts, head = MapAnimator.point_at(route, cum, 10 ** 9)
    assert head == (900.0, 0.0) and pts[-1] == head
    pts, head = MapAnimator.point_at(route, cum, 0.0)
    assert head == (0.0, 0.0)


# ---- label placement
def test_pin_label_stays_in_safe_area_and_off_the_title_block():
    block = (96, 800, 800, 970)
    for pin in [(1850, 600), (100, 100), (300, 880), (960, 540), (1000, 1000)]:
        x, y = MapAnimator.place_pin_label(pin, (300, 40), avoid=block)
        assert TY.MARGIN_X <= x and x + 300 <= W - TY.MARGIN_X
        assert y >= TY.MARGIN_TOP and y + 40 <= H - TY.MARGIN_BOTTOM + 40
        assert x + 300 < block[0] or x > block[2] or y + 40 < block[1] or y > block[3]


def test_pin_label_prefers_right_then_left_of_the_pin():
    assert MapAnimator.place_pin_label((600, 300), (300, 40))[0] > 600
    assert MapAnimator.place_pin_label((1700, 300), (300, 40))[0] + 300 < 1700


# ---- scene layers and frames (synthetic basemap, no network)
def test_scene_layers_inside_safe_area(animator, basemap):
    route = _route()
    L = animator._layers_for(SPEC, route, False)
    bx, by = L.block[1]
    assert bx >= 0 and L.text_box[0] >= TY.MARGIN_X - 4 and L.text_box[3] <= H - 54
    # coordinates readout right-aligned to the safe margin
    cx, cy = L.coord_xy
    right = cx + L.coords.width - animator.LABEL_PAD
    assert right <= W - TY.MARGIN_X + 1
    lx, ly = L.label_xy
    assert lx + animator.LABEL_PAD >= TY.MARGIN_X - 1


def test_frame_has_title_pin_label_and_fades(animator, basemap):
    route = _route()
    f0 = np.array(animator._render_frame(SPEC, basemap, route, 0.0, False)).astype(int)
    f_mid = np.array(animator._render_frame(SPEC, basemap, route, 0.30, False)).astype(int)
    f_end = np.array(animator._render_frame(SPEC, basemap, route, 1.0, False)).astype(int)
    base = np.array(basemap).astype(int)
    L = animator._layers_for(SPEC, route, False)
    x0, y0, x1, y1 = L.text_box
    title_zone = lambda f: np.abs(f[y0:y1, x0:x1] - base[y0:y1, x0:x1]).sum()
    assert title_zone(f0) < title_zone(f_mid) <= title_zone(f_end)          # title block fades in
    # destination label and coordinates only appear with the pin
    lx, ly = map(int, L.label_xy)
    lab = lambda f: np.abs(f[ly:ly + 60, lx + 44:lx + 300] - base[ly:ly + 60, lx + 44:lx + 300]).sum()
    assert lab(f_end) > 5 * max(lab(f0), 1)
    assert f_end.shape == (H, W, 3)
    # nothing is painted in the outer 3% ring except the (very soft) bottom scrim
    ring = np.abs(f_end[: int(H * 0.03)] - base[: int(H * 0.03)]).sum()
    assert ring == 0


def test_route_core_weight_is_heavier_than_v5():
    assert MA.ROUTE_CORE_W >= 6 and MA.ROUTE_GLOW_W >= 2 * MA.ROUTE_CORE_W


def test_fingerprint_tracks_typography(monkeypatch):
    a = MapAnimator.scene_fingerprint(SPEC, "x", (11, (1, 2, 3, 4), False), W, H, 30)
    monkeypatch.setattr(TY, "fingerprint", lambda: "changed!")
    b = MapAnimator.scene_fingerprint(SPEC, "x", (11, (1, 2, 3, 4), False), W, H, 30)
    assert a != b


@pytest.mark.parametrize("size", [(1920, 1080), (3840, 2160)])
def test_pins_and_routes_follow_the_cropped_basemap(tmp_path, size):
    """Tiles that are 2:1 are scaled to cover a 16:9 canvas and cropped left and right; a point is placed on the scaled picture,
    so a coordinate on the visible edge is at 0 and one on the stitched edge is off canvas (it used to land inside)."""
    a = MapAnimator(tmp_path, *size, 30, settings=_Settings())
    w, h = size
    fit = a._fit_geometry(1536, 768)
    assert fit == (round(w * 2160 / 1920), h, -round(w * 120 / 1920), 0)        # 2160 x 1080 at 1080p: 120 px cropped each side
    bounds = {"top_lat": 33.0, "bottom_lat": 32.5, "left_lon": -17.0, "right_lon": -16.0, "fit": fit}
    mid_lat = math.degrees(math.atan(math.sinh((math.asinh(math.tan(math.radians(33.0))) + math.asinh(math.tan(math.radians(32.5)))) / 2)))
    cx = a._project_to_canvas(mid_lat, -16.5, bounds)
    assert abs(cx[0] - w / 2) <= 2 and abs(cx[1] - h / 2) <= 2                  # the centre of the tiles is the centre of the canvas
    left_visible = -17.0 + (1.0 * (fit[0] - w) / 2 / fit[0])                    # longitude at the canvas' left edge
    assert abs(a._project_to_canvas(mid_lat, left_visible, bounds)[0]) <= 2
    assert a._project_to_canvas(mid_lat, -17.0, bounds)[0] < -0.05 * w          # the stitched edge is cropped away
    plain = a._project_to_canvas(mid_lat, -17.0, {k: v for k, v in bounds.items() if k != "fit"})
    assert plain[0] == 0                                                        # bounds without a fit keep the old full-canvas meaning


def test_render_map_scene_clip(animator, basemap, monkeypatch):
    route = _route()
    bounds = {"top_lat": 33.0, "bottom_lat": 32.5, "left_lon": -17.0, "right_lon": -16.4}
    monkeypatch.setattr(animator, "_get_basemap", lambda z, b: (basemap, bounds))
    monkeypatch.setattr(animator, "_get_osrm_route", lambda *a: [(-16.7 + i * 0.001, 32.7 + i * 0.002) for i in range(40)])
    out = animator.render_map_scene(SPEC)
    assert out.exists() and not list(out.parent.glob("*.part.mp4"))
    probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height,pix_fmt,nb_read_frames,color_space", "-of", "csv=p=0", str(out)],
                           capture_output=True, text=True).stdout.strip()
    assert probe.startswith("1920,1080,yuv420p") and "bt709" in probe and "12" in probe
    assert animator.render_map_scene(SPEC) == out                              # cached
