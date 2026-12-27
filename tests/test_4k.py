"""O3, 4K output: artwork drawn natively at 3840x2160, cache keys that keep 1080p and 4K apart, the intermediate profile by
frame size, Ken Burns source size for stills, the animated map at 4K on cached tiles (no network), the film QA's title-safe
check scaled, and the youtube-4k delivery preset on a short synthetic 4K master."""
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.core.models import Chapter, MapSceneSpec, MediaType, NarrativeStoryboard, TimelineClip
from src.geo import map_anim as MA
from src.geo.map_anim import MapAnimator
from src.qa import visual as qv
from src.qa.results import Status
from src.render import delivery as D
from src.render import framing, joins
from src.render import intermediate as I
from src.render import titles
from src.render import typography as TY
from src.render.assembler import VideoAssembler, final_maxrate_kbps, still_max_side

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg not installed")

UHD = (3840, 2160)
FHD = (1920, 1080)


@pytest.fixture(autouse=True)
def software_proxy_codec(monkeypatch):
    """Software ProRes, proxy profile, so a 4K intermediate in a test is small and any machine can make it."""
    monkeypatch.setenv("MOVIE_MAKER_INTERMEDIATE", "prores_ks")
    monkeypatch.setenv("MOVIE_MAKER_PRORES_PROFILE", "proxy")
    I.select.cache_clear()
    yield
    I.select.cache_clear()


def asm(tmp_path, size, name="c"):
    return VideoAssembler(tmp_path / f"cache_{name}", tmp_path / f"out_{name}", width=size[0], height=size[1], jobs=2)


def probe_video(path: Path) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height,pix_fmt,bit_rate,nb_frames",
                        "-of", "json", str(path)], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)["streams"][0]


# ------------------------------------------------------------------ the scale and the artwork

def test_art_scale_is_one_up_to_1080p_and_follows_the_height_above():
    assert TY.art_scale(540) == 1.0 and TY.art_scale(1080) == 1.0
    assert TY.art_scale(2160) == 2.0 and TY.art_scale(1440) == pytest.approx(4 / 3)
    assert TY.art_size(1.0) == FHD and TY.art_size(2.0) == UHD
    assert TY.supersample(1.0) == TY.SS and TY.supersample(2.0) == 1   # a 4K canvas already has 2x the pixels per 1x unit


def test_artwork_sizes_follow_the_scale(tmp_path):
    for scale, size in ((1.0, FHD), (2.0, UHD)):
        lt = titles.render_lower_third("CHAPTER IV", "Pico do Facho", "Beacon Hill · Água de Pena Massif", tmp_path / f"lt{scale}.png", scale=scale)
        card = titles.render_title_card("A MEMOIR", "Forty", "São Vicente · May 2025", tmp_path / f"t{scale}.png", background="black", scale=scale)
        end = titles.render_end_card("Thank you", ["For every frame"], tmp_path / f"e{scale}.png", kicker="FOR ELIN", background="black", scale=scale)
        assert Image.open(lt).size == size and Image.open(card).size == size and Image.open(end).size == size
        assert Image.open(lt).mode == "RGBA"
    assert titles.lower_third_image("BY ROAD", "Porto Moniz", "Harbour", scale=2.0).size == UHD


def _alpha(path):
    return np.asarray(Image.open(path).convert("RGBA"))[..., 3].astype(float)


def test_4k_artwork_is_the_1080p_layout_at_twice_the_size(tmp_path):
    a1 = titles.render_lower_third("CHAPTER IV", "Pico do Facho", "Beacon Hill · Água de Pena Massif", tmp_path / "a1.png")
    a2 = titles.render_lower_third("CHAPTER IV", "Pico do Facho", "Beacon Hill · Água de Pena Massif", tmp_path / "a2.png", scale=2.0)
    b1, b2 = qv.text_bbox_png(a1), qv.text_bbox_png(a2)
    assert all(abs(2 * p - q) <= 4 for p, q in zip(b1, b2)), (b1, b2)   # same layout, doubled (a few pixels of glyph rounding)
    down = np.asarray(Image.open(a2).convert("RGBA").resize(FHD, Image.LANCZOS))[..., 3].astype(float)
    assert np.abs(down - _alpha(a1)).mean() < 2.0                       # and the same picture once brought down


def test_4k_glyph_edges_are_native_not_an_upscaled_1080p_png(tmp_path):
    native = titles.render_title_card(None, "Forty", None, tmp_path / "n.png", background="black", scale=2.0)
    small = titles.render_title_card(None, "Forty", None, tmp_path / "s.png", background="black")
    up = Image.open(small).convert("L").resize(UHD, Image.BICUBIC)

    def steepest_edge(im):
        a = np.asarray(im.convert("L"), dtype=float)
        return np.abs(np.diff(a, axis=1)).max(axis=1).mean()       # mean over rows of the steepest horizontal step

    n_peak, u_peak = steepest_edge(Image.open(native)), steepest_edge(up)
    assert n_peak > 1.6 * u_peak, (n_peak, u_peak)                  # an upscaled edge is spread over twice the pixels


def test_cards_and_lower_thirds_sit_inside_the_4k_title_safe_area(tmp_path):
    area = qv.SafeArea(*UHD)
    assert area.rect == (192.0, 108.0, 3648.0, 2052.0)
    long_title = "An Extraordinarily Long Chapter Title That Should Shrink To Fit"
    pngs = [titles.render_title_card("A MEMOIR IN NINE CHAPTERS", "Forty", "Madeira, Portugal · May 2025", tmp_path / "t.png", background="black", scale=2.0),
            titles.render_end_card("Thank you for every frame", ["Photographs by Jon & Elin · São Vicente · May 2025"], tmp_path / "e.png",
                                   kicker="FOR ELIN", background="black", scale=2.0),
            titles.render_lower_third("CHAPTER VII", long_title, "Machico · Iron-Rich Waters", tmp_path / "l.png", scale=2.0)]
    items = [(p.stem, tuple(map(float, qv.text_bbox_png(p))), qv.PNG_TOL_PX * 2, 0.0) for p in pngs]
    res = qv.check_safe_text(items, area)
    assert res.status is Status.PASS, res
    # the lower-third block is anchored where the 1080p one is, doubled
    x0, y0, x1, y1 = items[2][1]
    assert x0 == pytest.approx(2 * TY.MARGIN_X, abs=4) and y1 <= 2 * (TY.H - TY.MARGIN_BOTTOM) + 8
    # a 1080p drawing laid on the 4K area would be the old, wrong check: it passes trivially, so the scaled drawing must differ
    small = titles.render_lower_third("CHAPTER VII", long_title, "Machico · Iron-Rich Waters", tmp_path / "ls.png")
    assert qv.text_bbox_png(small)[2] < items[2][1][2] / 1.5


def _storyboard(size):
    clip = TimelineClip(clip_id="c1", asset_id="a1", source_path="/nope/1.jpg", media_type=MediaType.PHOTO, duration_sec=4.0)
    chap = Chapter(chapter_id="ch1", title="One", location_name="x", clips=[clip], card_kicker="CHAPTER I", card_title="Pico do Facho",
                   card_subtitle="Beacon Hill · Água de Pena Massif")
    return NarrativeStoryboard(title="t", theme="x", user_prompt="", width=size[0], height=size[1], chapters=[chap],
                               opening_card={"kicker": "A MEMOIR", "title": "Forty", "subtitle": "São Vicente · May 2025"},
                               end_card={"title": "Thank you", "subtitle": "For every frame", "kicker": "FOR ELIN"})


def test_film_qa_title_safe_check_runs_at_the_film_size(tmp_path):
    from src.qa import film_qa
    from src.qa.timeline import Shot, Span, Timeline

    def run(size):
        sb = _storyboard(size)
        shot = Shot(clip_id="c1", asset_id="a1", source_path="/nope/1.jpg", media_type="photo", section="chapter", chapter_id="ch1", start=5.0,
                    end=9.0, mid=7.0, source_in=0.0, source_out=4.0, speed=1.0, motion="static", dialogue_feature=False, is_breathing=False, index=0)
        tl = Timeline(14.0, [shot], [Span("title", 0.0, 4.5), Span("end", 9.0, 14.0)], [], [], [], {})
        work = tmp_path / f"w{size[0]}"
        res = film_qa.safe_area_check(tmp_path / "none.mp4", sb, tl, work)
        return res, sorted(p.name for p in (work / "safe").iterdir())

    for size in (FHD, UHD):
        res, names = run(size)
        assert res.status is Status.PASS, res
        assert names == ["end.png", "lt_ch1.png", "title.png"]
        assert all(Image.open(tmp_path / f"w{size[0]}" / "safe" / n).size == size for n in names)


# ------------------------------------------------------------------ keys: 1080p and 4K caches coexist

def test_cards_lower_thirds_and_scale_steps_key_on_the_frame_size(tmp_path):
    a, b = asm(tmp_path, FHD, "a"), asm(tmp_path, UHD, "b")
    card = {"kicker": "K", "title": "T", "subtitle": "S"}
    assert a.card_path("title", card, 4.5).name != b.card_path("title", card, 4.5).name
    assert a.art_scale == 1.0 and b.art_scale == 2.0
    assert a._scale_artwork() == "" and b._scale_artwork() == ""          # 4K artwork is drawn at 4K: nothing to scale
    small = asm(tmp_path, (960, 540), "s")
    assert small._scale_artwork() == "scale=960:540:flags=lanczos,"        # the preview still scales the 1080p drawing down
    sb_a, sb_b = _storyboard(FHD), _storyboard(UHD)
    la = a._lower_thirds(sb_a, {"clip:c1": 5.0})
    lb = b._lower_thirds(sb_b, {"clip:c1": 5.0})
    assert Path(la[0][0]).name != Path(lb[0][0]).name
    assert Image.open(la[0][0]).size == FHD and Image.open(lb[0][0]).size == UHD
    assert a._lower_third_clip(la[0][0]).name != b._lower_third_clip(lb[0][0]).name


def test_group_keys_and_map_paths_differ_between_1080p_and_4k(tmp_path):
    from src.render.transitions import Segment, Transition
    segs = tuple(Segment(Path(f"/x/s{i}.mov"), 2.0, "clip", "ch") for i in range(3))
    trans = (Transition("cut", 0), Transition("cut", 0))
    g = joins.Group(0, 3, 0, 180, segs, trans, (), 0.0, 0.0)
    k1 = joins.group_key(g, size=FHD, render_version=4, finishing="f", codec_id="c")
    k2 = joins.group_key(g, size=UHD, render_version=4, finishing="f", codec_id="c")
    assert k1 != k2
    spec = MapSceneSpec(scene_id="m1", title="Transit", from_lat=32.74, from_lon=-16.67, to_lat=32.84, to_lon=-16.76, duration_sec=1.0, pin_label="Sete Verdades")
    p1 = MapAnimator(tmp_path, *FHD, 30).scene_path(spec)
    p2 = MapAnimator(tmp_path, *UHD, 30).scene_path(spec)
    assert p1 != p2


def make_source(path, size="320x180", seconds=3):
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=s={size}:r=30", "-t", str(seconds),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


@needs_ffmpeg
def test_shot_and_mezzanine_keys_differ_and_each_size_has_its_own_files(tmp_path):
    src = make_source(tmp_path / "v.mp4")
    still = tmp_path / "s.jpg"
    Image.new("RGB", (640, 360), (90, 120, 150)).save(still)
    v = TimelineClip(clip_id="v", asset_id="a", source_path=str(src), media_type=MediaType.VIDEO, duration_sec=1.0, source_in_sec=0.5)
    s = TimelineClip(clip_id="s", asset_id="b", source_path=str(still), media_type=MediaType.PHOTO, duration_sec=1.0)
    a, b = asm(tmp_path, FHD, "a"), asm(tmp_path, UHD, "b")
    assert a.clip_key(v) != b.clip_key(v) and a.clip_key(s) != b.clip_key(s)
    fam_a, size_a, _, _ = a.mezz_plan(v)
    fam_b, size_b, _, _ = b.mezz_plan(v)
    assert fam_a != fam_b and size_a == FHD and size_b == UHD


# ------------------------------------------------------------------ intermediate profile by frame size

def test_the_intermediate_profile_follows_the_frame_height(monkeypatch):
    monkeypatch.delenv("MOVIE_MAKER_PRORES_PROFILE", raising=False)
    I.select.cache_clear()
    assert I.default_profile(1080) == "hq" and I.default_profile(540) == "hq" and I.default_profile(0) == "hq"
    assert I.default_profile(2160) == "standard"
    a, b = I.select(1080), I.select(2160)
    assert (a.profile, b.profile) == ("hq", "standard") and a.id != b.id and a.encoder == b.encoder
    assert I.codec_id(1080) == a.id and I.codec_id(2160) == b.id
    monkeypatch.setenv("MOVIE_MAKER_PRORES_PROFILE", "lt")      # the environment wins at every size
    assert I.select(2160).profile == "lt" and I.select(1080).profile == "lt"


def test_the_delivery_encode_ceiling_scales_with_the_pixels():
    assert final_maxrate_kbps(1920, 1080) == 14000 and final_maxrate_kbps(960, 540) == 14000
    assert final_maxrate_kbps(3840, 2160) == 56000


def test_the_full_mode_disk_estimate_scales_with_profile_and_pixels():
    assert I.estimate_cache_gib(450, *UHD, "standard") == pytest.approx(450 * 69e6 * 3 / 2 ** 30)
    assert I.estimate_cache_gib(450, *UHD, "hq") > I.estimate_cache_gib(450, *UHD, "standard") > I.estimate_cache_gib(450, *FHD, "hq")
    assert I.estimate_cache_gib(450, *FHD, "hq") == pytest.approx(I.estimate_cache_gib(450, *UHD, "hq") / 4)


def test_portrait_fill_blurs_at_the_1080p_working_size_whatever_the_frame():
    f1, f2, f3 = (framing.portrait_video_fill_filter(*s) for s in (FHD, UHD, (960, 540)))
    assert "scale=480:270:force_original_aspect_ratio=increase,crop=480:270" in f1 and "crop=480:270" in f2
    assert "crop=240:134" in f3 and "scale=3840:2160:flags=bicubic" in f2 and "scale=3840:2160:force_original_aspect_ratio=decrease" in f2


# ------------------------------------------------------------------ stills

def test_stills_are_graded_with_enough_source_pixels_for_a_4k_zoom():
    assert still_max_side(1920) == 3840 and still_max_side(960) == 3840     # 1080p and the preview: as before
    assert still_max_side(3840) == 5760                                   # 4K: 1.5 times the frame width
    # a crop at the solver's tightest zoom (1/1.22 of a full-width crop) still has more than the frame's 3840 pixels across
    assert 5760 / framing.MAX_ZOOM > 3840


def test_a_4k_still_shot_is_4k_and_has_real_detail(tmp_path, monkeypatch):
    yy, xx = np.mgrid[0:3000, 0:4500]
    detail = (128 + 100 * np.sin(2 * math.pi * xx / 5.0) * np.sin(2 * math.pi * yy / 700.0 + 1)).clip(0, 255).astype(np.uint8)   # 5 px stripes in a soft envelope
    img = Image.fromarray(np.stack([detail] * 3, axis=-1), "RGB")
    src = tmp_path / "detail.png"
    img.save(src)
    seen = {}
    from src.render import assembler as A
    real = A.color.grade_image

    def spy(im, max_side=None, **kw):
        seen.setdefault("max_side", []).append(max_side)
        return real(im, max_side=max_side, **kw)

    monkeypatch.setattr(A.color, "grade_image", spy)
    monkeypatch.setattr(A.framing, "analyze", lambda p: framing.FocalInfo())
    amp = {}
    for name, size in (("fhd", FHD), ("uhd", UHD)):
        a = asm(tmp_path, size, name)
        clip = TimelineClip(clip_id="k", asset_id="a", source_path=str(src), media_type=MediaType.PHOTO, duration_sec=0.4,
                            motion_effect="ken_burns_zoom_in")
        out = a.render_clip(clip)
        assert (probe_video(out)["width"], probe_video(out)["height"]) == size
        png = tmp_path / f"{name}.png"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out), "-vf", "select=eq(n\\,6),format=gray", "-frames:v", "1", str(png)], check=True)
        g = np.asarray(Image.open(png), dtype=float)
        h, w = g.shape
        band = g[h // 2 - 50:h // 2 + 50, w // 2 - 200:w // 2 + 200]
        amp[name] = (band - band.mean(axis=1, keepdims=True)).std()   # contrast of the fine stripes
    assert seen["max_side"] == [3840, 5760]
    assert amp["uhd"] > 1.4 * amp["fhd"], amp                               # the 4K frame resolves the fine stripes the 1080p frame averages away


# ------------------------------------------------------------------ the map at 3840x2160 on cached tiles

SPEC = MapSceneSpec(scene_id="m4", title="Transit to Sete Verdades", from_lat=32.74, from_lon=-16.67, to_lat=32.84, to_lon=-16.76,
                    duration_sec=0.4, pin_label="Sete Verdades")


class _Settings:
    hud_text = "MADEIRA EXPEDITION ARCHIPELAGO • SÃO VICENTE"
    ground = None
    flight = None


def _route(k, n=40):
    return [(int((900 + 8 * i) * k), int((700 - 9 * i + 25 * math.sin(i / 4)) * k)) for i in range(n)]


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*a, **kw):
        raise AssertionError("the map animator went to the network")
    monkeypatch.setattr(MA.httpx, "Client", refuse)


def _cache_basemap(animator, spec):
    """Write the stitched-tile PNG the animator looks for at its tile zoom, with a gradient so the picture has structure."""
    zoom, bbox = animator._region(spec, False)
    tz = animator.tile_zoom(zoom)
    n = 2 ** (tz - zoom)
    bx0, bx1, by0, by1 = animator.tiles_for_bbox(zoom, bbox)
    x0, x1, y0, y1 = bx0 * n, (bx1 + 1) * n - 1, by0 * n, (by1 + 1) * n - 1      # the same ground as the base-zoom tiles
    w, h = (x1 - x0 + 1) * 256, (y1 - y0 + 1) * 256
    xx, yy = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    arr = np.stack([40 + 60 * xx, 70 + 50 * yy, 60 + 40 * xx * yy], axis=-1).astype(np.uint8)
    path = animator.cache_dir / f"basemap_{tz}_{x0}-{x1}_{y0}-{y1}.png"
    Image.fromarray(arr, "RGB").save(path)
    return zoom, tz, path


def test_the_4k_map_asks_for_deeper_tiles_than_the_1080p_map(tmp_path):
    a = MapAnimator(tmp_path / "a", *FHD, 30, settings=_Settings())
    b = MapAnimator(tmp_path / "b", *UHD, 30, settings=_Settings())
    assert (a.k, b.k, a.tile_zoom_bonus, b.tile_zoom_bonus) == (1.0, 2.0, 0, 1)
    assert a.tile_zoom(12) == 12 and b.tile_zoom(12) == 13 and b.tile_zoom(19) == 19      # never past the imagery's deepest zoom
    za, _ = a._region(SPEC, False)
    assert a.tile_zoom(za) == za and b.tile_zoom(za) == za + 1
    # the basemap file names carry the zoom, so the two sizes never share (or overwrite) a tile PNG
    _, _, pa = _cache_basemap(a, SPEC)
    _, _, pb = _cache_basemap(b, SPEC)
    assert pa.name != pb.name
    # the same ground: the 4K tile block is the 1080p one with each tile split 2x2
    sa, sb_ = Image.open(pa).size, Image.open(pb).size
    assert sb_ == (2 * sa[0], 2 * sa[1])


def test_the_map_at_3840x2160_draws_every_element_at_twice_the_size_inside_the_safe_area(tmp_path, no_network):
    a = MapAnimator(tmp_path / "a", *FHD, 30, settings=_Settings())
    b = MapAnimator(tmp_path / "b", *UHD, 30, settings=_Settings())
    r1, r2 = _route(1.0), _route(2.0)
    base1 = Image.new("RGB", FHD, (20, 40, 60))
    base2 = Image.new("RGB", UHD, (20, 40, 60))
    l1 = a._layers_for(SPEC, r1, False)
    l2 = b._layers_for(SPEC, r2, False)
    # layers are twice the size: the title block, the label and the coordinates
    assert l2.block[0].size == pytest.approx((2 * l1.block[0].size[0], 2 * l1.block[0].size[1]), abs=6)
    assert abs(l2.label.height - 2 * l1.label.height) <= 4 and abs(l2.coords.width - 2 * l1.coords.width) <= 6
    # every text block inside the 5 percent title-safe margins of the 4K frame
    area = qv.SafeArea(*UHD)
    sx0, sy0, sx1, sy1 = area.rect
    tb = l2.text_box
    assert tb[0] >= sx0 - 4 and tb[2] <= sx1 + 4 and tb[3] <= sy1 + 4
    pad = round(b.LABEL_PAD * 2)
    lx, ly = l2.label_xy
    assert lx + pad >= sx0 - 4 and lx + l2.label.width - pad <= sx1 + 4 and ly >= sy0 - 4
    cx, cy = l2.coord_xy
    assert cx + pad >= sx0 - 4 and cx + l2.coords.width - pad <= sx1 + 4 and cy + l2.coords.height - pad <= sy1 + 60
    # a frame is 4K, has the route, and its route is 2x as thick
    f2 = b._render_frame(SPEC, base2, r2, 0.6, False)
    f1 = a._render_frame(SPEC, base1, r1, 0.6, False)
    assert f2.size == UHD and f1.size == FHD
    assert b._px(MA.ROUTE_CORE_W) == 2 * a._px(MA.ROUTE_CORE_W) and b._px(MA.GHOST_W) == 2 * a._px(MA.GHOST_W)
    assert not np.array_equal(np.asarray(f2.resize(FHD, Image.LANCZOS)), np.asarray(base1))


def test_render_map_scene_at_4k_on_cached_tiles(tmp_path, monkeypatch, no_network):
    b = MapAnimator(tmp_path, *UHD, 30, settings=_Settings())
    zoom, tz, _ = _cache_basemap(b, SPEC)
    assert tz == zoom + 1
    monkeypatch.setattr(b, "_get_osrm_route", lambda *a: [(-16.7 + i * 0.001, 32.7 + i * 0.002) for i in range(40)])
    monkeypatch.setattr(b, "render_threads", 2)
    out = b.render_map_scene(SPEC)
    info = probe_video(out)
    assert (info["width"], info["height"], info["codec_name"]) == (3840, 2160, "h264") and int(info["nb_frames"]) == 12


# ------------------------------------------------------------------ the 4K render path (cards and lower-third clips)

@needs_ffmpeg
def test_cards_and_lower_third_clip_render_as_4k_intermediates(tmp_path):
    a = asm(tmp_path, UHD)
    card = a.render_card("title", {"kicker": "A MEMOIR", "title": "Forty", "subtitle": "São Vicente"}, 1.0)
    info = probe_video(card)
    assert (info["width"], info["height"], info["codec_name"]) == (3840, 2160, "prores")
    lts = a._lower_thirds(_storyboard(UHD), {"clip:c1": 5.0})
    clip = a._lower_third_clip(lts[0][0])
    info = probe_video(clip)
    assert (info["width"], info["height"], info["codec_name"], info["pix_fmt"]) == (3840, 2160, "qtrle", "argb")


# ------------------------------------------------------------------ youtube-4k

needs_audio_tools = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


@pytest.fixture(scope="module")
def master_4k(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("uhd")
    out = d / "film4k.mp4"
    audio = "aevalsrc='0.08*sin(2*PI*440*t)+if(lt(mod(t,0.5),0.002),0.8,0)|0.08*sin(2*PI*660*t)+if(lt(mod(t,0.5),0.002),0.8,0)':s=48000:d=1.2"
    subprocess.run(["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=3840x2160:rate=24:duration=1.2",
                    "-f", "lavfi", "-i", audio, "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "30", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart", str(out)], check=True)
    return out


def test_youtube_4k_is_in_the_table_with_the_recommended_rates():
    p = D.get_preset("youtube-4k")
    assert p.kind == "transcode" and "youtube-4k" in D.IMPLEMENTED
    assert (p.video_codec, p.short_side, p.min_short_side, p.audio_kbps, p.loudness_i, p.true_peak) == ("libx264", 2160, 2160, 384, -14.0, -1.0)
    assert 35000 <= p.maxrate_kbps <= 45000 and p.crf == 16
    y = D.get_preset("youtube-1080")
    assert (y.loudness_i, y.true_peak) == (p.loudness_i, p.true_peak)      # the same loudness handling


@needs_ffmpeg
def test_youtube_4k_encodes_a_4k_master_with_the_youtube_loudness(master_4k, tmp_path):
    from src.audio.master import measure
    m = tmp_path / master_4k.name
    shutil.copy2(master_4k, m)
    res = D.deliver(m, ["youtube-4k"])
    assert len(res) == 1 and res[0]["preset"] == "youtube-4k"
    out = Path(res[0]["output"])
    assert out.name == "film4k.youtube-4k.mp4" and out.exists()
    info = probe_video(out)
    assert (info["width"], info["height"], info["codec_name"], info["pix_fmt"]) == (3840, 2160, "h264", "yuv420p")
    after = measure(out)
    assert abs(after["I"] - (-14.0)) <= 1.0 and after["TP"] <= -1.0 + 0.1, after
    assert res[0]["bitrate_kbps"] <= 60000


@needs_ffmpeg
def test_youtube_4k_refuses_a_1080p_master_instead_of_upscaling(tmp_path):
    m = tmp_path / "small.mp4"
    subprocess.run(["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=24:duration=0.5",
                    "-f", "lavfi", "-i", "sine=f=440:d=0.5", "-shortest", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(m)],
                   check=True)
    with pytest.raises(D.DeliveryError, match="never upscaled"):
        D.deliver(m, ["youtube-1080", "youtube-4k"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["small.mp4"]       # refused before the 1080p preset ran


@needs_ffmpeg
def test_youtube_1080_from_a_4k_master_downscales_with_lanczos(master_4k, tmp_path):
    src = D.probe(master_4k)
    assert D._vf(src, 1080) == ["-vf", "scale=-2:1080:flags=lanczos"]
    assert D._vf(src, 2160) == []                                           # a 2160p master is not scaled for youtube-4k
    m = tmp_path / master_4k.name
    shutil.copy2(master_4k, m)
    out = Path(D.deliver(m, ["youtube-1080"])[0]["output"])
    info = probe_video(out)
    assert (info["width"], info["height"]) == (1920, 1080)


@needs_ffmpeg
def test_a_portrait_clip_in_a_4k_film_is_a_graded_fit_inside_frame_over_a_blurred_fill(tmp_path):
    src = make_source(tmp_path / "p.mp4", size="180x320", seconds=2)
    a = asm(tmp_path, UHD)
    clip = TimelineClip(clip_id="p", asset_id="a", source_path=str(src), media_type=MediaType.VIDEO, duration_sec=0.5, source_in_sec=0.2)
    _family, size, _need, _info = a.mezz_plan(clip)
    assert size == framing.portrait_fit_size(180, 320, *UHD) == (1214, 2160)      # the mezzanine holds the fit-inside frame only
    out = a.render_clip(clip)
    assert (probe_video(out)["width"], probe_video(out)["height"]) == UHD
    png = tmp_path / "f.png"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out), "-vf", "select=eq(n\\,5),format=gray", "-frames:v", "1", str(png)], check=True)
    g = np.asarray(Image.open(png), dtype=float)
    centre, side = g[:, 1300:2540], g[:, :500]
    assert np.abs(np.diff(centre, axis=1)).mean() > 4 * np.abs(np.diff(side, axis=1)).mean()   # sharp picture between soft fill


@needs_ffmpeg
def test_the_generic_validator_holds_a_4k_film_to_its_own_frame_size(master_4k):
    from src.qa import film_qa

    def size_row(frame_size, spec=None):
        rows = film_qa.validator_results(master_4k, spec, None, frame_size)
        return next(r for r in rows if r.name == "validator: video size")

    assert size_row(None).status is Status.FAIL                      # the validator's own default is 1080p
    assert size_row(UHD).status is Status.PASS                       # a 4K film is held to 3840x2160
    assert size_row(UHD, {"video": {"width": 1920, "height": 1080}}).status is Status.FAIL   # a spec that names a size wins
