"""
Typography for the Director's Cut: lower-thirds, opening title card, closing card.

Everything is rendered with Pillow (ffmpeg here has no drawtext) as 1920x1080
RGBA PNGs with real alpha. Rendering happens at 2x and is downsampled with
LANCZOS so the thin Didot hairlines stay crisp.

4K (O3): every function takes ``scale`` (``typography.art_scale(render height)``). The layout is the 1x one multiplied
by ``scale``, drawn natively on a canvas of ``1920 * scale`` by ``1080 * scale`` pixels, so a 2160p render gets real 4K
glyph edges and hairlines. ``scale=1`` is the 1080p drawing, pixel for pixel as before.

Design: restrained broadcast-documentary typography. Didot for titles, Gill
Sans for kicker and subtitle, off-white text, a very soft feathered scrim and a
soft shadow for legibility over bright skies and white houses (never a box).

Assembler call order for a lower-third:
    png = render_lower_third("CHAPTER IV", "Pico do Facho",
                             "Beacon Hill · Água de Pena Massif", out_png)
    # add to ffmpeg inputs:  ["-loop", "1", "-framerate", "30",
    #                         "-t", f"{overlay_total_duration(...)}", "-i", str(png)]
    # then chain lower_third_overlay_filter(...) in filter_complex.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

from PIL import Image, ImageDraw

from src.render import typography as TY
from src.render.typography import (  # noqa: F401  (re-exported: tests and callers use titles.X)
    DIDOT, DIDOT_ITALIC, GILL_ITALIC, GILL_LIGHT, GILL_REGULAR, H, MARGIN_BOTTOM, MARGIN_X, MAX_TITLE_W,
    OFF_WHITE, RULE_WHITE, SEP_GAP_EM, SS, W, fit_font_size, text_width,
)

# Thin aliases keep the old private names working for in-module code and tests.
_font = TY.font
_draw_tracked = TY.draw_tracked
_sub_parts = TY.sub_parts
_sub_width = TY.sub_width
_draw_sub = TY.draw_sub
_small_caps = TY.small_caps
_scrim = TY.scrim
_shadowed = TY.shadowed


def _canvas(scale: float):
    """(drawing scale from 1x units to canvas pixels, canvas size, output size) for an artwork ``scale``."""
    ss = TY.supersample(scale)
    out = TY.art_size(scale)
    s = ss * scale
    return s, (round(W * s), round(H * s)), out


def _finish(canvas2x: Image.Image, out_path, background: str = "transparent", out_size=(W, H)) -> Path:
    img = canvas2x if canvas2x.size == tuple(out_size) else canvas2x.resize(tuple(out_size), Image.LANCZOS)
    if background == "black":
        bg = Image.new("RGBA", img.size, (0, 0, 0, 255))
        img = Image.alpha_composite(bg, img)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, "PNG")
    return out_path


# ---------------------------------------------------------------------------
# Lower third
# ---------------------------------------------------------------------------

def render_lower_third(
    kicker: str,
    title: str,
    subtitle: Optional[str],
    out_path,
    title_size: float = TY.TITLE_SIZE,
    kicker_size: float = TY.KICKER_SIZE,
    subtitle_size: float = TY.SUBTITLE_SIZE,
    scale: float = 1.0,
) -> Path:
    """Chapter lower-third, lower-left in the title-safe area. RGBA PNG, 1920x1080 times ``scale``."""
    canvas = _lower_third_canvas(kicker, title, subtitle, title_size, kicker_size, subtitle_size,
                                 TY.LOWER_THIRD_SCRIM_PEAK, TY.LOWER_THIRD_SHADOW, scale)
    return _finish(canvas, out_path, out_size=TY.art_size(scale))


def lower_third_image(
    kicker: str,
    title: str,
    subtitle: Optional[str] = None,
    scrim_peak: float = TY.LOWER_THIRD_SCRIM_PEAK,
    shadow: Optional[dict] = None,
    scale: float = 1.0,
) -> Image.Image:
    """The lower-third as a 1920x1080 (times ``scale``) RGBA PIL image (same anatomy and type as the PNG).

    The map renderer uses this so a map's title block is the chapter lower-third,
    with `scrim_peak` / `shadow` raised for busy satellite imagery."""
    canvas = _lower_third_canvas(kicker, title, subtitle, TY.TITLE_SIZE, TY.KICKER_SIZE, TY.SUBTITLE_SIZE,
                                 scrim_peak, shadow or TY.LOWER_THIRD_SHADOW, scale)
    out = TY.art_size(scale)
    return canvas if canvas.size == out else canvas.resize(out, Image.LANCZOS)


def _lower_third_canvas(kicker, title, subtitle, title_size, kicker_size, subtitle_size,
                        scrim_peak, shadow_tok, scale: float = 1.0) -> Image.Image:
    s, (cw, ch), _out = _canvas(scale)
    ts = fit_font_size(title, DIDOT, title_size, MAX_TITLE_W, min_size=36)
    kicker = _small_caps(kicker)
    k_track = TY.KICKER_TRACK
    sub_track = TY.SUBTITLE_TRACK

    kw = _sub_width(kicker, GILL_REGULAR, kicker_size, k_track)
    tw = text_width(title, DIDOT, ts)
    sw = _sub_width(subtitle, GILL_LIGHT, subtitle_size, sub_track) if subtitle else 0
    block_w = max(kw, tw, sw)

    # Vertical stack (1x px), measured from the bottom of the block upwards.
    x = MARGIN_X
    bottom = H - MARGIN_BOTTOM
    y_sub = bottom
    y_title = y_sub - (subtitle_size + 20 if subtitle else 0)
    y_rule = y_title - ts * 0.86 - 22
    y_kicker = y_rule - 17
    top = y_kicker - kicker_size

    text = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(text)
    col = OFF_WHITE + (255,)

    _draw_sub(d, (x * s, y_kicker * s), kicker, GILL_REGULAR, kicker_size * s, col, k_track)
    rule_len = min(max(kw, 150), 220)
    d.rectangle(
        [x * s, y_rule * s, (x + rule_len) * s, y_rule * s + max(2, int(TY.RULE_THICKNESS * s))],
        fill=RULE_WHITE + (215,),
    )
    _draw_tracked(d, (x * s, y_title * s), title, DIDOT, ts * s, col)
    if subtitle:
        _draw_sub(d, (x * s, y_sub * s), subtitle, GILL_LIGHT, subtitle_size * s, col, sub_track)

    # Scrim: wide soft ellipse centered a little left of the block's middle.
    bh = bottom - top
    cx = (x + block_w * 0.5 - 20) * s
    cy = (top + bh * 0.5 + 10) * s
    scrim = _scrim((cw, ch), cx, cy, (block_w * 0.5 + 300) * s, (bh * 0.5 + 170) * s, scrim_peak)

    shadow = _shadowed(text, blur_px=shadow_tok['blur'] * s, opacity=shadow_tok['opacity'],
                       offset=(0, shadow_tok['dy'] * s))
    canvas = Image.alpha_composite(scrim, shadow)
    return Image.alpha_composite(canvas, text)


# ---------------------------------------------------------------------------
# Centered cards
# ---------------------------------------------------------------------------

def _centered_card(
    kicker: Optional[str],
    title: str,
    subtitle_lines: Sequence[str],
    out_path,
    background: str,
    title_spec,
    title_size: float,
    scrim_peak: float,
    scale: float = 1.0,
) -> Path:
    s, (cw, ch), out_size = _canvas(scale)
    ts = fit_font_size(title, title_spec, title_size, W * 0.78, min_size=48)
    k_size, sub_size = TY.CARD_KICKER_SIZE, TY.CARD_SUBTITLE_SIZE
    k_track = TY.CARD_KICKER_TRACK
    kicker_u = _small_caps(kicker) if kicker else None

    # Stack heights (1x), centered optically a touch above middle.
    gap_k = 56
    gap_rule = 54
    gap_sub = 52
    heights = []
    if kicker_u:
        heights.append(k_size + gap_k)
    heights.append(ts * 0.72)  # cap/x-height-ish visual height of the big word
    if subtitle_lines:
        heights.append(gap_rule + gap_sub + (len(subtitle_lines) - 1) * (sub_size + 14))
    total = sum(heights)
    top = H / 2 - total / 2 - 20
    cx = W / 2

    text = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(text)
    col = OFF_WHITE + (255,)

    y = top
    widest = 0.0
    if kicker_u:
        kw = _sub_width(kicker_u, GILL_REGULAR, k_size, k_track)
        widest = max(widest, kw)
        y += k_size
        _draw_sub(d, ((cx - kw / 2) * s, y * s), kicker_u, GILL_REGULAR, k_size * s, col, k_track)
        y += gap_k
    tw = text_width(title, title_spec, ts)
    widest = max(widest, tw)
    y += ts * 0.72
    _draw_tracked(d, ((cx - tw / 2) * s, y * s), title, title_spec, ts * s, col)
    if subtitle_lines:
        y += gap_rule
        d.rectangle(
            [(cx - 60) * s, y * s, (cx + 60) * s, y * s + max(2, int(TY.RULE_THICKNESS * s))],
            fill=RULE_WHITE + (215,),
        )
        y += gap_sub
        for i, line in enumerate(subtitle_lines):
            lw = _sub_width(line, GILL_LIGHT, sub_size, TY.CARD_SUBTITLE_TRACK)
            widest = max(widest, lw)
            _draw_sub(d, ((cx - lw / 2) * s, y * s), line, GILL_LIGHT, sub_size * s, col, TY.CARD_SUBTITLE_TRACK)
            y += sub_size + 14

    canvas = text
    if background == "transparent":
        cy = (top + total / 2 + 10) * s
        scrim = _scrim((cw, ch), cx * s, cy, (widest * 0.5 + 220) * s, (total * 0.5 + 150) * s, scrim_peak * 0.45)
        cs = TY.CARD_SHADOW
        shadow = _shadowed(text, blur_px=cs['blur'] * s, opacity=cs['opacity'], offset=(0, cs['dy'] * s))
        canvas = Image.alpha_composite(Image.alpha_composite(scrim, shadow), text)
    return _finish(canvas, out_path, background, out_size)


def render_title_card(
    kicker: Optional[str] = None,
    title: str = "Title",
    subtitle: Optional[str] = None,
    out_path="title_card.png",
    background: str = "transparent",
    scale: float = 1.0,
) -> Path:
    """Opening card. background='transparent' overlays footage, 'black' is opaque."""
    return _centered_card(
        kicker, title, [subtitle] if subtitle else [], out_path, background,
        DIDOT, 230, 0.50, scale,
    )


def render_end_card(
    dedication: str = "Thank you",
    lines: Sequence[str] = (),
    out_path="end_card.png",
    kicker: Optional[str] = None,
    background: str = "transparent",
    scale: float = 1.0,
) -> Path:
    """Closing dedication card, same family as the title card (Didot Italic headline)."""
    return _centered_card(
        kicker, dedication, list(lines), out_path, background,
        DIDOT_ITALIC, 120, 0.50, scale,
    )


# ---------------------------------------------------------------------------
# ffmpeg overlay
# ---------------------------------------------------------------------------

def overlay_total_duration(fade_in: float = 0.8, hold: float = 3.5, fade_out: float = 0.8) -> float:
    return fade_in + hold + fade_out


def overlay_input_args(png_path, fps: int = 30, fade_in: float = 0.8, hold: float = 3.5,
                       fade_out: float = 0.8) -> list:
    """ffmpeg input args for the PNG: a looped still lasting exactly the overlay's life."""
    return [
        "-loop", "1", "-framerate", str(fps),
        "-t", f"{overlay_total_duration(fade_in, hold, fade_out):.3f}",
        "-i", str(png_path),
    ]


def lower_third_overlay_filter(
    input_label: str,
    png_input_label: str,
    start_sec: float,
    fade_in: float = 0.8,
    hold: float = 3.5,
    fade_out: float = 0.8,
    out_label: str = "vout",
    drift_px: int = 12,
    tag: str = "",
) -> str:
    """
    Filtergraph fragment overlaying a lower-third PNG on `input_label` at `start_sec`.

    The PNG input must be added with `overlay_input_args(...)` (looped still of
    the overlay's total life). Fades are alpha fades; the card rises `drift_px`
    pixels during fade-in with a smooth ease-out. Labels are given WITHOUT
    brackets. `tag` makes the intermediate label unique when chaining several
    overlays in one graph.
    """
    total = overlay_total_duration(fade_in, hold, fade_out)
    ov = f"ov{tag}"
    chain = (
        f"[{png_input_label}]format=rgba,"
        f"fade=t=in:st=0:d={fade_in:.3f}:alpha=1,"
        f"fade=t=out:st={fade_in + hold:.3f}:d={fade_out:.3f}:alpha=1,"
        f"setpts=PTS+{start_sec:.3f}/TB[{ov}];"
    )
    if drift_px:
        # progress p in [0,1] over fade-in, ease-out cubic; y offset = drift*(1-ease)
        p = f"min(1,max(0,(t-{start_sec:.3f})/{fade_in:.3f}))"
        y_expr = f"{drift_px}*pow(1-{p},3)"
        y_arg = f"y='{y_expr}':"
    else:
        y_arg = "y=0:"
    chain += (
        f"[{input_label}][{ov}]overlay=x=0:{y_arg}eval=frame:format=auto:"
        f"eof_action=pass:enable='between(t,{start_sec:.3f},{start_sec + total:.3f})'[{out_label}]"
    )
    return chain
