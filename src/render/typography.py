"""Shared typography tokens and text primitives for every on-screen word.

One place defines the type family of the film: Didot for titles, Gill Sans for
kickers and subtitles, warm off-white text, a feathered black scrim and a soft
shadow, plus the 1080p safe areas.  `titles.py` (lower-thirds, opening and closing
cards) and `src/geo/map_anim.py` (island maps) both draw from here, so a map, a
card and a lower-third read as one family at 1080p.

Sizes are 1x pixels on a 1920x1080 canvas.  Text is drawn at SS x supersampling and
downsampled by the caller.

A render bigger than 1080p (O3, 4K) draws the same layout natively at ``scale`` times the 1x size
(``art_scale``): fonts, rules, blur radii and margins are all multiplied, so glyph edges are real pixels of
the 2160p frame and not an upscaled 1080p PNG.  ``scale`` 1 is exactly the 1080p drawing.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1920, 1080
SS = 2  # supersampling factor at 1080p
SS_MAX_SCALE = 1.5   # from this scale up the canvas is already drawn at 2x or more, so no extra supersampling is added


def art_scale(height: int) -> float:
    """Scale of the artwork (cards, lower-thirds, map type) for a render ``height`` pixels tall: 1 up to 1080p (a smaller
    render, such as the 540p preview, scales the 1080p drawing down), ``height / 1080`` above it."""
    return max(1.0, height / H)


def art_size(scale: float = 1.0) -> Tuple[int, int]:
    """Pixel size of a full-frame artwork canvas at ``scale``."""
    return round(W * scale), round(H * scale)


def supersample(scale: float = 1.0) -> int:
    """Supersampling factor of an artwork canvas: SS at 1080p, 1 once ``scale`` reaches ``SS_MAX_SCALE`` (the canvas then
    already has 2x the pixels per 1x unit, which is what SS gave at 1080p)."""
    return SS if scale < SS_MAX_SCALE else 1

# ------------------------------------------------------------------ fonts
FONT_DIR = Path("/System/Library/Fonts/Supplemental")
DIDOT = (FONT_DIR / "Didot.ttc", 0)
DIDOT_ITALIC = (FONT_DIR / "Didot.ttc", 1)
GILL_REGULAR = (FONT_DIR / "GillSans.ttc", 0)
GILL_ITALIC = (FONT_DIR / "GillSans.ttc", 2)
GILL_LIGHT = (FONT_DIR / "GillSans.ttc", 7)

# ----------------------------------------------------------------- colours
OFF_WHITE = (244, 239, 230)
RULE_WHITE = (244, 232, 214)      # a touch warmer than the text
ACCENT_GOLD = (245, 185, 66)      # route lines, pins: the one accent, used on maps only
GOLD_CORE = (255, 232, 168)       # bright core of the route line

# --------------------------------------------------------------- safe areas
MARGIN_X = int(W * 0.05)          # 96: left and right title-safe margin
MARGIN_TOP = int(H * 0.05)        # 54
MARGIN_BOTTOM = 118               # bottom of a lower-left text block, above the 5% safe line
MAX_TITLE_W = int(W * 0.60)       # lower-third title width budget

# -------------------------------------------------------------- type scale
# Lower-third hierarchy (also used by the map title block): title, kicker, subtitle.
TITLE_SIZE = 64
KICKER_SIZE = 20
SUBTITLE_SIZE = 28
KICKER_TRACK = 0.30
SUBTITLE_TRACK = 0.02
SEP_GAP_EM = 0.62                 # space on each side of the "·" separator, in em
RULE_ALPHA = 215
RULE_THICKNESS = 1.2              # 1x px

# Centred cards
CARD_KICKER_SIZE = 23
CARD_SUBTITLE_SIZE = 31
CARD_KICKER_TRACK = 0.42
CARD_SUBTITLE_TRACK = 0.04

# Map labels: sized from the lower-third scale so the hierarchy matches.
MAP_TITLE_SIZE = TITLE_SIZE       # 64 Didot: scene title
MAP_KICKER_SIZE = KICKER_SIZE     # 20 Gill Sans caps, 0.30 tracking
MAP_SUBTITLE_SIZE = SUBTITLE_SIZE # 28 Gill Sans Light
MAP_PIN_LABEL_SIZE = 30           # 30 Gill Sans Regular: destination name beside the pin
MAP_PIN_LABEL_TRACK = 0.03
MAP_COORD_SIZE = 22               # 22 Gill Sans Regular, tracked: coordinate readout
MAP_COORD_TRACK = 0.14

# Scrim / shadow (opacity 0..1 of the black feather; shadow blur in 1x px)
LOWER_THIRD_SCRIM_PEAK = 0.58
LOWER_THIRD_SHADOW = dict(blur=9, opacity=0.55, dy=2)
CARD_SCRIM_PEAK = 0.50
CARD_SHADOW = dict(blur=14, opacity=0.6, dy=3)
MAP_SCRIM_PEAK = 0.46             # lighter than footage: the basemap is already darkened toward the bottom
MAP_SHADOW = dict(blur=7, opacity=0.70, dy=2)

_font_cache: dict = {}


def font(spec: Tuple[Path, int], size_px: float) -> ImageFont.FreeTypeFont:
    key = (str(spec[0]), spec[1], round(size_px, 2))
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(str(spec[0]), size=round(size_px), index=spec[1])
    return _font_cache[key]


def text_width(text: str, spec, size_px: float, tracking_em: float = 0.0) -> float:
    """Advance width of `text` at `size_px` with extra letterspacing (em)."""
    f = font(spec, size_px)
    if tracking_em == 0:
        return f.getlength(text)
    return sum(f.getlength(c) + tracking_em * size_px for c in text) - tracking_em * size_px


def fit_font_size(text: str, spec, max_size: float, max_width: float, min_size: float = 34.0,
                  tracking_em: float = 0.0, step: float = 1.0) -> float:
    """Largest size <= max_size whose rendered width fits max_width (floored at min_size)."""
    size = float(max_size)
    while size > min_size and text_width(text, spec, size, tracking_em) > max_width:
        size -= step
    return max(size, min_size)


def draw_tracked(draw: ImageDraw.ImageDraw, xy: Tuple[float, float], text: str, spec, size_px: float,
                 fill, tracking_em: float = 0.0, anchor: str = "ls") -> None:
    f = font(spec, size_px)
    x, y = xy
    if tracking_em == 0:
        draw.text((x, y), text, font=f, fill=fill, anchor=anchor)
        return
    for c in text:
        draw.text((x, y), c, font=f, fill=fill, anchor=anchor)
        x += f.getlength(c) + tracking_em * size_px


def sub_parts(text: str):
    return [p.strip() for p in text.split("·") if p.strip()]


def sub_width(text: str, spec, size_px: float, tracking_em: float) -> float:
    parts = sub_parts(text)
    w = sum(text_width(p, spec, size_px, tracking_em) for p in parts)
    return w + (len(parts) - 1) * (2 * SEP_GAP_EM * size_px + size_px * 0.12)


def draw_sub(draw, xy, text: str, spec, size_px: float, fill, tracking_em: float = 0.0,
             anchor: str = "ls") -> None:
    """Draw a line whose "·" separators are drawn as dots with even gaps."""
    x, y = xy
    parts = sub_parts(text)
    dot_r = size_px * 0.055
    for i, part in enumerate(parts):
        draw_tracked(draw, (x, y), part, spec, size_px, fill, tracking_em)
        x += text_width(part, spec, size_px, tracking_em)
        if i < len(parts) - 1:
            gap = SEP_GAP_EM * size_px
            cx, cy = x + gap + size_px * 0.06, y - size_px * 0.30
            draw.ellipse([cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r], fill=fill)
            x += 2 * gap + size_px * 0.12


def small_caps(text: str) -> str:
    return text.upper()


def scrim(size: Tuple[int, int], cx: float, cy: float, rx: float, ry: float, peak: float) -> Image.Image:
    """Black RGBA layer with a feathered elliptical alpha falloff (smoothstep)."""
    w, h = size
    x0, x1 = int(max(0, cx - rx)), int(min(w, cx + rx))
    y0, y1 = int(max(0, cy - ry)), int(min(h, cy + ry))
    out = np.zeros((h, w, 4), np.uint8)
    if x1 > x0 and y1 > y0:
        ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        r = np.sqrt(((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2)
        t = np.clip(1.0 - r, 0.0, 1.0)
        a = t * t * (3 - 2 * t)  # smoothstep
        out[y0:y1, x0:x1, 3] = (a * peak * 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def shadowed(text_layer: Image.Image, blur_px: float, opacity: float, offset: Tuple[int, int]) -> Image.Image:
    """Soft black drop shadow derived from text_layer's alpha."""
    alpha = text_layer.getchannel("A").filter(ImageFilter.GaussianBlur(blur_px))
    alpha = alpha.point(lambda v: int(min(255, v * opacity * 1.6)))
    sh = Image.new("RGBA", text_layer.size, (0, 0, 0, 0))
    sh.putalpha(alpha)
    shifted = Image.new("RGBA", text_layer.size, (0, 0, 0, 0))
    shifted.paste(sh, (int(round(offset[0])), int(round(offset[1]))))
    return shifted


def fingerprint() -> str:
    """Hash of this module's source: folded into render cache keys so a token change re-renders."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:8]
