"""Vision-based smart framing and a smooth Python Ken Burns renderer (D3, D14).

Public API
----------
analyze(image_path, use_cache=True) -> FocalInfo
solve_ken_burns(img_w, img_h, out_w, out_h, motion, focal, duration_sec) -> (Rect, Rect)
render_ken_burns(image, start_rect, end_rect, duration_sec, fps, out_w, out_h, out_path)
portrait_video_fill_filter(out_w, out_h, in_label="0:v", out_label="v") -> str
portrait_fit_size(src_w, src_h, out_w, out_h) -> (w, h)

Coordinates: `FocalInfo` stores boxes normalised 0..1, top-left origin, in the
EXIF-orientation-corrected image (Vision's bottom-left origin is flipped here).
`solve_ken_burns` scales them to the pixel size you pass, so the same FocalInfo
works for the original and for a pre-downscaled/graded copy as long as the
aspect ratio is the same (pass the pixel size of the image you will render).

Pace (E8 / V11): `solve_ken_burns(..., pace="calm")` caps translation speed (fraction
of the visible frame per second, tighter on the vertical axis) and zoom rate (log
rate per second) of the move, measured at its eased PEAK.  The default "calm" keeps
stills near a pleasant handheld pan; "deliberate" doubles the caps for an intentional
faster move; "energetic" lifts them (the pre-v6 behaviour).  `motion_stats` measures
a solved move, `motion_axis` / `vary_motion_axes` let the planner vary direction.

Guarantee: every detected face (padded 15% on the sides/bottom, 50% of the
face height above for headroom) lies inside BOTH rects, hence inside every
interpolated rect (edges are interpolated linearly).  If the padded union
cannot fit in the largest rect the solver falls back to the widest rect and a
gentle drift (the guarantee then cannot hold; nothing is asserted in that case).
"""
from __future__ import annotations

from src.core import codeid

import hashlib
import json
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import NamedTuple, Optional, Sequence

from src.core import config as _config
from src.core import safety

CACHE_DIR = Path(_config.CACHE_DIR) / "framing"
ANALYSIS_MAX_SIDE = 1600
MIN_FACE_FRAC = 0.02        # ignore faces smaller than 2% of the short side (crowd specks)
MIN_FACE_CONFIDENCE = 0.5
MAX_ZOOM = 1.22
PAN_ZOOM = 1.12
FACE_PAD_SIDE = 0.15
FACE_PAD_TOP = 0.50
CACHE_VERSION = 2

# --- pace caps (v6 E8).  Peak (eased) speeds, measured on the visible crop:
#   pan_x / pan_y : centre translation per second, as a fraction of crop width / height
#   zoom          : |ln(crop width ratio)| per second  (0.05 ~ 5% size change per second)
# Vertical travel is capped lower than horizontal (tilting a portrait reads as "nodding").
PACES = ("calm", "deliberate", "energetic")
PACE_CAPS = {
    "calm": {"pan_x": 0.08, "pan_y": 0.045, "zoom": 0.05},
    "deliberate": {"pan_x": 0.16, "pan_y": 0.09, "zoom": 0.10},
    "energetic": None,          # uncapped: only for moves the planner flags on purpose
}
EASE_RAMP = 0.30                # fraction of the clip spent easing in, and again out
PEAK_FACTOR = 1.0 / (1.0 - EASE_RAMP)   # eased peak speed / mean speed

Box = tuple  # (x0, y0, x1, y1)


@dataclass
class FocalInfo:
    """Normalised (0..1, top-left origin) focal data for one image."""
    faces: list = field(default_factory=list)      # [(x0,y0,x1,y1)]
    people: list = field(default_factory=list)     # [(x0,y0,x1,y1)] human rectangles
    salient: Optional[tuple] = None                # union of attention salient objects
    horizon_deg: float = 0.0                       # detected horizon tilt, degrees
    aspect: float = 0.0                            # analysed image aspect (w/h)


class Rect(NamedTuple):
    x: float
    y: float
    w: float
    h: float

    @property
    def x1(self): return self.x + self.w
    @property
    def y1(self): return self.y + self.h


# ---------------------------------------------------------------- Vision analysis

def _load_for_analysis(path: Path):
    from PIL import Image, ImageOps
    from src.ingest import raw
    if raw.is_raw(path):
        # DNG: the same Core Image development the assembler renders from, so orientation, framing and exposure agree
        return raw.develop_raw(path, ANALYSIS_MAX_SIDE, use_cache=False).convert("RGB")
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except Exception:
        pass
    img = Image.open(path)
    img.load()
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max(img.size) > ANALYSIS_MAX_SIDE:
        k = ANALYSIS_MAX_SIDE / max(img.size)
        img = img.resize((round(img.width * k), round(img.height * k)))
    return img


def _flip(bb) -> tuple:
    """Vision CGRect (bottom-left origin) -> (x0, y0, x1, y1) top-left normalised."""
    x, y, w, h = bb.origin.x, bb.origin.y, bb.size.width, bb.size.height
    return (max(0.0, x), max(0.0, 1.0 - (y + h)), min(1.0, x + w), min(1.0, 1.0 - y))


def _vision_analyze(img) -> FocalInfo:
    import io
    import Vision
    from Foundation import NSData

    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    data = NSData.dataWithBytes_length_(buf.getvalue(), len(buf.getvalue()))
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
    face_req = Vision.VNDetectFaceRectanglesRequest.alloc().init()
    human_req = Vision.VNDetectHumanRectanglesRequest.alloc().init()
    try:
        human_req.setUpperBodyOnly_(False)
    except Exception:
        pass
    sal_req = Vision.VNGenerateAttentionBasedSaliencyImageRequest.alloc().init()
    hor_req = Vision.VNDetectHorizonRequest.alloc().init()
    ok, err = handler.performRequests_error_([face_req, human_req, sal_req, hor_req], None)
    info = FocalInfo(aspect=img.width / img.height)
    min_side = MIN_FACE_FRAC * min(img.size)
    for r in (face_req.results() or []):
        x0, y0, x1, y1 = _flip(r.boundingBox())
        if r.confidence() < MIN_FACE_CONFIDENCE:
            continue
        if min((x1 - x0) * img.width, (y1 - y0) * img.height) < min_side:
            continue
        info.faces.append((x0, y0, x1, y1))
    for r in (human_req.results() or []):
        info.people.append(_flip(r.boundingBox()))
    sal = sal_req.results() or []
    if sal:
        objs = sal[0].salientObjects() or []
        boxes = [_flip(o.boundingBox()) for o in objs]
        if boxes:
            info.salient = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                            max(b[2] for b in boxes), max(b[3] for b in boxes))
    hor = hor_req.results() or []
    if hor:
        import math
        info.horizon_deg = math.degrees(hor[0].angle())
    return info


def _cache_key(path: Path) -> str:
    st = path.stat()
    from src.ingest import raw
    sig = raw.raw_cache_signature(path)   # empty for non-RAW files, so their keys are unchanged
    key = f"v{CACHE_VERSION}|{path.resolve()}|{st.st_size}|{int(st.st_mtime)}" + (f"|raw{sig}" if sig else "")
    return hashlib.sha1(key.encode()).hexdigest()


def is_cached(image_path) -> bool:
    """True when ``analyze(image_path)`` would be served from the cache. Never computes."""
    try:
        return (CACHE_DIR / f"{_cache_key(Path(image_path))}.json").exists()
    except OSError:
        return False


def analyze(image_path, use_cache: bool = True) -> FocalInfo:
    """Run Vision (faces, people, attention saliency, horizon) on an image.

    Results are cached as JSON in data/cache/framing/ keyed by
    (path, size, mtime)."""
    path = Path(image_path)
    cache = CACHE_DIR / f"{_cache_key(path)}.json"
    if use_cache and cache.exists():
        d = json.loads(cache.read_text())
        return FocalInfo(
            faces=[tuple(b) for b in d["faces"]], people=[tuple(b) for b in d["people"]],
            salient=tuple(d["salient"]) if d["salient"] else None,
            horizon_deg=d["horizon_deg"], aspect=d["aspect"])
    info = _vision_analyze(_load_for_analysis(path))
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(asdict(info)))
    return info


# ------------------------------------------------------------------------ solver

def _scale_box(b, w, h) -> Box:
    return (b[0] * w, b[1] * h, b[2] * w, b[3] * h)


def _union(boxes) -> Optional[Box]:
    if not boxes:
        return None
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def protected_box(focal: FocalInfo, img_w: int, img_h: int) -> Optional[Box]:
    """Union of all faces, padded (sides/bottom 15%, headroom 50% of face height)
    and clamped to the image, in pixels."""
    padded = []
    for f in focal.faces:
        x0, y0, x1, y1 = _scale_box(f, img_w, img_h)
        fw, fh = x1 - x0, y1 - y0
        padded.append((max(0.0, x0 - FACE_PAD_SIDE * fw), max(0.0, y0 - FACE_PAD_TOP * fh),
                       min(float(img_w), x1 + FACE_PAD_SIDE * fw),
                       min(float(img_h), y1 + FACE_PAD_SIDE * fh)))
    return _union(padded)


def _rect_at_zoom(img_w, img_h, aspect, z) -> tuple[float, float]:
    if img_w / img_h > aspect:
        bh = float(img_h)
        bw = bh * aspect
    else:
        bw = float(img_w)
        bh = bw / aspect
    return bw / z, bh / z


def _place(cx, cy, w, h, img_w, img_h, P: Optional[Box]) -> Rect:
    """Rect of size (w,h) centred as close to (cx,cy) as possible, inside the image
    and (if possible) containing P."""
    def axis(c, size, extent, p0, p1):
        o = c - size / 2
        lo, hi = 0.0, extent - size
        if p0 is not None:
            lo = max(lo, p1 - size)
            hi = min(hi, p0)
        if lo > hi:              # cannot contain P: centre on P as well as possible
            o = (p0 + p1) / 2 - size / 2 if p0 is not None else c - size / 2
            return min(max(o, 0.0), max(extent - size, 0.0))
        return min(max(o, lo), hi)
    px = (P[0], P[2]) if P else (None, None)
    py = (P[1], P[3]) if P else (None, None)
    return Rect(axis(cx, w, img_w, *px), axis(cy, h, img_h, *py), w, h)


def _focus_center(focal, img_w, img_h, P):
    if P:
        return (P[0] + P[2]) / 2, (P[1] + P[3]) / 2
    if focal.salient:
        s = _scale_box(focal.salient, img_w, img_h)
        return (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
    return img_w / 2, img_h / 2


def _contains(r: Rect, P: Box, tol=1e-6) -> bool:
    return r.x <= P[0] + tol and r.y <= P[1] + tol and r.x1 >= P[2] - tol and r.y1 >= P[3] - tol


def solve_ken_burns(img_w: int, img_h: int, out_w: int, out_h: int, motion,
                    focal: FocalInfo, duration_sec: float, pace: str = "calm") -> tuple[Rect, Rect]:
    """Return (start_rect, end_rect) in source pixels, both with exactly the output
    aspect ratio, inside the image, and both containing every padded face box.

    Zoom range 1.0..1.22 of the largest fitting rect.  Zoom-in/out target the
    faces (else salient region, else centre).  Pans travel across the slack axis
    (horizontal for landscape, vertical for portrait sources).  Portrait sources
    also tilt along the long axis during zooms (sky -> faces).  `duration_sec`
    is accepted for API symmetry; very short shots (< 2 s) get a gentler move.

    `pace` ("calm" default, "deliberate", "energetic") applies the speed caps in
    PACE_CAPS by shrinking the move toward its anchor (the more zoomed end for zooms,
    the midpoint for pans); the face-containment guarantee is kept.
    """
    if pace not in PACES:
        raise ValueError(f"pace must be one of {PACES}, got {pace!r}")
    name = getattr(motion, "value", str(motion))
    aspect = out_w / out_h
    P = protected_box(focal, img_w, img_h)
    cx, cy = _focus_center(focal, img_w, img_h, P)
    portrait_src = img_h > img_w * 1.15 and aspect > 1.0
    gentle = 0.6 if duration_sec < 2.0 else 1.0
    if portrait_src and pace == "calm" and name in ("ken_burns_pan_left", "ken_burns_pan_right"):
        # A pan on a portrait photo is a vertical tilt, which is what read as "nodding".
        # At the calm pace it becomes a gentle zoom toward the focus (with a slow capped
        # tilt); ask for pace="deliberate" to keep a real tilt.
        name = "ken_burns_zoom_in" if name == "ken_burns_pan_right" else "ken_burns_zoom_out"

    w1, h1 = _rect_at_zoom(img_w, img_h, aspect, 1.0)
    fits = P is None or ((P[2] - P[0]) <= w1 + 1e-6 and (P[3] - P[1]) <= h1 + 1e-6)

    def zoom_cap():
        z = 1.0 + (MAX_ZOOM - 1.0) * gentle
        if P:
            z = min(z, w1 / max(P[2] - P[0], 1e-6), h1 / max(P[3] - P[1], 1e-6))
        return max(1.0, z)

    def rect(z, cx_, cy_):
        w, h = _rect_at_zoom(img_w, img_h, aspect, z)
        return _place(cx_, cy_, w, h, img_w, img_h, P)

    if not fits:
        # Faces cannot all be framed at this aspect: widest rect, gentle drift.
        a = rect(1.0, img_w / 2, img_h / 2)
        z = 1.0 + 0.04 * gentle
        b = rect(z, cx, cy) if _contains(rect(z, cx, cy), P) else a
        start, end = (a, b) if name != "ken_burns_zoom_out" else (b, a)
    elif name in ("ken_burns_zoom_in", "ken_burns_zoom_out"):
        z_end = zoom_cap() if (P or focal.salient) else 1.0 + 0.16 * gentle
        if portrait_src:
            # tilt along the long axis: start at the far end (top), land on the focus
            top = rect(1.0, img_w / 2, 0.0)
            start, end = top, rect(z_end, cx, cy)
        else:
            start, end = rect(1.0, img_w / 2, img_h / 2), rect(z_end, cx, cy)
        if name == "ken_burns_zoom_out":
            start, end = end, start
    elif name in ("ken_burns_pan_left", "ken_burns_pan_right"):
        z = PAN_ZOOM
        if P:
            z = min(z, w1 / max(P[2] - P[0], 1e-6), h1 / max(P[3] - P[1], 1e-6))
        z = max(1.0, z)
        w, h = _rect_at_zoom(img_w, img_h, aspect, z)
        horizontal = not portrait_src
        # ensure travel exists; zoom a bit more if the chosen axis has no slack
        slack = (img_w - w) if horizontal else (img_h - h)
        if slack < 0.04 * (img_w if horizontal else img_h):
            for z2 in (1.12, 1.16, 1.22):
                w, h = _rect_at_zoom(img_w, img_h, aspect, z2)
                if P and ((P[2] - P[0]) > w or (P[3] - P[1]) > h):
                    break
                z = z2
                slack = (img_w - w) if horizontal else (img_h - h)
                if slack >= 0.04 * (img_w if horizontal else img_h):
                    break
            w, h = _rect_at_zoom(img_w, img_h, aspect, z)
        # Feasible window of origins along the travel axis (keeps P inside both ends).
        ext, size = (img_w, w) if horizontal else (img_h, h)
        lo, hi = 0.0, ext - size
        if P:
            p0, p1 = (P[0], P[2]) if horizontal else (P[1], P[3])
            lo, hi = max(lo, p1 - size), min(hi, p0)
        if lo > hi:
            lo = hi = min(max(((P[0] + P[2]) if horizontal else (P[1] + P[3])) / 2 - size / 2, 0.0),
                          ext - size)
        # Travel only a bounded distance toward the salient side so a single face
        # does not leave a pan of the full image; keep the full window otherwise.
        a_o, b_o = lo, hi
        if name == "ken_burns_pan_left":
            a_o, b_o = hi, lo
        # cross-axis centred on the focus
        if horizontal:
            ry = _place(0, cy, w, h, img_w, img_h, P).y
            start, end = Rect(a_o, ry, w, h), Rect(b_o, ry, w, h)
        else:
            rx = _place(cx, 0, w, h, img_w, img_h, P).x
            start, end = Rect(rx, a_o, w, h), Rect(rx, b_o, w, h)
    else:  # static
        start = end = rect(1.0 + 0.0, cx if P else img_w / 2, cy if P else img_h / 2)

    if pace != "energetic" and name != "static":
        start, end = limit_motion(start, end, duration_sec, pace, P if fits else None,
                                  img_w, img_h, anchor="zoom" if "zoom" in name else "mid")

    for r in (start, end):
        assert -1e-6 <= r.x and -1e-6 <= r.y and r.x1 <= img_w + 1e-6 and r.y1 <= img_h + 1e-6, r
        assert abs(r.w / r.h - aspect) < 1e-9, (r, aspect)
        if P and fits:
            assert _contains(r, P), (r, P)
    return start, end



# --------------------------------------------------------- pace: measure and limit

def motion_stats(start: Rect, end: Rect, duration_sec: float, ramp: float = EASE_RAMP) -> dict:
    """Speed of a Ken Burns move as the renderer plays it.

    Returns pan_x / pan_y (centre travel as a fraction of the crop width / height per
    second) and zoom (|ln width ratio| per second), each as `*_mean` and `*_peak`
    (peak = mean x 1/(1-ramp), the eased maximum), plus `peak_pan` (max of the axes
    after weighting by their calm caps is left to the caller)."""
    dur = max(duration_sec, 1e-6)
    mw, mh = (start.w + end.w) / 2, (start.h + end.h) / 2
    dx = abs((end.x + end.w / 2) - (start.x + start.w / 2)) / mw
    dy = abs((end.y + end.h / 2) - (start.y + start.h / 2)) / mh
    dz = abs(math.log(end.w / start.w))
    pf = 1.0 / (1.0 - ramp)
    out = {"pan_x_mean": dx / dur, "pan_y_mean": dy / dur, "zoom_mean": dz / dur}
    out.update({"pan_x_peak": out["pan_x_mean"] * pf, "pan_y_peak": out["pan_y_mean"] * pf,
                "zoom_peak": out["zoom_mean"] * pf})
    out["pan_peak"] = max(out["pan_x_peak"], out["pan_y_peak"])
    return out


def limit_motion(start: Rect, end: Rect, duration_sec: float, pace: str = "calm",
                 protected: Optional[Box] = None, img_w: Optional[int] = None,
                 img_h: Optional[int] = None, anchor: str = "mid") -> tuple[Rect, Rect]:
    """Shrink a move so its eased peak speeds respect PACE_CAPS[pace].

    Translation and zoom are scaled independently (a portrait tilt can be slowed
    without killing the zoom).  anchor="zoom" keeps the more zoomed end (the focus
    landing) fixed; "mid" shrinks about the midpoint.  Rects are then re-placed
    inside the image and over `protected` (the padded face box), so both ends still
    contain it and every interpolated rect does too."""
    caps = PACE_CAPS.get(pace)
    if caps is None:
        return start, end
    st = motion_stats(start, end, duration_sec)
    kt = min(1.0,
             caps["pan_x"] / st["pan_x_peak"] if st["pan_x_peak"] > 1e-9 else 1.0,
             caps["pan_y"] / st["pan_y_peak"] if st["pan_y_peak"] > 1e-9 else 1.0)
    kz = min(1.0, caps["zoom"] / st["zoom_peak"] if st["zoom_peak"] > 1e-9 else 1.0)
    if kt >= 1.0 and kz >= 1.0:
        return start, end
    aspect = start.w / start.h

    def cl(r):
        return (r.x + r.w / 2, r.y + r.h / 2, math.log(r.w))
    cs, ce = cl(start), cl(end)
    if anchor == "zoom":
        ref = ce if end.w <= start.w else cs
    else:
        ref = tuple((a + b) / 2 for a, b in zip(cs, ce))

    def build(c, kt, kz):
        cx = ref[0] + kt * (c[0] - ref[0])
        cy = ref[1] + kt * (c[1] - ref[1])
        w = min(math.exp(ref[2] + kz * (c[2] - ref[2])), max(start.w, end.w))
        h = w / aspect
        if img_w is not None and img_h is not None:
            return _place(cx, cy, w, h, img_w, img_h, protected)
        return Rect(cx - w / 2, cy - h / 2, w, h)

    a = b = None
    for _ in range(4):
        # re-placing inside the image / over the faces can add travel; tighten until the cap holds
        a, b = build(cs, kt, kz), build(ce, kt, kz)
        m = motion_stats(a, b, duration_sec)
        over_t = max(m["pan_x_peak"] / caps["pan_x"], m["pan_y_peak"] / caps["pan_y"])
        over_z = m["zoom_peak"] / caps["zoom"]
        if over_t <= 1.001 and over_z <= 1.001:
            break
        if over_t > 1.001:
            kt /= over_t
        if over_z > 1.001:
            kz /= over_z
    return a, b


def motion_axis(motion, portrait_src: bool = False) -> str:
    """Which axis a move travels on: "x" (landscape pan), "y" (portrait pan = tilt),
    "z" (zoom) or "none" (static)."""
    name = getattr(motion, "value", str(motion))
    if "pan" in name:
        return "y" if portrait_src else "x"
    if "zoom" in name:
        return "z"
    return "none"


def vary_motion_axes(motions, portrait=None, allow_tilt: bool = False):
    """Return a new list of motions with no two consecutive moves on the same axis.

    `motions` is a sequence of MotionEffect (or their string values), `portrait` an
    optional parallel sequence of bools (portrait-oriented source, for which a pan
    is a vertical tilt).  Rules:
      1. Tilts (pans on portrait sources) become zooms unless allow_tilt.
      2. A move whose axis equals the previous move's axis is swapped to the other
         axis (pan <-> zoom).  A portrait source can only zoom, so when it collides
         with a landscape neighbour the neighbour is swapped instead.  Static moves
         are left alone and break a run.
      3. Where a same-axis run is unavoidable (consecutive portrait stills) the
         direction alternates (in/out), so the picture never keeps drifting the
         same way.
    Deterministic and idempotent; element type is preserved (enum in, enum out).
    """
    from src.core.models import MotionEffect as M
    n = len(motions)
    flags = list(portrait) if portrait is not None else [False] * n
    if len(flags) != n:
        raise ValueError("portrait must be parallel to motions")
    as_enum = [hasattr(m, "value") for m in motions]
    cur = [M(getattr(m, "value", m)) for m in motions]
    swap = {M.KEN_BURNS_PAN_RIGHT: M.KEN_BURNS_ZOOM_IN, M.KEN_BURNS_PAN_LEFT: M.KEN_BURNS_ZOOM_OUT,
            M.KEN_BURNS_ZOOM_IN: M.KEN_BURNS_PAN_RIGHT, M.KEN_BURNS_ZOOM_OUT: M.KEN_BURNS_PAN_LEFT}
    flip = {M.KEN_BURNS_ZOOM_IN: M.KEN_BURNS_ZOOM_OUT, M.KEN_BURNS_ZOOM_OUT: M.KEN_BURNS_ZOOM_IN,
            M.KEN_BURNS_PAN_LEFT: M.KEN_BURNS_PAN_RIGHT, M.KEN_BURNS_PAN_RIGHT: M.KEN_BURNS_PAN_LEFT}

    def ax(i):
        return motion_axis(cur[i], flags[i])

    # Choose each move's axis by dynamic programming: a same-axis neighbour costs 100,
    # changing a move's original axis costs 1 (so the planner's intent survives where it can).
    orig = [ax(i) for i in range(n)]
    opts = []
    for i in range(n):
        if cur[i] == M.STATIC:
            opts.append(["none"])
        elif flags[i] and not allow_tilt:
            opts.append(["z"])
        else:
            pan_axis = "y" if flags[i] else "x"
            opts.append([orig[i], "z" if orig[i] == pan_axis else pan_axis])
    best = []
    for i in range(n):
        row = {}
        for o in opts[i]:
            change = 0 if o == orig[i] else 1
            if i == 0:
                row[o] = (change, None)
            else:
                row[o] = min((best[i - 1][po][0] + change + (100 if o != "none" and o == po else 0), po)
                             for po in opts[i - 1])
        best.append(row)
    if n:
        o = min(best[-1], key=lambda k: best[-1][k][0])
        for i in range(n - 1, -1, -1):
            if o != orig[i]:
                cur[i] = swap[cur[i]]
            o = best[i][o][1]
    for i in range(1, n):                                # rule 3
        if ax(i) != "none" and ax(i) == ax(i - 1) and cur[i] == cur[i - 1]:
            cur[i] = flip[cur[i]]
    return [c if e else c.value for c, e in zip(cur, as_enum)]


# ---------------------------------------------------------------------- renderer

def _smootherstep(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (u * (u * 6 - 15) + 10)


def pan_ease(u: float, ramp: float = EASE_RAMP) -> float:
    """Camera-operator ease: speed ramps up with a half-cosine over `ramp` of the
    clip, holds steady, and ramps down the same way.  Zero speed at both ends (no
    abrupt start or stop) with a lower peak-to-mean ratio (1/(1-ramp)) than
    smootherstep (1.875), so the move reads as one steady glide."""
    u = min(max(u, 0.0), 1.0)
    if u > 0.5:
        return 1.0 - pan_ease(1.0 - u, ramp)
    v = 1.0 / (1.0 - ramp)
    if u < ramp:
        return v * (u / 2.0 - ramp / (2.0 * math.pi) * math.sin(math.pi * u / ramp))
    return v * (ramp / 2.0 + (u - ramp))


_pan_ease = pan_ease      # old private name


def render_ken_burns(image, start_rect: Rect, end_rect: Rect, duration_sec: float, fps: int,
                     out_w: int, out_h: int, out_path, crf: int = 16, threads: int = 8,
                     codec_args: Optional[Sequence[str]] = None, pix_fmt: str = "yuv420p") -> Path:
    """Render a Ken Burns clip from an already graded RGB PIL image.

    ``codec_args`` replaces the libx264 encode (and its colour tags) with the caller's ``-c:v`` arguments, e.g. the ProRes
    render intermediate of ``src.render.intermediate``; ``pix_fmt`` is the format the scale step hands the encoder.

    The rect edges are interpolated linearly with a smootherstep ease (so any
    rect containing both end rects' faces contains them on every frame), each
    frame is one sub-pixel bicubic crop-resample from a source pre-scaled so
    the larger rect maps to ~1.3x the output size.  Frames are piped as rawvideo
    rgb24 into libx264 (crf 16, medium, BT.709 tagged yuv420p, no audio).
    """
    from PIL import Image
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = image.convert("RGB")
    big = max(start_rect.w, end_rect.w)
    k = min(1.0, 1.3 * out_w / big)
    if k < 1.0:
        img = img.resize((max(1, round(img.width * k)), max(1, round(img.height * k))), Image.LANCZOS)
    kx, ky = img.width / image.width, img.height / image.height
    n = max(1, int(round(duration_sec * fps)))

    def frame(i: int) -> bytes:
        u = pan_ease(i / (n - 1) if n > 1 else 0.0)
        x0 = (start_rect.x + (end_rect.x - start_rect.x) * u) * kx
        y0 = (start_rect.y + (end_rect.y - start_rect.y) * u) * ky
        w = (start_rect.w + (end_rect.w - start_rect.w) * u) * kx
        h = (start_rect.h + (end_rect.h - start_rect.h) * u) * ky
        # resize(box=) is a sub-pixel float crop + separable bicubic resample
        # (antialiased, SIMD) and ~8x faster than an AFFINE transform.
        x0 = min(max(x0, 0.0), img.width - w)
        y0 = min(max(y0, 0.0), img.height - h)
        return img.resize((out_w, out_h), Image.BICUBIC, box=(x0, y0, x0 + w, y0 + h)).tobytes()

    if codec_args is None:
        codec_args = ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
                      "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{out_w}x{out_h}", "-r", str(fps), "-i", "-", "-an",
           "-vf", f"scale=flags=bicubic+accurate_rnd+full_chroma_int:out_color_matrix=bt709:out_range=tv,format={pix_fmt},setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
           *codec_args, str(out_path)]
    proc = subprocess.Popen(safety.guard_command(cmd), stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        with ThreadPoolExecutor(threads) as ex:
            batch = threads * 2
            for s in range(0, n, batch):
                for fb in ex.map(frame, range(s, min(n, s + batch))):
                    proc.stdin.write(fb)
        proc.stdin.close()
        err = proc.stderr.read().decode()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {err[-600:]}")
    except BaseException:
        proc.kill()
        raise
    return out_path


def render_ken_burns_hdr(image, start_rect: Rect, end_rect: Rect, duration_sec: float, fps: int,
                         out_w: int, out_h: int, out_path, tags, codec_args: Sequence[str], pix_fmt: str, threads: int = 8) -> Path:
    """``render_ken_burns`` for an HDR output (O2): ``image`` is a graded uint16 (H, W, 3) array of the HDR signal, each channel is
    resampled as a 16 bit plane, frames are piped as rgb48le and the encoder gets ``pix_fmt`` with the output's ``tags``
    (``working.Tags``). An HLG signal at 8 bits bands in a sky, so unlike the SDR renderer nothing here is rounded to 8 bits.

    A separate function, not a parameter of ``render_ken_burns``, on purpose: the SDR renderer's source is part of
    ``solver_fingerprint``, so changing it would have moved the key of every still shot of every existing project. The pan maths
    is the same (``pan_ease``, the rect interpolation); the HDR cache keys carry this function's source through ``hdr.fingerprint``."""
    import numpy as np
    from PIL import Image

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    planes = [Image.fromarray(np.ascontiguousarray(image[..., c])) for c in range(3)]     # mode "I;16"
    src_w, src_h = image.shape[1], image.shape[0]
    big = max(start_rect.w, end_rect.w)
    k = min(1.0, 1.3 * out_w / big)
    if k < 1.0:
        planes = [pl.resize((max(1, round(src_w * k)), max(1, round(src_h * k))), Image.LANCZOS) for pl in planes]
    kx, ky = planes[0].width / src_w, planes[0].height / src_h
    n = max(1, int(round(duration_sec * fps)))

    def frame(i: int) -> bytes:
        u = pan_ease(i / (n - 1) if n > 1 else 0.0)
        x0 = (start_rect.x + (end_rect.x - start_rect.x) * u) * kx
        y0 = (start_rect.y + (end_rect.y - start_rect.y) * u) * ky
        w = (start_rect.w + (end_rect.w - start_rect.w) * u) * kx
        h = (start_rect.h + (end_rect.h - start_rect.h) * u) * ky
        x0 = min(max(x0, 0.0), planes[0].width - w)
        y0 = min(max(y0, 0.0), planes[0].height - h)
        rgb = [np.asarray(pl.resize((out_w, out_h), Image.BICUBIC, box=(x0, y0, x0 + w, y0 + h))) for pl in planes]
        return np.ascontiguousarray(np.stack(rgb, axis=-1).astype("<u2")).tobytes()

    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le",
           "-s", f"{out_w}x{out_h}", "-r", str(fps), "-i", "-", "-an",
           "-vf", f"scale=flags=bicubic+accurate_rnd+full_chroma_int:out_color_matrix={tags.matrix}:out_range=tv,format={pix_fmt},{tags.setparams()}",
           *codec_args, str(out_path)]
    proc = subprocess.Popen(safety.guard_command(cmd), stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        with ThreadPoolExecutor(threads) as ex:
            batch = threads * 2
            for s in range(0, n, batch):
                for fb in ex.map(frame, range(s, min(n, s + batch))):
                    proc.stdin.write(fb)
        proc.stdin.close()
        err = proc.stderr.read().decode()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {err[-600:]}")
    except BaseException:
        proc.kill()
        raise
    return out_path


# ------------------------------------------------------------ portrait video (D14)

def portrait_fit_size(src_w: int, src_h: int, out_w: int, out_h: int) -> tuple[int, int]:
    """Even-sized fit-inside dimensions of a source within the output frame; pass
    as `size=` to color.video_grade_filter so grading runs on the small frame."""
    k = min(out_w / src_w, out_h / src_h)
    return (max(2, int(src_w * k) // 2 * 2), max(2, int(src_h * k) // 2 * 2))


def portrait_video_fill_filter(out_w: int, out_h: int, in_label: str = "0:v",
                               out_label: str = "v") -> str:
    """filter_complex fragment: blurred, darkened (~35%) cover-scaled copy behind
    the centred fit-scaled video.  Input/output are yuv420p, output is out_w x out_h.

    Compose AFTER the grade so background and foreground share the look:
        fc = (f"[0:v]{color.video_grade_filter(hlg, size=portrait_fit_size(sw, sh, W, H))}[g];"
              + portrait_video_fill_filter(W, H, "g", "v"))
    The background is blurred at 1/4 resolution (cheap) and scaled up. A frame bigger than 1080p blurs at the 1080p working
    size (480 by 270), so a 4K fill is the same soft wash as the 1080p one and costs no more.
    """
    k = min(1.0, 1920 / out_w, 1080 / out_h)
    bw, bh = max(2, int(out_w * k) // 4 // 2 * 2), max(2, int(out_h * k) // 4 // 2 * 2)
    return (
        f"[{in_label}]split=2[fpbg][fpfg];"
        f"[fpbg]scale={bw}:{bh}:force_original_aspect_ratio=increase,crop={bw}:{bh},"
        f"gblur=sigma=12:steps=2,"
        f"lutyuv=y='val*0.65':u='128+(val-128)*0.85':v='128+(val-128)*0.85',"
        f"scale={out_w}:{out_h}:flags=bicubic,setsar=1[fpbg2];"
        f"[fpfg]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease:flags=lanczos,setsar=1[fpfg2];"
        f"[fpbg2][fpfg2]overlay=(W-w)/2:(H-h)/2:format=yuv420,format=yuv420p[{out_label}]"
    )


def portrait_video_fill_filter_10bit(out_w: int, out_h: int, in_label: str = "0:v", out_label: str = "v") -> str:
    """``portrait_video_fill_filter`` in 10 bits (yuv420p10le in and out), for the HDR output: the blurred, darkened fill behind a
    portrait video, with the same blur and chroma pull on 10 bit code values. An 8-bit fill of an HDR picture would band. A separate
    function so the SDR one's source, which is part of ``solver_fingerprint``, stays as it was.

    The SDR fill multiplies the luma signal by 0.65, which on a gamma 2.2 picture is a light factor of 0.65 ** 2.2 = 0.39 at every level.
    On an HLG signal the same multiplication would dim by a factor that depends on the level (0.24 at 203 nits, 0.36 at signal 0.3), so
    the luma goes through a table instead: the HLG curve to scene light, times the factor that gives display light 0.39 (the BT.2100 OOTF
    is homogeneous of degree 1.2), and back."""
    from src.render import working as W

    k = min(1.0, 1920 / out_w, 1080 / out_h)
    bw, bh = max(2, int(out_w * k) // 4 // 2 * 2), max(2, int(out_h * k) // 4 // 2 * 2)
    s = "clip((val-64)/876,0,1)"
    e = f"if(lt({s},0.5),pow({s},2)/3,(exp(({s}-{W._C})/{W._A})+{W._B})/12)"
    ep = f"({0.65 ** (2.2 / W.HLG_SYSTEM_GAMMA):.6f}*{e})"
    dim = f"64+876*if(lt({ep},{1 / 12:.9f}),sqrt(3*{ep}),{W._A}*log(max(12*{ep}-{W._B},0.000001))+{W._C})"
    return (
        f"[{in_label}]split=2[fpbg][fpfg];"
        f"[fpbg]scale={bw}:{bh}:force_original_aspect_ratio=increase,crop={bw}:{bh},"
        f"gblur=sigma=12:steps=2,"
        f"lutyuv=y='{dim}':u='512+(val-512)*0.85':v='512+(val-512)*0.85',"
        f"scale={out_w}:{out_h}:flags=bicubic,setsar=1[fpbg2];"
        f"[fpfg]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease:flags=lanczos,setsar=1[fpfg2];"
        f"[fpbg2][fpfg2]overlay=(W-w)/2:(H-h)/2:format=yuv420p10,format=yuv420p10le[{out_label}]"
    )


def solver_fingerprint() -> str:
    """Hash of the framing solver and renderer (code and constants), for render cache keys (D13)."""

    h = hashlib.sha256()
    h.update(f"{CACHE_VERSION}|{PACE_CAPS}|{EASE_RAMP}|{MAX_ZOOM}|{PAN_ZOOM}|{FACE_PAD_SIDE}|{FACE_PAD_TOP}|{MIN_FACE_FRAC}|{MIN_FACE_CONFIDENCE}".encode())
    for fn in (solve_ken_burns, render_ken_burns, limit_motion, motion_stats, pan_ease, protected_box, _place, _focus_center, _rect_at_zoom,
               portrait_video_fill_filter, portrait_fit_size):
        h.update(codeid.source(fn).encode())
    return h.hexdigest()[:12]
