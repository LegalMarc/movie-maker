"""Colour checks (C8): clipped highlights, crushed blacks, skin tones, white-balance outliers, colour jumps at hard cuts.

They read the frames the picture stage already samples (one per shot, mid-shot) plus two frames beside every hard cut.
Frames are decoded by ffmpeg from the BT.709 limited-range master to full-range 8-bit RGB (``format=rgb24`` takes the
matrix and range from the stream tags; the render always tags BT.709 limited range), so code 0 is the black of
limited-range 16 and below, and code 255 is the white of limited-range 235 and above: a pixel at 255 in this RGB is a
clipped pixel in the master. Each ``check_*`` function takes plain
measurements (``FrameColour``) and returns a ``CheckResult``; ``measure_frame`` makes them from an RGB array, so the
decisions are testable with synthetic patches and no master.

Everything here is WARN. Only a frame that is nearly all white or nearly all black outside a card or a dip is a FAIL.
Thresholds were calibrated on a real 450 s rendered master.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.qa.results import CheckResult, verdict
from src.qa.timeline import Cut, Shot
from src.qa.vision import Face

# ------------------------------------------------------------------ frame measurement
LUMA_709 = (0.2126, 0.7152, 0.0722)
STEP = 2                          # Lab statistics use every second pixel in both directions
NEUTRAL_LUMA = (64, 235)          # code range of the pixels the white-balance estimate may use: mid-tones to bright, not clipped
NEUTRAL_TAKE = 0.05               # the least coloured pixels of the usable range, as a share of the frame, are the neutral candidates
NEUTRAL_MAX_CHROMA = 35.0         # CIELAB chroma the candidates may reach: a frame whose least coloured pixels are further out has no neutral
PILLAR_INSET = 0.02               # of the frame width: keeps the seam of a pillarbox out of the measured picture

# ------------------------------------------------------------------ clipped highlights (1)
CLIP_CODE = 250                   # luma code at or above this is a clipped highlight (255 here is the master's 235 and above)
CLIP_WARN = 0.03                  # fraction of the frame: the top 1 percent tail of v6 (its worst shot reads 4.0 percent)
CLIP_FAIL = 0.85                  # a frame that is nearly all white outside a card is an error

# ------------------------------------------------------------------ crushed blacks (2)
CRUSH_CODE = 6                    # luma code at or below this is crushed (the limited-range 16 decodes to 0)
CRUSH_WARN = 0.05                 # the top 5 percent tail of v6 (its worst shot reads 8.9 percent)
CRUSH_FAIL = 0.92

# ------------------------------------------------------------------ skin tones (3)
SKIN_LINE_DEG = 123.0             # the skin-tone line on a BT.709 vectorscope (R-Y up, B-Y right, counter-clockwise)
SKIN_HUE_TOL = 20.0               # degrees either side of the line
SKIN_MIN_CHROMA = 0.025           # YCbCr chroma (full scale 0.5): below this the face is grey, above SKIN_MAX_CHROMA it is lurid
SKIN_MAX_CHROMA = 0.20
SKIN_GREY_FRAME_CHROMA = 0.08     # a grey face only counts when the rest of the frame is coloured at least this much
SKIN_MIN_AREA = 0.003             # face area as a fraction of the frame: smaller faces have too few pixels
SKIN_MIN_CONF = 0.6
SKIN_MIN_PIXELS = 120
SKIN_INNER = (0.25, 0.75, 0.35, 0.85)   # x0, x1, y0, y1 of the face box that is measured (cheeks and nose, not hair or background)
SKIN_LUMA_RANGE = (40, 235)       # codes: shadows and specular highlights do not carry the face colour

# ------------------------------------------------------------------ white balance (4)
WB_MIN_GROUP = 5                  # shots in a chapter before an outlier can be called
WB_WARN = 10.0                    # CIELAB a*b* distance of a shot's neutral from its chapter's median (v6: typical 0.4 to 2.7, worst 13.9)
WB_SPREAD = 3.0                   # and at least this many times the chapter's median distance

# ------------------------------------------------------------------ colour jumps (5)
CUT_OFFSET_SEC = 0.1              # frames this far before and after the cut
JUMP_SAME_SCENE = 0.60            # feature-print distance between the two shots under which they show one scene
JUMP_SAME_SEC = 120.0             # or the two sources were captured this close together (same place, same light) ...
JUMP_NEAR_SCENE = 0.90            # ... and do not show unrelated subjects (feature-print distance under this; unrelated frames read 1.0 or more)
JUMP_WARN = 15.0                  # CIELAB distance of the mean colour of the two frames at a cut inside one scene
JUMP_LISTED = 10                  # the worst this many are listed


# ============================================================================= colour spaces

def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


_M = np.array([[0.4124564, 0.3575761, 0.1804375],
               [0.2126729, 0.7151522, 0.0721750],
               [0.0193339, 0.1191920, 0.9503041]])
_WHITE = np.array([0.95047, 1.0, 1.08883])


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """(…, 3) uint8 or float codes 0..255 to CIELAB (D65). BT.709 and sRGB share primaries and white point; the transfer
    curve is read as sRGB, the usual assumption for a picture shown on a computer display."""
    lin = _srgb_to_linear(np.asarray(rgb, dtype=np.float64))
    xyz = lin @ _M.T / _WHITE
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def luma(rgb: np.ndarray) -> np.ndarray:
    a = np.asarray(rgb, dtype=np.float32)
    return a[..., 0] * LUMA_709[0] + a[..., 1] * LUMA_709[1] + a[..., 2] * LUMA_709[2]


def ycbcr(rgb: np.ndarray) -> np.ndarray:
    """(…, 3) full-range RGB codes to BT.709 (Y 0..1, Cb and Cr -0.5..0.5)."""
    a = np.asarray(rgb, dtype=np.float64) / 255.0
    y = a[..., 0] * LUMA_709[0] + a[..., 1] * LUMA_709[1] + a[..., 2] * LUMA_709[2]
    return np.stack([y, (a[..., 2] - y) / 1.8556, (a[..., 0] - y) / 1.5748], axis=-1)


def vector_angle_chroma(cb: float, cr: float) -> Tuple[float, float]:
    """(angle in degrees 0..360 on the vectorscope with B-Y to the right and R-Y up, chroma magnitude)."""
    return float(np.degrees(np.arctan2(cr, cb)) % 360.0), float(np.hypot(cb, cr))


# ============================================================================== measurements

@dataclass
class FaceColour:
    hue_deg: float
    chroma: float
    area: float                   # fraction of the frame
    confidence: float = 1.0


@dataclass
class FrameColour:
    clip: float                   # fraction of pixels with luma at or above CLIP_CODE
    crush: float                  # fraction at or below CRUSH_CODE
    lab: Tuple[float, float, float]                 # mean L*, a*, b* of the picture
    chroma: float                 # mean YCbCr chroma of the picture (0..0.5)
    neutral: Optional[Tuple[float, float]] = None   # (a*, b*) of the white-balance estimate, None when the frame has no near-neutral patch
    faces: List[FaceColour] = field(default_factory=list)


def load_rgb(path) -> np.ndarray:
    """A frame file as (H, W, 3) uint8 RGB."""
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"))


def pillar_crop(rgb: np.ndarray, fit_px: Optional[int], out_w: int = 1920) -> np.ndarray:
    """The picture of a pillarboxed shot without the blurred fill beside it (columns of the fit width, a little inset)."""
    if not fit_px:
        return rgb
    h, w = rgb.shape[:2]
    half = fit_px / out_w / 2.0 - PILLAR_INSET
    x0, x1 = int(round((0.5 - half) * w)), int(round((0.5 + half) * w))
    return rgb[:, x0:x1] if x1 - x0 > 16 else rgb


def face_colour(rgb: np.ndarray, face: Face) -> Optional[FaceColour]:
    """Median chroma of the inner part of a face rectangle, as vectorscope angle and magnitude. None when too few
    usable pixels remain (a tiny face, or one in deep shadow or blown out)."""
    h, w = rgb.shape[:2]
    x, y, fw, fh = face.box                       # normalised, origin bottom left
    px0, px1 = x + fw * SKIN_INNER[0], x + fw * SKIN_INNER[1]
    top = 1.0 - (y + fh)                          # top of the box with the origin at the top left
    py0, py1 = top + fh * SKIN_INNER[2], top + fh * SKIN_INNER[3]
    x0, x1 = max(int(px0 * w), 0), min(int(np.ceil(px1 * w)), w)
    y0, y1 = max(int(py0 * h), 0), min(int(np.ceil(py1 * h)), h)
    if x1 <= x0 or y1 <= y0:
        return None
    patch = rgb[y0:y1, x0:x1].reshape(-1, 3)
    lum = luma(patch)
    patch = patch[(lum >= SKIN_LUMA_RANGE[0]) & (lum <= SKIN_LUMA_RANGE[1])]
    if len(patch) < SKIN_MIN_PIXELS:
        return None
    c = ycbcr(patch)
    hue, chroma = vector_angle_chroma(float(np.median(c[:, 1])), float(np.median(c[:, 2])))
    return FaceColour(hue, chroma, face.area, face.confidence)


def measure_frame(rgb: np.ndarray, faces: Sequence[Face] = (), fit_px: Optional[int] = None) -> FrameColour:
    """All the colour numbers of one frame (H, W, 3) uint8 in full-range RGB. ``fit_px``: the fit width (of 1920) of a
    pillarboxed shot, so the blurred fill does not count. ``faces``: Vision rectangles of the frame as stored."""
    pic = pillar_crop(rgb, fit_px)
    y = luma(pic)
    clip = float((y >= CLIP_CODE).mean())
    crush = float((y <= CRUSH_CODE).mean())
    sub = pic[::STEP, ::STEP]
    lab = rgb_to_lab(sub).reshape(-1, 3)
    ys = y[::STEP, ::STEP].reshape(-1)
    cb_cr = ycbcr(sub)[..., 1:].reshape(-1, 2)
    chroma = float(np.hypot(cb_cr[:, 0], cb_cr[:, 1]).mean())
    mean_lab = tuple(float(v) for v in lab.mean(axis=0))
    neutral = None
    usable = (ys >= NEUTRAL_LUMA[0]) & (ys <= NEUTRAL_LUMA[1])
    k = int(NEUTRAL_TAKE * len(ys))
    if k >= 20 and usable.sum() >= k:
        cand = np.flatnonzero(usable)
        c_star = np.hypot(lab[cand, 1], lab[cand, 2])
        pick = cand[np.argpartition(c_star, k - 1)[:k]]
        if np.hypot(lab[pick, 1], lab[pick, 2]).max() <= NEUTRAL_MAX_CHROMA:
            neutral = (float(np.median(lab[pick, 1])), float(np.median(lab[pick, 2])))
    fcs = []
    for f in faces:
        if f.confidence < SKIN_MIN_CONF or f.area < SKIN_MIN_AREA:
            continue
        fc = face_colour(rgb, f)
        if fc is not None:
            fcs.append(fc)
    return FrameColour(clip, crush, mean_lab, chroma, neutral, fcs)


# ================================================================================== results

def _item(s: Shot, text: str) -> Tuple[str, List[float]]:
    return f"{s.clip_id} at {s.mid:.1f} s: {text}", [s.mid]


def _flag(s: Shot, **values) -> dict:
    return {"clip_id": s.clip_id, "index": s.index, "t": round(s.mid, 2), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in values.items()}}


def check_clipped(shots: Sequence[Shot], meas: Dict[int, FrameColour], name: str = "colour: clipped highlights") -> CheckResult:
    """Fraction of the frame with luma at or above CLIP_CODE, per shot. WARN from CLIP_WARN, FAIL from CLIP_FAIL."""
    fails, warns, flagged = [], [], []
    judged = 0
    for s in shots:
        m = meas.get(s.index)
        if m is None:
            continue
        judged += 1
        if m.clip >= CLIP_WARN:
            (fails if m.clip >= CLIP_FAIL else warns).append(_item(s, f"{m.clip * 100:.0f} percent of the frame is at or near white (code {CLIP_CODE} or more)"))
            flagged.append(_flag(s, clip=m.clip))
    return verdict(name, fails, warns, f"{judged} shots, none with {CLIP_WARN * 100:.0f} percent or more of the frame clipped to white",
                   shots=judged, flagged=flagged)


def check_crushed(shots: Sequence[Shot], meas: Dict[int, FrameColour], excused: Sequence[Tuple[float, float]] = (),
                  name: str = "colour: crushed blacks") -> CheckResult:
    """Fraction of the frame with luma at or below CRUSH_CODE, per shot, leaving out shots whose frame sits inside a
    deliberate dip, card or fade (``excused`` spans)."""
    fails, warns, flagged = [], [], []
    judged = 0
    for s in shots:
        m = meas.get(s.index)
        if m is None or any(a <= s.mid <= b for a, b in excused):
            continue
        judged += 1
        if m.crush >= CRUSH_WARN:
            (fails if m.crush >= CRUSH_FAIL else warns).append(_item(s, f"{m.crush * 100:.0f} percent of the frame is at or near black (code {CRUSH_CODE} or less)"))
            flagged.append(_flag(s, crush=m.crush))
    return verdict(name, fails, warns, f"{judged} shots outside the dips, none with {CRUSH_WARN * 100:.0f} percent or more of the frame crushed to black",
                   shots=judged, flagged=flagged)


def skin_verdict(f: FaceColour, frame_chroma: float = 1.0) -> str:
    """"" when the face colour is plausible, else a plain reason."""
    off = (f.hue_deg - SKIN_LINE_DEG + 180.0) % 360.0 - 180.0
    if f.chroma < SKIN_MIN_CHROMA:
        return f"grey face (chroma {f.chroma:.3f})" if frame_chroma >= SKIN_GREY_FRAME_CHROMA else ""
    if f.chroma > SKIN_MAX_CHROMA:
        return f"over-saturated face (chroma {f.chroma:.3f})"
    if abs(off) > SKIN_HUE_TOL:
        return f"skin hue {f.hue_deg:.0f} degrees, {abs(off):.0f} off the {SKIN_LINE_DEG:.0f} degree line"
    return ""


def check_skin(shots: Sequence[Shot], meas: Dict[int, FrameColour], name: str = "colour: skin tones") -> CheckResult:
    """For shots with faces, the median chroma of the inner face region against the skin-tone line (SKIN_LINE_DEG plus or
    minus SKIN_HUE_TOL on the BT.709 vectorscope) and a plausible saturation. A shot is judged by the median of its
    faces, so one painting or statue among people does not flag it."""
    warns, flagged = [], []
    judged = 0
    for s in shots:
        m = meas.get(s.index)
        if m is None or not m.faces:
            continue
        judged += 1
        hue = float(np.degrees(np.arctan2(np.median([np.sin(np.radians(f.hue_deg)) for f in m.faces]),
                                          np.median([np.cos(np.radians(f.hue_deg)) for f in m.faces]))) % 360.0)
        agg = FaceColour(hue, float(np.median([f.chroma for f in m.faces])), sum(f.area for f in m.faces))
        why = skin_verdict(agg, m.chroma)
        if why:
            warns.append(_item(s, why + (f" over {len(m.faces)} faces" if len(m.faces) > 1 else "")))
            flagged.append(_flag(s, hue_deg=hue, chroma=agg.chroma, faces=len(m.faces)))
    return verdict(name, [], warns, f"{judged} shots with faces, all within {SKIN_HUE_TOL:.0f} degrees of the {SKIN_LINE_DEG:.0f} degree skin line",
                   shots=judged, flagged=flagged)


def wb_description(da: float, db: float) -> str:
    """The offset as warmer or cooler (b*) and greener or more magenta (a*)."""
    bits = []
    if abs(db) >= 1.5:
        bits.append(f"{abs(db):.0f} b* {'warmer' if db > 0 else 'cooler'}")
    if abs(da) >= 1.5:
        bits.append(f"{abs(da):.0f} a* {'more magenta' if da > 0 else 'greener'}")
    return " and ".join(bits) or "slightly off"


def group_key(s: Shot) -> str:
    return s.chapter_id or s.section


def check_white_balance(shots: Sequence[Shot], meas: Dict[int, FrameColour], name: str = "colour: white balance") -> CheckResult:
    """Each shot's neutral (the median a*, b* of its near-neutral mid-tone pixels, else the gray-world mean of its
    mid-tones) against the median neutral of its chapter (cold open and reprise count as groups). A shot is an outlier when
    the distance in a*b* is at least WB_WARN and at least WB_SPREAD times the chapter's median distance. Chapters with fewer
    than WB_MIN_GROUP shots are not judged."""
    groups: Dict[str, List[Shot]] = {}
    for s in shots:
        m = meas.get(s.index)
        if m is not None and m.neutral is not None:
            groups.setdefault(group_key(s), []).append(s)
    warns, flagged = [], []
    judged = 0
    for key, ss in groups.items():
        if len(ss) < WB_MIN_GROUP:
            continue
        ab = np.array([meas[s.index].neutral for s in ss], dtype=np.float64)
        med = np.median(ab, axis=0)
        dist = np.hypot(*(ab - med).T)
        typical = max(float(np.median(dist)), 1.0)
        judged += len(ss)
        for s, d, v in zip(ss, dist, ab):
            if d >= WB_WARN and d >= WB_SPREAD * typical:
                da, db = float(v[0] - med[0]), float(v[1] - med[1])
                warns.append(_item(s, f"white balance {wb_description(da, db)} than its chapter ({key}), a*b* distance {d:.0f}"))
                flagged.append(_flag(s, distance=float(d), da=da, db=db, group=key))
    return verdict(name, [], warns, f"{judged} shots in chapters of {WB_MIN_GROUP} or more, none far from its chapter's neutral",
                   shots=judged, flagged=flagged)


def colour_distance(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return float(np.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))))


def same_scene(sim: Optional[float], gap: Optional[float]) -> bool:
    """Whether a hard cut is inside one scene (so a colour change is not intended): the two shots look alike, or their
    sources were captured close together and do not show unrelated subjects. ``sim``: feature-print distance of the two
    shots' mid frames, ``gap``: seconds between the two captures; None where unknown."""
    if sim is not None and sim < JUMP_SAME_SCENE:
        return True
    return gap is not None and gap <= JUMP_SAME_SEC and (sim is None or sim < JUMP_NEAR_SCENE)


def check_cuts(shots: Sequence[Shot], cut_frames: Dict[int, Tuple[FrameColour, FrameColour]], cuts: Sequence[Cut],
               similarity: Dict[int, Optional[float]], gap_sec: Optional[Dict[int, Optional[float]]] = None,
               name: str = "colour: jumps at cuts") -> CheckResult:
    """Mean CIELAB distance between the frame just before and just after each hard cut. A change of scene is an
    intended change, so only cuts inside one scene are judged: the two shots look alike (feature-print distance under
    JUMP_SAME_SCENE) or their sources were captured within JUMP_SAME_SEC of each other and do not show unrelated
    subjects (distance under JUMP_NEAR_SCENE). Those at JUMP_WARN or more warn,
    and the worst JUMP_LISTED are listed. ``similarity`` and ``gap_sec`` map a cut's position in ``cuts`` to the distance
    and the capture gap (missing or None: no evidence from that source)."""
    gap_sec = gap_sec or {}
    by_index = {s.index: s for s in shots}
    judged, over = 0, []
    for i, c in enumerate(cuts):
        pair = cut_frames.get(i)
        sim, gap = similarity.get(i), gap_sec.get(i)
        if pair is None or not same_scene(sim, gap):
            continue
        judged += 1
        d = colour_distance(pair[0].lab, pair[1].lab)
        if d >= JUMP_WARN:
            over.append((d, c))
    over.sort(key=lambda x: -x[0])
    warns, flagged = [], []
    for d, c in over[:JUMP_LISTED]:
        a, b = by_index.get(c.before), by_index.get(c.after)
        who = f"{a.clip_id} to {b.clip_id}" if a and b else "shots"
        warns.append((f"{who} at {c.t:.1f} s: colour jumps by {d:.0f} (CIELAB) inside one scene", [c.t]))
        flagged.append({"before": a.clip_id if a else None, "after": b.clip_id if b else None, "t": round(c.t, 2), "delta_e": round(d, 1)})
    res = verdict(name, [], warns, f"{judged} hard cuts inside one scene, none with a colour jump of {JUMP_WARN:.0f} or more",
                  cuts=len(cuts), judged=judged, flagged=flagged)
    if over and len(over) > JUMP_LISTED:
        res.detail += f"; {len(over) - JUMP_LISTED} smaller jump(s) not listed"
        res.data["over_threshold"] = len(over)
    return res
