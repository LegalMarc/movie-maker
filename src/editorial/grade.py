"""The Grade tab's data (C7): for each shot of a run, a before and an after picture, three scopes, the automatic correction
and its reasons, and what the page needs to preview a manual grade in the browser.

Written by ``movie-maker review export`` into ``review/media/grade/`` and ``snapshot["grade"]``. The page (``app/index.html``,
the Grade tab) reads them; nothing here changes a render.

What is computed for one shot
-----------------------------
* The *encoded frame*: the middle frame of the shot's source range (a video) or the developed still (a photo), at a long side of
  ``IMG_SIDE`` pixels, taken through its input transform into the log-encoded working space (``render.working``, C9). The same
  pixels the C1 measurement reads. Photos and video arrive in one space, so the page needs no input transform.
* ``before``: that frame through the look (and the chapter's mood) only. No automatic correction, no grade.
* ``after``: the frame through the shot's current correction (C1 automatic correction from the measurement cache, plus the
  manual grade in ``review/decisions.json`` and the edit database), the look and the mood, and the grade's saturation. This is
  the render's own arithmetic (``correction.shaper_table`` and ``apply_shaper``, the lattice with tetrahedral interpolation, ``apply_saturation``), on a
  small full-frame picture, so it shows the whole source frame and not the framing crop of the film.
* Three scopes of ``after``: a luma waveform, a vectorscope (skin-tone line at ``SKIN_LINE_DEG`` and the 75 percent colour
  targets) and a false-colour exposure map (bands in ``BANDS``). They are numpy; the page draws the same three from the same
  definitions, live, while a slider moves (``tests/test_grade.py`` runs both and compares the counts).
* The automatic correction: gains, exposure, confidence and the reasons C1 recorded.
* C8 colour warnings: from the run's film QA report when one sits next to the master, else the same C8 functions on the
  ``after`` frame (clipped highlights, crushed blacks, white-balance outliers within a chapter).

For the browser the page needs the encoded pixels and the lattice, not the finished picture: exposure and white balance are gains
in working-space light *before* the look, so they cannot be applied to a graded JPEG with the same result. The encoded frame goes
out as a lossless PNG inside a small script (``sig_*.js``, a data URI, so a page opened from disk can read its pixels), and each
lattice (one for the plain look, one per mood in use, 97 points a side) goes out once as 16-bit data in a script (``lut_*.js``). Both load when the Grade tab opens a
shot. Everything is cached by what it depends on, so a second export of an unchanged project does nothing.
"""
from __future__ import annotations

from src.core import codeid

import base64
import glob
import hashlib
import os
import io
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.render import color, correction as C, correction_measure as CM, mood as moodlib, working as W

logger = logging.getLogger(__name__)

GRADE_EXPORT_VERSION = 1
SUBDIR = Path("media") / "grade"
IMG_SIDE = CM.FRAME_SIDE            # long side of every exported picture
OUTPUT = color.DEFAULT_OUTPUT       # the Grade tab previews the SDR master (``sdr709``), whatever other outputs the project delivers (O2)
JPEG_QUALITY = 90                   # the displayed pictures (4:4:4)
# The encoded frame is the page's pixel source and goes out as a lossless 8-bit PNG: a JPEG of an HLG-coded frame moves the finished
# picture by a mean of 2 CIELAB units (the look table amplifies the shadows), 8-bit rounding alone by 0.4.

# ------------------------------------------------------------------ scopes (shared with the page)

WAVE_COLS = 256                     # waveform: image columns are binned into this many
VEC_SIZE = 256                      # vectorscope: square, centre at VEC_SIZE / 2
VEC_SCALE = 240.0                   # pixels per unit of Cb or Cr (0.5 reaches the outer ring)
SKIN_LINE_DEG = 123.0               # the C8 skin-tone line (qa.colour.SKIN_LINE_DEG)
SKIN_TOL_DEG = 20.0
TARGET_LEVEL = 0.75                 # 75 percent colour bars
BARS = (("R", (1, 0, 0)), ("Mg", (1, 0, 1)), ("B", (0, 0, 1)), ("Cy", (0, 1, 1)), ("G", (0, 1, 0)), ("Yl", (1, 1, 0)))
#: false-colour bands over the luma code (0 to 255) of the finished picture: name, first code, last code, display colour. The
#: skin band is where a lit face usually sits on a display-referred picture; it is a luma guide, not a face finder.
BANDS = (("crushed", 0, 6, (88, 28, 140)), ("under", 7, 60, (40, 96, 200)), ("mid", 61, 139, (128, 128, 128)),
         ("skin range", 140, 200, (232, 150, 160)), ("over", 201, 249, (240, 190, 40)), ("clipped", 250, 255, (230, 30, 30)))
LUMA_W = (0.2126, 0.7152, 0.0722)


def _qa():
    from src.qa import colour
    return colour


def scope_config() -> dict:
    """The scope definitions the page uses, so Python and JavaScript draw from one set of numbers."""
    targets = []
    for name, rgb in BARS:
        r, g, b = (TARGET_LEVEL * v for v in rgb)
        y = LUMA_W[0] * r + LUMA_W[1] * g + LUMA_W[2] * b
        targets.append({"name": name, "cb": (b - y) / 1.8556, "cr": (r - y) / 1.5748})
    return {"wave_cols": WAVE_COLS, "vec_size": VEC_SIZE, "vec_scale": VEC_SCALE, "skin_deg": SKIN_LINE_DEG, "skin_tol": SKIN_TOL_DEG,
            "targets": targets, "bands": [{"name": n, "lo": lo, "hi": hi, "rgb": list(c)} for n, lo, hi, c in BANDS],
            "luma": list(LUMA_W), "clip_code": 250, "crush_code": 6, "clip_warn": _qa().CLIP_WARN, "crush_warn": _qa().CRUSH_WARN}


def luma_codes(rgb8: np.ndarray) -> np.ndarray:
    """Integer luma code 0..255 of an 8-bit RGB array: floor(Y + 0.5) with Rec.709 weights, summed in the order the page uses."""
    a = rgb8.astype(np.float64)
    y = a[..., 0] * LUMA_W[0] + a[..., 1] * LUMA_W[1] + a[..., 2] * LUMA_W[2]
    return np.clip(np.floor(y + 0.5), 0, 255).astype(np.int64)


def waveform_hist(rgb8: np.ndarray, cols: int = WAVE_COLS) -> np.ndarray:
    """(256, cols) pixel counts: row = luma code, column = the image column binned to ``cols`` (x * cols // width)."""
    h, w = rgb8.shape[:2]
    xb = (np.arange(w, dtype=np.int64) * cols) // w
    idx = luma_codes(rgb8) * cols + xb[None, :]
    return np.bincount(idx.ravel(), minlength=256 * cols).reshape(256, cols)


def vector_hist(rgb8: np.ndarray, size: int = VEC_SIZE, scale: float = VEC_SCALE) -> np.ndarray:
    """(size, size) pixel counts on the vectorscope: Cb to the right, Cr up, centre at size / 2, ``scale`` pixels per unit."""
    a = rgb8.astype(np.float64) / 255.0
    y = a[..., 0] * LUMA_W[0] + a[..., 1] * LUMA_W[1] + a[..., 2] * LUMA_W[2]
    cb, cr = (a[..., 2] - y) / 1.8556, (a[..., 0] - y) / 1.5748
    c = size / 2
    x = np.clip(np.floor(c + cb * scale + 0.5), 0, size - 1).astype(np.int64)
    r = np.clip(np.floor(c - cr * scale + 0.5), 0, size - 1).astype(np.int64)
    return np.bincount((r * size + x).ravel(), minlength=size * size).reshape(size, size)


def band_index(codes: np.ndarray) -> np.ndarray:
    """Index into ``BANDS`` of each luma code."""
    out = np.zeros(codes.shape, dtype=np.int64)
    for i, (_, lo, hi, _) in enumerate(BANDS):
        out[(codes >= lo) & (codes <= hi)] = i
    return out


def _alpha(counts: np.ndarray, per_pixel: float) -> np.ndarray:
    return 1.0 - np.exp(-counts * per_pixel)


def draw_waveform(hist: np.ndarray, n_pixels: int) -> "Image.Image":
    """Luma waveform: white at the top, black at the bottom, one column per bin. Brightness grows with the pixel count."""
    from PIL import Image
    a = _alpha(hist, 40.0 * WAVE_COLS / max(n_pixels, 1))      # row index = luma code
    img = np.zeros((256, hist.shape[1], 3), dtype=np.float64) + 14.0
    for pct in (0, 25, 50, 75, 100):                            # graticule at 0, 25, 50, 75 and 100 percent
        img[int(round(pct * 2.55)), :, :] = (58, 62, 70)
    glow = np.array([60.0, 235.0, 120.0])
    img = img * (1 - a[..., None]) + glow * a[..., None]
    return Image.fromarray(np.clip(np.rint(img[::-1]), 0, 255).astype(np.uint8), "RGB")


def draw_vectorscope(hist: np.ndarray, n_pixels: int) -> "Image.Image":
    from PIL import Image, ImageDraw
    size = hist.shape[0]
    a = _alpha(hist, 2000.0 / max(n_pixels, 1))
    base = Image.new("RGB", (size, size), (14, 14, 18))
    d = ImageDraw.Draw(base)
    c = size / 2
    for rr in (0.5, 0.25):
        d.ellipse([c - rr * VEC_SCALE, c - rr * VEC_SCALE, c + rr * VEC_SCALE, c + rr * VEC_SCALE], outline=(58, 62, 70))
    d.line([(0, c), (size, c)], fill=(44, 48, 54))
    d.line([(c, 0), (c, size)], fill=(44, 48, 54))
    for off, col in ((0.0, (232, 150, 160)), (-SKIN_TOL_DEG, (110, 78, 84)), (SKIN_TOL_DEG, (110, 78, 84))):
        t = np.radians(SKIN_LINE_DEG + off)
        d.line([(c, c), (c + 0.5 * VEC_SCALE * np.cos(t), c - 0.5 * VEC_SCALE * np.sin(t))], fill=col, width=1)
    for tg in scope_config()["targets"]:
        x, y = c + tg["cb"] * VEC_SCALE, c - tg["cr"] * VEC_SCALE
        d.rectangle([x - 5, y - 5, x + 5, y + 5], outline=(150, 154, 160))
        d.text((x + 7, y - 5), tg["name"], fill=(120, 124, 130))
    arr = np.asarray(base, dtype=np.float64)
    glow = np.array([60.0, 235.0, 120.0])
    arr = arr * (1 - a[..., None]) + glow * a[..., None]
    return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), "RGB")


def draw_false_colour(rgb8: np.ndarray) -> "Image.Image":
    from PIL import Image
    idx = band_index(luma_codes(rgb8))
    pal = np.array([c for _, _, _, c in BANDS], dtype=np.float64)
    # the mid band keeps a dim copy of the picture so the map still reads as a picture
    lum = luma_codes(rgb8)[..., None].astype(np.float64)
    out = pal[idx]
    mid = idx == 2
    out[mid] = (out[mid] * 0.35 + lum[mid] * 0.65)
    return Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8), "RGB")


# ------------------------------------------------------------------ rendering a frame the way the film does

def render_frame(enc: np.ndarray, corr: Optional[C.Correction], lut: np.ndarray) -> np.ndarray:
    """Encoded working space (H, W, 3) float 0..1 (``working.encode``) -> 8-bit RGB: the shot's shaper, the lattice (look and mood
    baked in, tetrahedral interpolation), the manual saturation. A clip's highlight curve (C6) is its own table in between. ``lut`` is the (n, n, n, 3) lattice of ``color.read_cube``. No
    dither, so two calls agree to the code."""
    x = np.asarray(enc, dtype=np.float32)
    if C.has_table(corr):
        x = C.apply_shaper(x, C.shaper_table(corr).astype(np.float32))
    if C.has_tone(corr, OUTPUT):              # C6: the clip's highlight curve, a 49-point table between the shaper and the lattice
        x = C.apply_tone_table(x, corr.tone)
    out = color._apply_lut_tetrahedral(np.ascontiguousarray(x, dtype=np.float32), lut)
    if corr is not None:
        out = C.apply_saturation(out, corr.saturation)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def pack_lut(lut: np.ndarray) -> str:
    """The (n, n, n, 3) table as base64 of little-endian uint16 in [b][g][r] order, the page's format."""
    q = np.clip(np.rint(np.asarray(lut, dtype=np.float64) * 65535.0), 0, 65535).astype("<u2")
    return base64.b64encode(q.tobytes()).decode("ascii")


def _png_bytes(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG", compress_level=6)
    return buf.getvalue()


# ------------------------------------------------------------------ the shots

@dataclass
class ShotIn:
    """One shot of the run as the export needs it."""
    clip_id: str
    asset_id: str
    group: str
    path: str
    media_type: str                 # video | photo
    src_in: float
    src_out: float
    duration: float
    speed: float = 1.0
    ord: int = 0

    def clip(self):
        from src.core.models import MediaType, TimelineClip
        video = self.media_type == "video"
        return TimelineClip(clip_id=self.clip_id, asset_id=self.asset_id, source_path=self.path,
                            media_type=MediaType.VIDEO if video else MediaType.PHOTO, source_in_sec=self.src_in, source_out_sec=self.src_out,
                            duration_sec=self.duration, speed=self.speed)


def shots_from_rows(rows: Sequence[dict]) -> List[ShotIn]:
    """``ShotIn`` of the run's rows (``shots`` joined with the asset's path); a missing source is left out."""
    out = []
    for r in rows:
        p = r.get("path")
        if not p or not Path(p).exists():
            continue
        extra = r.get("extra") or {}
        speed = float(extra.get("speed") or 1.0)
        out.append(ShotIn(r["clip_id"], r["asset_id"], r["group_id"], p, "video" if r["media_type"] == "video" else "photo",
                          float(r["src_in"] or 0.0), float(r["src_out"] or 0.0), float(r["duration"] or 0.0), speed, int(r["ord"])))
    return out


def _safe(s: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def _h(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(str(p).encode())
        h.update(b"\x1f")
    return h.hexdigest()[:10]


def frame_code() -> str:
    """Hash of the code that reads the signal frame, so changing the reader re-makes the pixel source."""
    h = hashlib.sha256(f"{GRADE_EXPORT_VERSION}|{IMG_SIDE}|png".encode())
    for fn in (CM.read_video_frames, CM.frame_times, color.still_encoded, color._pil_encoded, color._array16_encoded, color._decode_rows, color.input_hlg, color.input_sdr):
        h.update(codeid.source(fn).encode())
    return h.hexdigest()[:10]


def code_signature() -> str:
    """Hash of the code that draws the exported files, so changing a scope or the renderer re-makes them."""
    h = hashlib.sha256(f"{GRADE_EXPORT_VERSION}|{IMG_SIDE}|{JPEG_QUALITY}|{WAVE_COLS}|{VEC_SIZE}|{VEC_SCALE}|{BANDS}|{BARS}".encode())
    for fn in (luma_codes, waveform_hist, vector_hist, band_index, draw_waveform, draw_vectorscope, draw_false_colour, render_frame, scope_config, _alpha, auto_parts):
        h.update(codeid.source(fn).encode())
    return h.hexdigest()[:10]


def lut_key(look: str, mood) -> str:
    """Name of the lattice for a resolved mood (None for none): the page's key for it. Photos and video share one lattice (C9)."""
    return f"grade_{color.output_fingerprint(look, OUTPUT)}" + (f"_m{moodlib.fingerprint(mood)}" if mood is not None and not mood.is_identity() else "")


def lut_table(look: str, mood) -> np.ndarray:
    """The (n, n, n, 3) lattice of this look and mood, indexed [b][g][r]."""
    return color._grade_lut(look, mood, OUTPUT)


def _signal_frame(s: ShotIn, probe: Callable, load_still: Callable) -> Tuple[np.ndarray, bool]:
    """(frame in the encoded working space, is_hlg) of the middle of the shot's source range: what the correction measurement reads."""
    src = Path(s.path)
    if s.media_type == "video":
        info = probe(src)
        t = CM.frame_times(s.src_in, s.duration, s.speed)[1]
        frames = CM.read_video_frames(src, [t], info)
        if not frames:
            raise RuntimeError("the frame could not be read")
        return frames[0], bool(info["hlg"])
    return color.still_encoded(load_still(src), IMG_SIDE), False


def auto_parts(auto: Optional[C.Auto], spec: C.CorrectionSpec, mood: bool) -> Optional[dict]:
    """What the page needs of the measured correction to resolve a shot's grade itself (``correction.resolve``, ported to the page): the
    white-balance gain at the project's strength (and the mood's half), the exposure with and without the curve, the measured highlight
    curve ``(knee, strength, lift)`` and the project strength."""
    if auto is None:
        return None
    share = spec.strength * (C.MOOD_WB_FACTOR if mood else 1.0)
    return {"wb_gain": [round(x, 9) for x in C.power_wb(auto.wb, share)], "ev": auto.ev, "ev_plain": auto.ev_plain,
            "tone": None if auto.tone is None else list(auto.tone), "strength": spec.strength}


def _auto_gain(auto: Optional[C.Auto], spec: C.CorrectionSpec, mood: bool) -> Tuple[float, float, float]:
    """The scene-linear gain the automatic correction alone amounts to (what ``resolve`` makes of it with no grade)."""
    c = C.resolve(auto, spec, None, mood=mood, output=OUTPUT) if auto is not None else None
    return (1.0, 1.0, 1.0) if c is None else c.gain


def _warnings_from_report(master: Optional[str]) -> Optional[Dict[str, List[dict]]]:
    """{clip id: [{check, text}]} from the film QA report next to a master, or None when there is none."""
    if not master:
        return None
    p = Path(master).with_name(Path(master).stem + ".qa.json")
    try:
        doc = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    out: Dict[str, List[dict]] = {}
    for chk in doc.get("checks") or []:
        name = str(chk.get("name", ""))
        if not name.startswith("colour:"):
            continue
        data = chk.get("data") or {}
        items = data.get("items") or []
        for n, f in enumerate(data.get("flagged") or []):
            if isinstance(f, dict) and f.get("clip_id"):
                out.setdefault(f["clip_id"], []).append({"check": name.replace("colour: ", ""), "text": items[n] if n < len(items) else name})
    return out


def own_warnings(rows: Sequence[Tuple[ShotIn, np.ndarray]]) -> Dict[str, List[dict]]:
    """C8 (clipped highlights, crushed blacks, white-balance outliers within a chapter) on the exported ``after`` frames."""
    from src.qa import colour as Q
    from src.qa.timeline import Shot
    meas, shots = {}, []
    for n, (s, rgb8) in enumerate(rows):
        shots.append(Shot(s.clip_id, s.asset_id, s.path, s.media_type, "chapter", s.group, 0.0, 1.0, 0.5, s.src_in, s.src_out, s.speed, "static", False, False, n))
        meas[n] = Q.measure_frame(rgb8)
    out: Dict[str, List[dict]] = {}
    for fn, text in ((Q.check_clipped, lambda f: f"{f['clip'] * 100:.0f} percent of the frame is at or near white"),
                     (Q.check_crushed, lambda f: f"{f['crush'] * 100:.0f} percent of the frame is at or near black"),
                     (Q.check_white_balance, lambda f: f"white balance {Q.wb_description(f['da'], f['db'])} than its chapter ({f['group']})")):
        res = fn(shots, meas)
        for f in (res.data or {}).get("flagged") or []:
            out.setdefault(f["clip_id"], []).append({"check": res.name.replace("colour: ", ""), "text": text(f)})
    return out


# ------------------------------------------------------------------ the export

def prune_dir(out: Path, keep: Set[str]) -> None:
    """Delete the files of ``out / media / grade`` that no exported run names."""
    gdir = Path(out) / SUBDIR
    for f in (gdir.iterdir() if gdir.is_dir() else ()):
        if f.is_file() and f.name not in keep:
            f.unlink()


def export_grade(shots: Sequence[ShotIn], root: Path, out: Path, cache_dir: Path, master: Optional[str] = None,
                 say: Callable[[str], None] = print, jobs: int = 2, measure: bool = True, keep: Optional[Set[str]] = None, prune: bool = True) -> dict:
    """Write the Grade tab's files under ``out / media / grade`` and return the ``snapshot["grade"]`` block.

    ``shots``: the run's shots. ``root``: the project (story.yaml, decisions). ``cache_dir``: where the render caches the C1
    measurements (``<cache>/correction``). ``jobs``: shots handled at once (each may run one ffmpeg). ``measure``: measure
    shots whose C1 record is missing (a few source seeks each); false leaves them without automatic values.
    ``keep`` and ``prune``: with ``prune`` false the files no shot refers to are left alone and every name this run refers to is added to ``keep``,
    so a caller exporting several runs into one folder prunes once with the union (``prune_dir``); one run's prune would delete another's files."""
    from src.core.manifest import ProjectManifest
    from src.editorial.overrides import load_overrides
    from src.render.assembler import STILL_MAX_SIDE, probe_video
    from src.ingest import raw

    t0 = time.time()
    gdir = Path(out) / SUBDIR
    gdir.mkdir(parents=True, exist_ok=True)
    manifest = ProjectManifest.load(root)
    look = manifest.look
    spec = C.settings(manifest)
    grades = {aid: C.Grade.model_validate(g) for aid, g in load_overrides(root).grades().items()}
    chapter_mood = moodlib.chapter_moods(manifest)
    overrides = getattr(manifest, "orientation_overrides", {}) or {}

    probes: Dict[str, dict] = {}
    probe_lock = threading.Lock()

    def probe(src: Path) -> dict:
        with probe_lock:
            if str(src) not in probes:
                probes[str(src)] = probe_video(Path(src), overrides.get(Path(src).name))
            return probes[str(src)]

    def load_still(src: Path):
        from PIL import Image
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except Exception:  # noqa: BLE001
            pass
        if raw.is_raw(src):
            return raw.develop_raw_array(src, max_side=STILL_MAX_SIDE)
        img = Image.open(src)
        img.load()
        return img

    code, fcode = code_signature(), frame_code()
    keep = set() if keep is None else keep
    luts: Dict[str, dict] = {}
    luts_np: Dict[str, np.ndarray] = {}
    lut_lock = threading.Lock()
    est = CM.estimator_signature()

    def lut_entry(mood) -> str:
        key = lut_key(look, mood)
        with lut_lock:
            if key not in luts:
                table = lut_table(look, mood)
                luts_np[key] = table
                f = gdir / f"lut_{key}.js"
                keep.add(f.name)
                if not f.exists():
                    tmp = f.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part")
                    tmp.write_text(f"window.__gradeLut({json.dumps(key)}, {table.shape[0]}, {json.dumps(pack_lut(table))});\n")
                    tmp.replace(f)
                luts[key] = {"n": int(table.shape[0]), "src": f"{SUBDIR.as_posix()}/{f.name}"}
        return key

    def one(s: ShotIn) -> dict:
        t1 = time.time()
        mood = chapter_mood.get(s.group)
        grade = grades.get(s.asset_id) or grades.get(Path(s.path).name)
        clip = s.clip()
        try:
            auto = None
            if spec.enabled and spec.strength > 0.0:
                auto = CM.measure_clip(clip, look, cache_dir, probe, load_still, measure=measure)
            video = s.media_type == "video"
            info = probe(Path(s.path)) if video else None
            hlg = bool(info["hlg"]) if info else False
            # the frame is rotated by the probe's decision (the manifest's orientation override, or the picture's own check of the display
            # matrix), so the decision is part of what the frame is
            orient = f"rot{info['rotation']}|matrix{getattr(info.get('geometry'), 'use_matrix', None)}" if info else ""
            lkey = lut_entry(mood)
            table = luts_np[lkey]
            corr = C.resolve(auto, spec, grade, mood=mood is not None, output=OUTPUT)
            base = f"{_safe(s.clip_id)}"
            stat = CM.source_stat_key(s.path)
            raw_sig = raw.cache_signature(s.path) if raw.is_raw(s.path) else ""
            k_src = _h(stat, s.media_type, f"{s.src_in:.3f}", f"{s.duration:.4f}", f"{s.speed:.4f}", raw_sig, orient, fcode)
            k_before = _h(k_src, lkey, code)
            k_after = _h(k_before, corr.signature() if corr else "none", C.fingerprint(corr, OUTPUT) or "")
            names = {"sig": f"{base}-{k_src}-sig.js", "before": f"{base}-{k_before}-before.jpg", "after": f"{base}-{k_after}-after.jpg",
                     "wave": f"{base}-{k_after}-wave.jpg", "vec": f"{base}-{k_after}-vec.png", "fcol": f"{base}-{k_after}-fcol.jpg"}
            keep.update(names.values())
            files = {k: gdir / v for k, v in names.items()}
            sig = None
            if not all(f.exists() for f in files.values()):
                sig, hlg2 = _signal_frame(s, probe, load_still)
                assert hlg2 == hlg
            if not files["sig"].exists():
                from PIL import Image
                im = Image.fromarray(np.clip(np.rint(sig * 255.0), 0, 255).astype(np.uint8), "RGB")
                data = base64.b64encode(_png_bytes(im)).decode("ascii")
                files["sig"].write_text(f"window.__gradeSig({json.dumps(s.clip_id)}, {json.dumps('data:image/png;base64,' + data)});\n")
            from PIL import Image
            if not files["before"].exists():
                Image.fromarray(render_frame(sig, None, table), "RGB").save(files["before"], "JPEG", quality=JPEG_QUALITY, subsampling=0)
            if not all(files[k].exists() for k in ("after", "wave", "vec", "fcol")):
                a8 = render_frame(sig, corr, table)
                Image.fromarray(a8, "RGB").save(files["after"], "JPEG", quality=JPEG_QUALITY, subsampling=0)
                n = a8.shape[0] * a8.shape[1]
                draw_waveform(waveform_hist(a8), n).save(files["wave"], "JPEG", quality=88, subsampling=0)
                draw_vectorscope(vector_hist(a8), n).save(files["vec"], "PNG", optimize=True)
                draw_false_colour(a8).save(files["fcol"], "JPEG", quality=80)
            after8 = np.asarray(Image.open(files["after"]).convert("RGB"))   # the numbers read what the page shows (the JPEG), cached or not
            from src.qa import colour as Q
            fm = Q.measure_frame(after8)
            rec = {
                "id": s.clip_id, "asset": s.asset_id, "chapter": s.group, "type": s.media_type, "hlg": hlg, "lut": lkey, "ord": s.ord,
                "w": int(after8.shape[1]), "h": int(after8.shape[0]),
                "before": f"{SUBDIR.as_posix()}/{names['before']}", "after": f"{SUBDIR.as_posix()}/{names['after']}",
                "wave": f"{SUBDIR.as_posix()}/{names['wave']}", "vec": f"{SUBDIR.as_posix()}/{names['vec']}", "fcol": f"{SUBDIR.as_posix()}/{names['fcol']}",
                "sig": f"{SUBDIR.as_posix()}/{names['sig']}",
                "auto": None if auto is None else {**auto.to_json(), "gain": [round(x, 6) for x in _auto_gain(auto, spec, mood is not None)],
                                                    "parts": auto_parts(auto, spec, mood is not None), "curve": None if corr is None or corr.tone.is_identity() else list(corr.tone.params)},
                "applied": None if corr is None else {"gain": [round(x, 6) for x in corr.gain], "saturation": corr.saturation, "text": C.describe(corr),
                                                     "tone": None if corr.tone.is_identity() else list(corr.tone.params)},
                "stats": {"clip": round(fm.clip, 4), "crush": round(fm.crush, 4), "lab": [round(v, 1) for v in fm.lab],
                          "neutral": None if fm.neutral is None else [round(v, 1) for v in fm.neutral]},
                "seconds": round(time.time() - t1, 2),
            }
            return {"rec": rec, "after8": after8, "shot": s}
        except Exception as e:  # noqa: BLE001  one unreadable source must not stop the page
            logger.warning("grade: %s: %s", s.clip_id, e)
            for f in gdir.glob(glob.escape(_safe(s.clip_id)) + "-*"):    # the prune below must not delete what this shot had made before it failed
                keep.add(f.name)
            return {"error": f"{type(e).__name__}: {e}", "shot": s}

    results = []
    with ThreadPoolExecutor(max(1, jobs)) as ex:
        for i, r in enumerate(ex.map(one, shots), 1):
            results.append(r)
            if i % 20 == 0:
                say(f"  grade {i}/{len(shots)}")
    ok = [r for r in results if "rec" in r]
    errors = {r["shot"].clip_id: r["error"] for r in results if "error" in r}
    for cid, msg in list(errors.items())[:5]:
        say(f"  warning: grade {cid}: {msg}")
    qa = _warnings_from_report(master)
    warn_source = "film QA report" if qa is not None else "export, C8 functions on the after frame"
    warns = qa if qa is not None else own_warnings([(r["shot"], r["after8"]) for r in ok])
    shot_block = {}
    for r in ok:
        rec = r["rec"]
        rec["warnings"] = warns.get(rec["id"], [])
        shot_block[rec["id"]] = rec
    if prune:
        prune_dir(out, keep)                       # files no shot of this run refers to any more
    from src.render import mood as M
    block = {
        "version": GRADE_EXPORT_VERSION, "look": look, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seconds": round(time.time() - t0, 1),
        "correction": {"enabled": spec.enabled, "strength": spec.strength}, "est": est[:8], "warn_source": warn_source,
        "caps": {k: list(v) for k, v in C.GRADE_CAPS.items()},
        "shaper": {"size": C.SHAPER_SIZE, "temp_gain": C.TEMP_GAIN, "tint_gain": C.TINT_GAIN, "mood_wb_factor": C.MOOD_WB_FACTOR,
                   "enc_w0": W.ENC_W0, "enc_wmax": W.ENC_WMAX, "luma_2020": list(W.LUMA_2020),
                   "hl_knee": C.HL_KNEE, "hl_range": C.HL_RANGE, "hl_strength_min": C.HL_STRENGTH_MIN, "hl_strength_max_manual": C.HL_STRENGTH_MAX_MANUAL,
                   "hl_lift_max": C.HL_LIFT_MAX, "shadow_w0": W.HIGHLIGHT_SHADOW_W0, "luma_blend": W.HIGHLIGHT_LUMA_BLEND, "tone_size": W.TONE_TABLE_SIZE},
        "scopes": scope_config(), "luts": luts, "shots": shot_block, "errors": errors,
        "moods": [{"name": n, "values": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vals.items()}} for n, vals in M.MOODS.items()],
        "chapter_moods": {c.id: (c.mood.model_dump(exclude_none=True) if getattr(c, "mood", None) else None) for c in getattr(manifest, "chapters", None) or []},
    }
    say(f"grade: {len(shot_block)} shots in {block['seconds']} s" + (f", {len(errors)} not made" if errors else ""))
    return block
