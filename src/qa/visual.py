"""Picture checks: sideways frames, repeated moments, frozen and black frames, title-safe text.

Each ``check_*`` function takes plain data (the timeline, Vision results, detector intervals) and returns a
``CheckResult``, so the decision logic is testable without a master or Vision. The ``grab_frames``, ``scan_freeze_black``
and ``measure_*`` helpers do the I/O (ffmpeg, Vision, PNG files).

Thresholds were calibrated on a real 450 s rendered master.
"""

from __future__ import annotations

import difflib
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.qa.results import CheckResult, verdict
from src.qa.timeline import Shot, Timeline
from src.qa.vision import Face, FrameVision, TextBox

try:  # same binary the renderer uses
    from src.render.transitions import FFMPEG
except Exception:  # pragma: no cover
    FFMPEG = "ffmpeg"

FRAME_WIDTH = 960                 # frames for Vision are scaled to this width

# ------------------------------------------------------------------ sideways (check 1)
FACE_MIN_CONF = 0.5
FACE_MIN_AREA = 0.0015            # fraction of the frame: smaller faces give unreliable roll
SIDEWAYS_FAIL_ROLL = 70.0         # median |roll| of the upright-view faces, degrees. A tilted head reads 10 to 50 in the
SIDEWAYS_WARN_ROLL = 55.0         # v6 film (kids, selfies); a frame turned a quarter reads 80 to 100.
SIDEWAYS_FIXED_ROLL = 35.0        # the rotated view must make the faces nearly upright
SIDEWAYS_WARN_MIN_AREA = 0.004    # total face area for the weaker (WARN) tier
HORIZON_FAIL_DEG = 70.0           # Vision folds the angle into +-45, so this rarely fires; kept for other revisions
HORIZON_WARN_DEG = 60.0
SEAM_RATIO_MIN = 8.0              # pillarbox seam: edge strength at the fit-box border against the band beside it
OUTER_SHARP_MAX = 0.40            # blurred fill: outer-band gradient against the centre band

# ------------------------------------------------------------------ repeats (check 2)
REPEAT_FAIL = 0.30                # feature distance: the same frame (curate.dedupe strict threshold is 0.28)
REPEAT_NEAR_SEC = 300.0           # looser tier: same scene shot within five minutes
REPEAT_NEAR = 0.52                # calibrated on v6: the lake platform pair (a note in the v6 review) reads 0.51

# ------------------------------------------------------------------ freeze and black (check 3)
FREEZE_NOISE_DB = -60.0
FREEZE_MIN_SEC = 0.8
FREEZE_FAIL_SEC = 1.0
BLACK_MIN_SEC = 0.1
BLACK_PIX_TH = 0.10
BLACK_FAIL_SEC = 0.3
SLACK_SEC = 0.25                  # transitions and frame rounding

# ------------------------------------------------------------------ title safe (check 7)
SAFE_MARGIN_PCT = 5.0             # 90 percent title-safe: 5 percent margin each side (1920x1080: 96 px and 54 px)
PNG_TOL_PX = 2.0
OCR_TOL_PX = 12.0                 # OCR boxes carry a little padding around the glyphs (measured 4 px on v6)
TEXT_LUMA_MIN = 150
TEXT_ALPHA_MIN = 200


# =============================================================================== frames

def grab_frames(master: Path, times: Sequence[float], out_dir: Path, width: int = FRAME_WIDTH, workers: int = 8,
                prefix: str = "f", png: bool = False, png_too: bool = False) -> List[Optional[Path]]:
    """One frame per time with a fast input seek. None where ffmpeg produced nothing.

    ``png_too``: the same decoded frame is also written as a lossless PNG beside the JPEG (``<name>.png``), from one
    decode. Vision keeps reading the JPEG its thresholds were calibrated on; the colour checks read the PNG, whose RGB is
    the master's BT.709 limited-range picture converted to full range without compression error."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = "png" if png else "jpg"

    def one(args):
        i, t = args
        p = out_dir / f"{prefix}{i:04d}.{ext}"
        cmd = [FFMPEG, "-y", "-nostdin", "-v", "error", "-ss", f"{max(t, 0.0):.3f}", "-i", str(master)]
        if png_too and not png:
            cmd += ["-filter_complex", (f"[0:v]scale={width}:-2,split[a][b];[b]format=rgb24[c]" if width else "[0:v]split[a][b];[b]format=rgb24[c]"),
                    "-map", "[a]", "-frames:v", "1", "-q:v", "3", str(p), "-map", "[c]", "-frames:v", "1", str(p.with_suffix(".png"))]
        else:
            cmd += ["-frames:v", "1"]
            if width:
                cmd += ["-vf", f"scale={width}:-2"]
            cmd += ([] if png else ["-q:v", "3"]) + [str(p)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        return p if r.returncode == 0 and p.exists() and p.stat().st_size > 0 else None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, enumerate(times)))


def gray_of(path: Path) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32)


# ============================================================================ sideways

def _usable(faces: Sequence[Face], min_area: float = FACE_MIN_AREA) -> List[Face]:
    return [f for f in faces if f.confidence >= FACE_MIN_CONF and f.area >= min_area and f.roll_deg is not None]


def _median_abs_roll(faces: Sequence[Face]) -> Optional[float]:
    return float(np.median([abs(f.roll_deg) for f in faces])) if faces else None


def sideways_verdict(fv: FrameVision) -> Tuple[str, str]:
    """("ok" | "warn" | "fail" | "no-evidence", why) for one frame.

    Vision's face detector finds faces at any rotation and reports the head roll, so "faces found only when rotated"
    shows up as a roll near plus or minus 90 degrees on the frame as stored. The decision uses the roll of the faces as
    stored and of the same faces with the frame turned a quarter each way: sideways when the stored view reads about
    90 degrees and a quarter turn makes the heads upright. A horizon reported near 90 degrees is further evidence."""
    up = _usable(fv.faces_up)
    m0 = _median_abs_roll(up)
    turned = {name: _median_abs_roll(_usable(fs)) for name, fs in (("clockwise", fv.faces_cw), ("counter-clockwise", fv.faces_ccw))}
    turned = {k: v for k, v in turned.items() if v is not None}
    best_name, best = (min(turned.items(), key=lambda kv: kv[1]) if turned else (None, None))
    horizon = abs(fv.horizon_deg) if fv.horizon_deg is not None else None
    if horizon is not None and horizon >= HORIZON_FAIL_DEG:
        return "fail", f"horizon at {fv.horizon_deg:.0f} degrees"
    if m0 is not None and best is not None:
        area = sum(f.area for f in up)
        if m0 >= SIDEWAYS_FAIL_ROLL and best <= SIDEWAYS_FIXED_ROLL:
            return "fail", f"faces read {m0:.0f} degrees as stored and {best:.0f} after a {best_name} quarter turn"
        if m0 >= SIDEWAYS_WARN_ROLL and m0 - best >= 25.0 and area >= SIDEWAYS_WARN_MIN_AREA:
            return "warn", f"faces tilted {m0:.0f} degrees as stored, {best:.0f} after a {best_name} quarter turn"
    if not up:
        # faces found only when the frame is turned, and upright there
        rot = [(n, fs) for n, fs in (("clockwise", fv.faces_cw), ("counter-clockwise", fv.faces_ccw))
               if any(f.confidence >= FACE_MIN_CONF and f.area >= SIDEWAYS_WARN_MIN_AREA and f.roll_deg is not None
                      and abs(f.roll_deg) <= SIDEWAYS_FIXED_ROLL for f in fs)]
        if rot:
            return "warn", f"faces found only after a {rot[0][0]} quarter turn"
    if horizon is not None and horizon >= HORIZON_WARN_DEG:
        return "warn", f"horizon at {fv.horizon_deg:.0f} degrees"
    return ("ok" if up else "no-evidence"), ""


@dataclass
class Geometry:
    """What a video source should look like in the 16:9 frame: a pillarbox of this fit width, or none."""
    expect_pillar: bool
    fit_px: Optional[int] = None      # width of the fitted picture in the output frame when pillarboxed


def expected_geometry(display_w: int, display_h: int, out_w: int = 1920, out_h: int = 1080) -> Geometry:
    """Same arithmetic as ``framing.portrait_fit_size``: a source that is not 16:9 sits fit-inside a blurred fill."""
    if display_w <= 0 or display_h <= 0 or abs(display_w / display_h - out_w / out_h) < 0.02:
        return Geometry(False)
    k = min(out_w / display_w, out_h / display_h)
    fit = max(2, int(display_w * k) // 2 * 2)
    return Geometry(fit < 0.92 * out_w, fit if fit < 0.92 * out_w else None)


def pillarbox_metrics(gray: np.ndarray, fit_frac: float) -> Tuple[float, float]:
    """(seam ratio, outer sharpness ratio) for a pillarbox whose picture is ``fit_frac`` of the frame width.
    Seam ratio: horizontal edge strength at the two borders against the bands just outside them. Outer ratio: gradient
    energy of the blurred fill against the picture's centre."""
    h, w = gray.shape
    dx = np.abs(np.diff(gray, axis=1))
    half = fit_frac / 2.0

    def band(a: float, b: float) -> float:
        a, b = max(int(a * w), 0), min(int(b * w), dx.shape[1])
        return float(dx[:, a:b].mean()) if b > a else 0.0

    def col(x: float) -> float:
        c = int(round(x * w))
        return float(dx[:, max(c - 2, 0):c + 1].mean())

    left, right = 0.5 - half, 0.5 + half
    seam = (col(left) + col(right)) / 2.0
    # compare each border with the fill just outside it (the fill is blurred, so its gradient is small and flat)
    outside = (band(left - 0.04, left - 0.01) + band(right + 0.01, right + 0.04)) / 2.0
    ratio = seam / max(outside, 1e-3)
    centre = band(0.5 - half * 0.5, 0.5 + half * 0.5)
    outer = (band(0.03, max(left - 0.02, 0.04)) + band(min(right + 0.02, 0.96), 0.97)) / 2.0
    return ratio, outer / max(centre, 1e-3)


def has_pillarbox(gray: np.ndarray, fit_px: int, out_w: int = 1920) -> bool:
    seam, outer = pillarbox_metrics(gray, fit_px / out_w)
    return seam >= SEAM_RATIO_MIN and outer <= OUTER_SHARP_MAX


def check_sideways(shots: Sequence[Shot], vision: Dict[int, FrameVision], geometry: Optional[Dict[int, Tuple[Geometry, Optional[np.ndarray]]]] = None,
                   name: str = "sideways frames") -> CheckResult:
    """Faces by roll (as stored and turned), horizon, and for video shots the pillarbox the source's orientation implies."""
    fails, warns = [], []
    judged = 0
    for s in shots:
        why_kind = None
        fv = vision.get(s.index)
        if fv is not None:
            kind, why = sideways_verdict(fv)
            judged += kind in ("ok", "warn", "fail")
            if kind in ("fail", "warn"):
                why_kind = (kind, why)
        if geometry and s.index in geometry and why_kind is None:
            g, gray = geometry[s.index]
            if gray is not None:
                got = has_pillarbox(gray, g.fit_px or 1) if g.expect_pillar else False
                if g.expect_pillar and not got:
                    why_kind = ("fail", "the source is portrait or off 16:9 but the frame has no pillarbox (shown sideways or stretched)")
                elif not g.expect_pillar:
                    # a landscape source must not carry the portrait layout's seams
                    portrait_fit = int(1080 * 9 / 16) // 2 * 2
                    if has_pillarbox(gray, portrait_fit):
                        why_kind = ("fail", "the source is landscape but the frame shows a portrait pillarbox (turned a quarter)")
        if why_kind:
            item = (f"{s.clip_id} at {s.mid:.1f} s: {why_kind[1]}", [s.mid])
            (fails if why_kind[0] == "fail" else warns).append(item)
    return verdict(name, fails, warns, f"{len(shots)} shots sampled mid-shot, {judged} with faces to judge, none sideways",
                   shots=len(shots), with_faces=judged)


# ============================================================================= repeats

def capture_times(shots: Sequence[Shot]) -> Dict[str, Optional[datetime]]:
    """Capture time of each source file (EXIF or QuickTime tags) through the scanner's own probes."""
    from src.ingest.scanner import MediaScanner

    tmp = Path(tempfile.mkdtemp(prefix="qa_scan_"))
    (tmp / "media").mkdir()   # the scanner registers its folder as originals, so its cache must sit beside it, not inside
    sc = MediaScanner(tmp / "media", cache_dir=tmp / "cache")
    seen: Dict[str, Shot] = {}
    for s in shots:
        seen.setdefault(s.source_path, s)

    def one(item):
        path, s = item
        try:
            m = sc._probe_video(Path(path)) if s.media_type == "video" else sc._probe_photo(Path(path))
            return path, m.get("created_at")
        except Exception:
            return path, None

    try:
        with ThreadPoolExecutor(max_workers=8) as ex:
            return dict(ex.map(one, seen.items()))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def source_span(s: Shot) -> Tuple[float, float]:
    """The slice of the source file the shot shows, in source seconds (slow motion and speed-ups scale it)."""
    if s.media_type != "video":
        return (0.0, float("inf"))
    return (s.source_in, s.source_in + s.duration * s.speed)


def feature_distance(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    return float("inf") if a is None or b is None else float(np.linalg.norm(a.astype(np.float64) - b.astype(np.float64)))


def check_repeats(shots: Sequence[Shot], vecs: Dict[int, Optional[np.ndarray]], times: Optional[Dict[str, Optional[datetime]]] = None,
                  name: str = "repeated moments") -> CheckResult:
    """Pairs of near-identical frames and shots that overlap in the same source.

    Reprise shots repeat earlier moments on purpose and are listed, never flagged. A cold-open shot is a teaser of the
    film: it can warn but never fail. FAIL: feature distance under REPEAT_FAIL, or two shots of one file with overlapping
    source time. WARN: the curation rule (distance under DUP_DISTANCE within 15 minutes) or a looser one (under
    REPEAT_NEAR within five minutes)."""
    from src.curate.dedupe import is_edge

    times = times or {}
    fails, warns, intentional = [], [], []
    ordered = list(shots)

    def kind_of(a: Shot, b: Shot) -> str:
        if a.section == "reprise" or b.section == "reprise":
            return "reprise"
        if a.section == "cold_open" or b.section == "cold_open":
            return "teaser"
        return "plain"

    def record(a: Shot, b: Shot, text: str, severity: str) -> None:
        k = kind_of(a, b)
        item = (f"{a.clip_id} ({a.mid:.0f} s) and {b.clip_id} ({b.mid:.0f} s): {text}", [a.mid, b.mid])
        if k == "reprise":
            intentional.append(item)
        elif severity == "fail" and k == "plain":
            fails.append(item)
        else:
            warns.append(item)

    for i, a in enumerate(ordered):
        for b in ordered[i + 1:]:
            if a.source_path == b.source_path:
                (a0, a1), (b0, b1) = source_span(a), source_span(b)
                if min(a1, b1) - max(a0, b0) > 0.05:
                    record(a, b, "overlapping slices of the same source file" if a.media_type == "video" else "the same photo twice", "fail")
                    continue
            d = feature_distance(vecs.get(a.index), vecs.get(b.index))
            if not np.isfinite(d):
                continue
            ta, tb = times.get(a.source_path), times.get(b.source_path)
            dt = abs((ta - tb).total_seconds()) if ta and tb else None
            if d < REPEAT_FAIL:
                record(a, b, f"near-identical frames (distance {d:.2f})", "fail")
            elif is_edge(d, dt) or (dt is not None and d < REPEAT_NEAR and dt <= REPEAT_NEAR_SEC):
                when = f", shot {dt:.0f} s apart" if dt is not None else ""
                record(a, b, f"the same moment again (distance {d:.2f}{when})", "warn")
    res = verdict(name, fails, warns, f"{len(ordered)} shots compared, no repeated moment outside the reprise",
                  shots=len(ordered), reprise_pairs=len(intentional))
    if intentional:
        res.detail = (res.detail + "; " if res.status.value != "PASS" else "") + f"{len(intentional)} intentional reprise pair(s) not counted"
    return res


# ======================================================================= freeze, black

def scan_freeze_black(master: Path, scale_w: int = 480) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """(freeze intervals, black intervals) from one ffmpeg pass over the picture (scaled down for speed)."""
    vf = (f"scale={scale_w}:-2,freezedetect=n={FREEZE_NOISE_DB:g}dB:d={FREEZE_MIN_SEC},"
          f"blackdetect=d={BLACK_MIN_SEC}:pix_th={BLACK_PIX_TH}")
    r = subprocess.run([FFMPEG, "-nostdin", "-nostats", "-hide_banner", "-i", str(master), "-an", "-vf", vf, "-f", "null", "-"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"freeze and black scan failed: {r.stderr[-300:]}")
    return parse_freeze(r.stderr), parse_black(r.stderr)


def parse_freeze(stderr: str) -> List[Tuple[float, float]]:
    starts = [float(x) for x in re.findall(r"freeze_start:\s*(-?[\d.]+)", stderr)]
    ends = [float(x) for x in re.findall(r"freeze_end:\s*(-?[\d.]+)", stderr)]
    durs = [float(x) for x in re.findall(r"freeze_duration:\s*(-?[\d.]+)", stderr)]
    out = []
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else (s + durs[i] if i < len(durs) else s + FREEZE_MIN_SEC)
        out.append((s, e))
    return out


def parse_black(stderr: str) -> List[Tuple[float, float]]:
    return [(float(a), float(b)) for a, b in re.findall(r"black_start:([\d.]+)\s+black_end:([\d.]+)", stderr)]


def _overlap(a: Tuple[float, float], spans: Sequence[Tuple[float, float]]) -> float:
    return sum(max(0.0, min(a[1], e) - max(a[0], s)) for s, e in spans)


def _merge(spans: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1] + 1e-6:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def expected_still_spans(tl: Timeline) -> List[Tuple[float, float]]:
    """Where a frozen picture is intended: cards, maps, stills with a Ken Burns move, breathing panoramas."""
    spans = [(sp.start, sp.end) for sp in tl.spans_of("title", "end", "map")]
    spans += [(s.start, s.end) for s in tl.shots if s.is_still or s.is_breathing]
    return _merge(spans)


def expected_black_spans(tl: Timeline) -> List[Tuple[float, float]]:
    """Where black is intended: the title and end cards (they open and close on black), the dips through black, the final fade."""
    spans = [(sp.start - SLACK_SEC, sp.end + SLACK_SEC) for sp in tl.spans_of("title", "end", "dip")]
    spans.append((tl.total - 2.2, tl.total + 0.5))   # the film fades out over 2 s
    return _merge(spans)


def check_freeze(tl: Timeline, freezes: Sequence[Tuple[float, float]], name: str = "frozen frames") -> CheckResult:
    excuse = expected_still_spans(tl)
    fails, warns = [], []
    for a, b in freezes:
        dur = b - a
        covered = _overlap((a, b), excuse)
        if covered >= dur - SLACK_SEC:
            continue
        shot = tl.shot_at((a + b) / 2)
        who = f" in {shot.clip_id}" if shot else ""
        item = (f"frozen {dur:.1f} s at {a:.1f} s{who}", [a])
        (fails if dur >= FREEZE_FAIL_SEC else warns).append(item)
    return verdict(name, fails, warns, f"{len(freezes)} still interval(s), all inside cards, maps, stills or breathing shots",
                   intervals=len(freezes))


def check_black(tl: Timeline, blacks: Sequence[Tuple[float, float]], name: str = "black frames") -> CheckResult:
    excuse = expected_black_spans(tl)
    fails, warns = [], []
    for a, b in blacks:
        dur = b - a
        if _overlap((a, b), excuse) >= dur - 0.05:
            continue
        item = (f"black for {dur:.2f} s at {a:.1f} s", [a])
        (fails if dur >= BLACK_FAIL_SEC else warns).append(item)
    return verdict(name, fails, warns, f"{len(blacks)} black interval(s), all in the title and end cards, dips and final fade",
                   intervals=len(blacks))


# ====================================================================== title safe

@dataclass
class SafeArea:
    width: int = 1920
    height: int = 1080
    margin_pct: float = SAFE_MARGIN_PCT

    @property
    def rect(self) -> Tuple[float, float, float, float]:
        mx, my = self.width * self.margin_pct / 100.0, self.height * self.margin_pct / 100.0
        return (mx, my, self.width - mx, self.height - my)

    def overflow(self, box_px: Tuple[float, float, float, float]) -> Dict[str, float]:
        """Pixels by which a (x0, y0, x1, y1) box leaves the rectangle, per side; empty when inside."""
        x0, y0, x1, y1 = box_px
        sx0, sy0, sx1, sy1 = self.rect
        out = {"left": sx0 - x0, "top": sy0 - y0, "right": x1 - sx1, "bottom": y1 - sy1}
        return {k: round(v, 1) for k, v in out.items() if v > 0}


def text_bbox_png(path: Path, min_alpha: int = TEXT_ALPHA_MIN, min_luma: int = TEXT_LUMA_MIN) -> Optional[Tuple[int, int, int, int]]:
    """Bounding box (x0, y0, x1, y1) of the opaque light pixels of an overlay PNG: the glyphs without the scrim or shadow."""
    from PIL import Image

    im = np.asarray(Image.open(path).convert("RGBA"))
    mask = (im[..., 3] >= min_alpha) & (im[..., :3].max(axis=2) >= min_luma)
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def text_box_px(tb: TextBox, width: int, height: int) -> Tuple[float, float, float, float]:
    """Vision's normalised box (origin bottom left) as pixel (x0, y0, x1, y1) with the origin top left."""
    x, y, w, h = tb.box
    return x * width, (1 - (y + h)) * height, (x + w) * width, (1 - y) * height


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def match_expected(texts: Sequence[str], expected: Sequence[str], min_ratio: float = 0.72) -> Dict[str, Optional[int]]:
    """Index into ``texts`` of the best match for each expected string (None when nothing reads like it)."""
    out: Dict[str, Optional[int]] = {}
    for e in expected:
        ne = _norm(e)
        best, best_i = 0.0, None
        for i, t in enumerate(texts):
            nt = _norm(t)
            if not ne or not nt:
                continue
            r = 1.0 if ne == nt else difflib.SequenceMatcher(None, ne, nt).ratio()
            if (ne in nt or nt in ne) and min(len(ne), len(nt)) >= 5:
                r = max(r, 0.9)
            if r > best:
                best, best_i = r, i
        out[e] = best_i if best >= min_ratio else None
    return out


def check_safe_text(items: Sequence[Tuple[str, Tuple[float, float, float, float], float, float]], area: SafeArea = SafeArea(),
                    name: str = "title safe areas", unread: Sequence[Tuple[str, float]] = ()) -> CheckResult:
    """items: (label, text box in pixels, tolerance in pixels, time on the master). FAIL for any box outside the
    title-safe rectangle. ``unread``: (expected text, time) the OCR could not find: a WARN, nothing to judge."""
    fails, warns = [], []
    for label, box, tol, t in items:
        over = {k: v for k, v in area.overflow(box).items() if v > tol}
        if over:
            fails.append((f"{label} leaves the {100 - 2 * area.margin_pct:.0f} percent title-safe area by "
                          + ", ".join(f"{v:.0f} px {k}" for k, v in over.items()), [t]))
    for u, t in unread:
        warns.append((f"could not read {u!r} on the frame at {t:.1f} s to check it", [t]))
    sx0, sy0, sx1, sy1 = area.rect
    return verdict(name, fails, warns, f"{len(items)} text block(s) inside the title-safe rectangle "
                   f"({sx0:.0f},{sy0:.0f} to {sx1:.0f},{sy1:.0f} px)", blocks=len(items))
