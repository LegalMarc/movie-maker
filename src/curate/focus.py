"""Focus gate and face grading for stills (V8, E6).

Two questions per still, both answered on the cached analysis thumbnail so the cost is one Vision pass:

1. Is the subject in focus? Sharpness is measured where the subject is: inside the face boxes when
   there are faces, otherwise the sharpest tile of the frame. A still falls out (no exceptions) when
   that number is under ``min_rel`` of the median for its camera and kind of subject.
2. How good is the face? Capture quality (Vision), eyes open (eye aspect ratio from the landmarks),
   expression (mouth corners lifted), face size and whether the face is cut by the frame edge are
   combined into ``face_score`` in 0..1.

The pure scoring functions take plain numbers so they are unit tested without Vision. Results are
cached under ``data/cache/focus``.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.core.config import CACHE_DIR
from src.core.models import MediaAsset

logger = logging.getLogger(__name__)

CACHE_VERSION = 2
HIRES_PX = 2400            # sharpness is measured on a 2400 px decode, never on the 768 px analysis thumbnail
FACE_NORM_PX = 256         # face crops are scaled down (never up) to this height before measuring
FACE_MIN_NATIVE_PX = 160   # a face smaller than this in the 2400 px decode cannot be judged for focus
_DIR = Path(CACHE_DIR) / "focus"

EYE_OPEN_EAR = 0.20      # eye aspect ratio at or above this counts as open, below 0.10 as shut
EYE_SHUT_EAR = 0.10
MIN_FACE_FRAC = 0.04     # face height as a fraction of the frame under which a face is a bystander
EDGE_MARGIN = 0.012      # a face box this close to the frame edge is cropped


@dataclass
class FaceGrade:
    box: Tuple[float, float, float, float]   # x0, y0, x1, y1, normalised, top-left origin
    quality: float = 0.0                      # Vision capture quality 0..1
    eyes_open: float = 1.0                    # 0 shut, 1 open
    smile: float = 0.0                        # -1 frown .. +1 broad smile
    height: float = 0.0                       # face height as a fraction of the frame
    cropped: bool = False
    sharp: float = 0.0                        # Laplacian variance inside the face box of the thumbnail


@dataclass
class StillFocus:
    asset_id: str
    faces: List[FaceGrade] = field(default_factory=list)
    subject_sharp: float = 0.0       # face-region sharpness when faces exist, else the frame's peak tile
    face_score: float = 0.0          # 0..1, best of the principal-sized faces (0 when none)
    on_faces: bool = False           # subject_sharp was measured on faces (else on the frame's sharpest tiles)
    error: Optional[str] = None


# ------------------------------------------------------------------ pure scoring

def eye_aspect_ratio(points: Sequence[Tuple[float, float]]) -> float:
    """Height over width of the eye outline (any number of landmark points)."""
    p = np.asarray(points, dtype=float)
    if len(p) < 4:
        return 0.3
    w = p[:, 0].max() - p[:, 0].min()
    h = p[:, 1].max() - p[:, 1].min()
    return float(h / w) if w > 1e-6 else 0.0


def eyes_open_score(ears: Sequence[float]) -> float:
    """0..1 from the eye aspect ratios of the visible eyes (the less open one decides)."""
    if not ears:
        return 1.0
    e = min(ears)
    return float(np.clip((e - EYE_SHUT_EAR) / (EYE_OPEN_EAR - EYE_SHUT_EAR), 0.0, 1.0))


def smile_score(mouth_points: Sequence[Tuple[float, float]]) -> float:
    """-1..1 from the outer lip outline: corners above the lip centre line read as a smile.

    Landmark points use a bottom-left origin, so a higher y is higher in the picture."""
    p = np.asarray(mouth_points, dtype=float)
    if len(p) < 6:
        return 0.0
    left, right = p[p[:, 0].argmin()], p[p[:, 0].argmax()]
    w = right[0] - left[0]
    if w < 1e-6:
        return 0.0
    centre_y = float(p[:, 1].mean())
    lift = ((left[1] + right[1]) / 2.0 - centre_y) / w
    return float(np.clip(lift * 4.0, -1.0, 1.0))


def grade_face(f: FaceGrade) -> float:
    """One face's grade 0..1: capture quality, open eyes, an expression that is not a frown, size, not cropped."""
    size = float(np.clip(f.height / 0.30, 0.0, 1.0))
    expr = 0.5 + 0.5 * float(np.clip(f.smile, -1.0, 1.0))
    g = 0.34 * f.quality + 0.30 * f.eyes_open + 0.14 * expr + 0.22 * size
    if f.cropped:
        g *= 0.6
    return float(np.clip(g, 0.0, 1.0))


def still_face_score(faces: Sequence[FaceGrade]) -> float:
    """Face grade of a still: the mean of its prominent faces, each prominent face dragging the score down
    when it is bad (a shot of two people needs both to look good). Bystanders are ignored."""
    main = [f for f in faces if f.height >= MIN_FACE_FRAC]
    if not main:
        return 0.0
    big = max(f.height for f in main)
    main = [f for f in main if f.height >= 0.45 * big]
    grades = [grade_face(f) for f in main]
    return float(0.5 * np.mean(grades) + 0.5 * min(grades))


def median_by_group(values: Dict[str, Tuple[Optional[str], bool, float]], min_group: int = 8) -> Dict[Tuple[Optional[str], bool], float]:
    """Median subject sharpness per (camera, has_faces) group with at least ``min_group`` members."""
    groups: Dict[Tuple[Optional[str], bool], List[float]] = {}
    for cam, faces, s in values.values():
        groups.setdefault((cam, faces), []).append(s)
    return {k: float(np.median(v)) for k, v in groups.items() if len(v) >= min_group}


def out_of_focus(subject_sharp: float, camera: Optional[str], has_faces: bool,
                 medians: Dict[Tuple[Optional[str], bool], float], min_rel: float) -> bool:
    """The gate: True when the still's subject sharpness is under ``min_rel`` of its group's median.

    A group too small for a median falls back to the pooled median of the same subject type."""
    m = medians.get((camera, has_faces))
    if m is None:
        pool = [v for (c, h), v in medians.items() if h == has_faces]
        m = float(np.median(pool)) if pool else None
    if not m:
        return False
    return subject_sharp < min_rel * m


# ---------------------------------------------------------------------- Vision

def _pts(region) -> List[Tuple[float, float]]:
    n = int(region.pointCount())
    pts = region.normalizedPoints()
    pts = pts.as_tuple(n) if hasattr(pts, "as_tuple") else tuple(pts)[:n]
    return [(float(p.x), float(p.y)) for p in pts]


def _tile_peak(g: np.ndarray) -> float:
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    h, w = lap.shape
    th, tw = max(1, h // 8), max(1, w // 8)
    tiles = [float(lap[y:y + th, x:x + tw].var()) for y in range(0, h - th + 1, th) for x in range(0, w - tw + 1, tw)]
    return float(np.percentile(tiles, 90)) if tiles else float(lap.var())


def _lap_var(g: np.ndarray) -> float:
    if g.shape[0] < 5 or g.shape[1] < 5:
        return 0.0
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return float(lap.var())


def _analyze_thumb(thumb: Path) -> StillFocus:
    import Vision
    from Foundation import NSURL
    from PIL import Image

    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(NSURL.fileURLWithPath_(str(thumb)), None)
    lm = Vision.VNDetectFaceLandmarksRequest.alloc().init()
    q = Vision.VNDetectFaceCaptureQualityRequest.alloc().init()
    ok, err = handler.performRequests_error_([lm, q], None)
    if not ok:
        raise RuntimeError(f"Vision failed: {err}")
    g = np.asarray(Image.open(thumb).convert("L"), dtype=np.float32)
    H, W = g.shape
    quals = sorted(((o.boundingBox().origin.x, o.boundingBox().origin.y, float(o.faceCaptureQuality() or 0.0))
                    for o in (q.results() or [])))
    faces: List[FaceGrade] = []
    for o in lm.results() or []:
        bb = o.boundingBox()
        x0, x1 = bb.origin.x, bb.origin.x + bb.size.width
        y0, y1 = 1.0 - (bb.origin.y + bb.size.height), 1.0 - bb.origin.y
        L = o.landmarks()
        ears, mouth = [], []
        if L is not None:
            for part in (L.leftEye(), L.rightEye()):
                if part is not None and part.pointCount() >= 4:
                    ears.append(eye_aspect_ratio(_pts(part)))
            if L.outerLips() is not None:
                mouth = _pts(L.outerLips())
        quality = 0.0
        if quals:  # match the quality observation with the nearest origin
            quality = min(quals, key=lambda t: abs(t[0] - bb.origin.x) + abs(t[1] - bb.origin.y))[2]
        crop = g[int(max(y0, 0) * H):int(min(y1, 1) * H), int(max(x0, 0) * W):int(min(x1, 1) * W)]
        faces.append(FaceGrade(
            box=(x0, y0, x1, y1), quality=quality, eyes_open=eyes_open_score(ears), smile=smile_score(mouth),
            height=float(y1 - y0), cropped=bool(x0 < EDGE_MARGIN or y0 < EDGE_MARGIN or x1 > 1 - EDGE_MARGIN or y1 > 1 - EDGE_MARGIN),
            sharp=_lap_var(crop)))
    return StillFocus(asset_id="", faces=faces, subject_sharp=0.0, face_score=still_face_score(faces))


def _hires_subject_sharpness(path: str, faces: List[FaceGrade]) -> Tuple[float, bool]:
    """(sharpness, judged_on_faces) from a 2400 px decode: the mean Laplacian variance of the judgeable face
    crops (scaled down to FACE_NORM_PX tall), else the 90th percentile tile of the whole frame."""
    import tempfile
    from PIL import Image
    from src.curate.dedupe import _still_thumbnail

    with tempfile.TemporaryDirectory(prefix="focus_") as td:
        out = Path(td) / "x.jpg"
        _still_thumbnail(path, out, HIRES_PX)
        im = Image.open(out).convert("L")
        W, H = im.size
        vals = []
        for f in faces:
            if f.height < MIN_FACE_FRAC:
                continue
            x0, y0, x1, y1 = f.box
            c = im.crop((int(max(x0, 0) * W), int(max(y0, 0) * H), int(min(x1, 1) * W), int(min(y1, 1) * H)))
            if c.height < FACE_MIN_NATIVE_PX:
                continue
            if c.height > FACE_NORM_PX:
                c = c.resize((max(1, int(c.width * FACE_NORM_PX / c.height)), FACE_NORM_PX), Image.LANCZOS)
            f.sharp = _lap_var(np.asarray(c, dtype=np.float32))
            vals.append(f.sharp)
        if vals:
            return float(np.mean(vals)), True
        return _tile_peak(np.asarray(im, dtype=np.float32)), False


def _key(thumb: str) -> str:
    st = Path(thumb).stat()
    return hashlib.sha1(f"v{CACHE_VERSION}|{thumb}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()


def is_cached(asset: MediaAsset) -> bool:
    """True when ``still_focus(asset)`` would be served from the cache. Never computes."""
    from src.curate.dedupe import cached_info

    info = cached_info(asset)
    return bool(info and not info.error and info.thumb_path and Path(info.thumb_path).exists()
                and (_DIR / f"{_key(info.thumb_path)}.json").exists())


def still_focus(asset: MediaAsset) -> StillFocus:
    """Focus and face grade of an asset's representative frame (cached)."""
    import objc
    from src.curate.dedupe import analyze

    info = analyze(asset)
    if info.error or not info.thumb_path:
        return StillFocus(asset.id, error=info.error or "no thumbnail")
    _DIR.mkdir(parents=True, exist_ok=True)
    f = _DIR / f"{_key(info.thumb_path)}.json"
    if f.exists():
        try:
            d = json.loads(f.read_text())
            return StillFocus(asset.id, [FaceGrade(**{**x, "box": tuple(x["box"])}) for x in d["faces"]],
                              d["subject_sharp"], d["face_score"], d.get("on_faces", False), d.get("error"))
        except Exception:
            pass
    try:
        with objc.autorelease_pool():
            res = _analyze_thumb(Path(info.thumb_path))
    except Exception as e:  # never drop an asset on an analysis failure
        logger.warning("focus: cannot analyze %s: %s", asset.id, e)
        return StillFocus(asset.id, subject_sharp=info.sharp_peak if info.sharp_peak >= 0 else info.sharpness, error=str(e))
    res.asset_id = asset.id
    try:
        with objc.autorelease_pool():
            res.subject_sharp, res.on_faces = _hires_subject_sharpness(asset.file_path, res.faces)
    except Exception as e:
        logger.warning("focus: cannot measure %s at full size: %s", asset.id, e)
        res.subject_sharp, res.on_faces = (info.sharp_peak if info.sharp_peak >= 0 else info.sharpness), False
    f.write_text(json.dumps(asdict(res)))
    return res


@dataclass
class FocusVerdict:
    asset_id: str
    sharp: float
    rel: float            # subject sharpness over the median of its group (1.0 = typical)
    out: bool
    face_score: float
    on_faces: bool


def assess(assets: Sequence[MediaAsset], min_rel: float = 0.45, scene_min_rel: float = 0.0) -> Dict[str, FocusVerdict]:
    """Focus verdict for every still. The gate is relative to the median of the asset's camera and subject type
    (face crops versus frames), because phones differ in noise reduction and sharpening. ``scene_min_rel`` (default
    ``min_rel * 0.35``) is the gate for frames without a judgeable face, where low texture subjects such as sky and
    water read soft without being out of focus."""
    from src.core.models import MediaType

    stills = [a for a in assets if a.media_type != MediaType.VIDEO]
    fs = {a.id: still_focus(a) for a in stills}
    medians = median_by_group({a.id: (a.camera_model, fs[a.id].on_faces, fs[a.id].subject_sharp) for a in stills})
    scene_rel = scene_min_rel or min_rel * 0.35
    out: Dict[str, FocusVerdict] = {}
    for a in stills:
        f = fs[a.id]
        m = medians.get((a.camera_model, f.on_faces))
        if m is None:
            pool = [v for (c, h), v in medians.items() if h == f.on_faces]
            m = float(np.median(pool)) if pool else 0.0
        rel = f.subject_sharp / m if m else 1.0
        gate = min_rel if f.on_faces else scene_rel
        out[a.id] = FocusVerdict(a.id, f.subject_sharp, float(rel), bool(m and rel < gate and not f.error), f.face_score, f.on_faces)   # an asset that could not be analysed is never dropped for it
    return out
