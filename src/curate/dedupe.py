"""
Near-duplicate suppression and junk filtering (v5, plan finding F3, decision D4).

Pipeline, run on scored assets before chapter selection:

1. Representative frame per asset: oriented 768 px JPEG thumbnail for stills,
   the midpoint frame of the best subclip for video (ffmpeg, rough HLG to SDR).
2. Per-frame analysis with Apple Vision: image feature print (near-duplicate
   signal), image classification labels, text coverage, faces and humans.
3. Junk filter: information boards, maps, documents, screenshots, store aisles,
   people-free hotel rooms. People, food and landmarks are whitelisted.
4. Near-duplicate suppression: edges between assets whose feature distance is
   below a threshold and that were shot close in time (or are extremely close
   regardless of time). Each connected component is resolved by greedy leader
   selection, so chains (A~B, B~C, A far from C) keep distinct framings.
5. Everything derived is cached under data/cache/dedupe keyed by
   (path, size, mtime, subclip window), so a second run is fast.

Public API: filter_assets(), feature_distance(), is_duplicate_pair(), CurationReport.

Vision is macOS only. The pure grouping and selection logic (build_groups,
select_keepers, rank_key) takes plain distances and has no Vision dependency.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.core.config import CACHE_DIR
from src.core.models import MediaAsset, MediaType

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Thresholds. Calibrated on a real archive of about 550 photos and clips.
# ---------------------------------------------------------------------------

#: Bump to invalidate every cached thumbnail and analysis.
CACHE_VERSION = 1

#: Long edge of the analysis thumbnail in pixels.
THUMB_PX = 768

#: Feature print distance below which two frames are the same shot when they
#: were captured within TIME_WINDOW_SEC of each other. (set by calibration)
DUP_DISTANCE = 0.42

#: Distance below which two frames are the same shot regardless of capture time
#: (or when a timestamp is missing). (set by calibration)
DUP_DISTANCE_STRICT = 0.28

#: Capture time window for the relaxed threshold.
TIME_WINDOW_SEC = 15 * 60

#: A frame is "blurry" when its sharpness is under both this absolute floor and
#: this fraction of the sharpest member of its group.
BLUR_ABS_FLOOR = 40.0
BLUR_REL_FRACTION = 0.5

#: A video counts as having real motion when the mean absolute luma change
#: between sampled frames of its subclip is at least this (0..255 scale).
MOTION_MIN = 3.0

#: Junk rule parameters. Evidence: every flagged asset in the 550-asset archive
#: was inspected on a contact sheet (see report). VNClassifyImageRequest labels
#: are noisy, so rules combine a label score with people detection.
JUNK_DOC_SCORE = 0.40         # document/map/printed_page/receipt/handwriting label (boards, menus, receipts, maps)
JUNK_SCREENSHOT_SCORE = 0.40  # screenshot label (UI captures, chat and web pages)
JUNK_SIGN_SCORE = 0.70        # sign/street_sign label with no people (direction signs)
JUNK_TEXT_CHARS = 40          # recognised alphanumeric characters (fast OCR on the thumbnail)
JUNK_STORE_SCORE = 0.50       # interior_shop label: shelves, aisles, stores
JUNK_STORE_MAX_HUMANS = 1     # a busy, characterful shop (>= 2 people) is kept
JUNK_PLATE_SCORE = 0.50       # license_plate label with no face: parked cars, readable plates
JUNK_PAYMENT_SCORE = 0.30     # atm/keypad label (fuel and parking payment displays)
JUNK_PAYMENT_CHARS = 12       # ... together with this much recognised text
JUNK_KITCHEN_SCORE = 0.40     # kitchen label with nobody in frame
JUNK_CLINICAL_SCORE = 0.40    # hospital/interior_room with no outdoor evidence: counters, service interiors
JUNK_INTERIOR_OUTDOOR_VETO = 0.30
JUNK_VEHICLE_INTERIOR = 0.50  # vehicle label plus seat/dashboard/steering
DIM_LUMA = 55.0               # mean luma under this is a dim or night frame
BLUR_STILL_REL = 0.30         # a still is blurry under this fraction of its camera's median still sharpness
JUNK_PLAIN_SCORE = 0.50       # textile/curtain/bedding/dashboard/seat with nobody in frame
OUTDOOR_VETO = 0.60           # a scenic outdoor frame with a plaque in it is not a text board
JUNK_MACHINE_VETO = 0.50      # object labels (machine, typewriter) veto the document rule
FOOD_KEEP_SCORE = 0.50        # food or plate label: whitelist (tableware is not used: a receipt on a table scored 0.67)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class FrameInfo:
    """Cached per-asset analysis."""
    asset_id: str
    thumb_path: str
    vec: Optional[np.ndarray] = None          # unit-ish float32 feature print
    sharpness: float = 0.0                    # variance of Laplacian on the thumb
    motion: float = 0.0                       # mean abs luma delta (video only)
    labels: Dict[str, float] = field(default_factory=dict)  # VNClassify, conf >= 0.02
    text_coverage: float = 0.0                # fraction of frame covered by text boxes
    text_chars: int = 0
    text_sample: str = ""
    faces: int = 0
    face_area: float = 0.0                    # largest face bbox area, 0..1
    humans: int = 0
    luma: float = -1.0                        # mean luma of the thumbnail, 0..255 (-1 = not measured yet)
    luma_std: float = 0.0                     # luma standard deviation (flat walls and skies are low)
    sharp_peak: float = -1.0                  # 90th percentile of per-tile Laplacian variance (focus where the subject is)
    error: Optional[str] = None


@dataclass
class JunkVerdict:
    asset_id: str
    reason: str                                # short rule name
    labels: List[Tuple[str, float]]            # top labels that drove the call
    text_coverage: float = 0.0
    text_chars: int = 0


@dataclass
class DuplicateGroup:
    kept: List[str]                            # asset ids kept (usually one)
    dropped: List[str]                         # asset ids suppressed
    max_distance: float = 0.0                  # largest edge inside the group


@dataclass
class CurationReport:
    total: int = 0
    kept: int = 0
    junk: List[JunkVerdict] = field(default_factory=list)
    groups: List[DuplicateGroup] = field(default_factory=list)  # only groups with >1 member
    failed: List[str] = field(default_factory=list)             # analysis failed, kept untouched
    seconds: float = 0.0

    @property
    def junk_count(self) -> int:
        return len(self.junk)

    @property
    def duplicate_count(self) -> int:
        return sum(len(g.dropped) for g in self.groups)

    def junk_by_reason(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for j in self.junk:
            out[j.reason] = out.get(j.reason, 0) + 1
        return out

    def summary(self) -> str:
        return (f"{self.total} assets -> {self.kept} kept: {self.junk_count} junk "
                f"{self.junk_by_reason()}, {self.duplicate_count} near-duplicates in "
                f"{len(self.groups)} groups, {len(self.failed)} unanalyzable, {self.seconds:.1f}s")


# ---------------------------------------------------------------------------
# Pure logic: grouping and selection (no Vision)
# ---------------------------------------------------------------------------

def is_edge(distance: float, dt_sec: Optional[float],
            dup: float = None, strict: float = None, window: float = None) -> bool:
    """True when two frames count as the same shot."""
    dup = DUP_DISTANCE if dup is None else dup
    strict = DUP_DISTANCE_STRICT if strict is None else strict
    window = TIME_WINDOW_SEC if window is None else window
    if distance < strict:
        return True
    if dt_sec is None:
        return False
    return distance < dup and abs(dt_sec) <= window


def rank_key(star: float, is_video_with_motion: bool, pixels: int, sharpness: float,
             blurry: bool, asset_id: str) -> tuple:
    """Sort key, best first when sorted descending. Order of preference:
    not blurry, higher star rating, moving video over still, more pixels,
    sharper, then id for determinism."""
    return (not blurry, round(star, 1), is_video_with_motion, pixels, round(sharpness, 1), _neg(asset_id))


class _neg(str):
    """String that sorts in reverse, so that ties break toward the smaller id."""
    def __lt__(self, other): return str.__gt__(self, other)
    def __gt__(self, other): return str.__lt__(self, other)
    def __le__(self, other): return str.__ge__(self, other)
    def __ge__(self, other): return str.__le__(self, other)


def connected_components(n: int, edges: Sequence[Tuple[int, int]]) -> List[List[int]]:
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    comps: Dict[int, List[int]] = {}
    for i in range(n):
        comps.setdefault(find(i), []).append(i)
    return [sorted(c) for c in comps.values()]


def select_keepers(order: Sequence[int], is_dup: Callable[[int, int], bool]) -> Tuple[List[int], Dict[int, int]]:
    """Greedy leader selection over one component.

    `order` lists member indices best first. A member is suppressed when it is a
    duplicate of an already kept leader; otherwise it becomes a leader itself.
    This keeps a distinct framing that was only linked to the group through a
    chain of intermediate frames. Returns (leaders, {suppressed: leader}).
    """
    leaders: List[int] = []
    suppressed: Dict[int, int] = {}
    for i in order:
        owner = next((l for l in leaders if is_dup(i, l)), None)
        if owner is None:
            leaders.append(i)
        else:
            suppressed[i] = owner
    return leaders, suppressed


def build_groups(ids: Sequence[str], dist: np.ndarray, times: Sequence[Optional[datetime]],
                 rank: Sequence[tuple], **thr) -> List[DuplicateGroup]:
    """Group assets by near-duplicate edges and choose keepers.

    ids/times/rank are parallel to the rows of the n x n distance matrix.
    Returns only groups that suppressed at least one member.
    """
    n = len(ids)

    def dt(i, j):
        if times[i] is None or times[j] is None:
            return None
        return (times[i] - times[j]).total_seconds()

    def dup(i, j):
        return is_edge(float(dist[i, j]), dt(i, j), **thr)

    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if dup(i, j)]
    groups: List[DuplicateGroup] = []
    for comp in connected_components(n, edges):
        if len(comp) < 2:
            continue
        order = sorted(comp, key=lambda i: rank[i], reverse=True)
        leaders, suppressed = select_keepers(order, dup)
        if not suppressed:
            continue
        mx = max(float(dist[i, j]) for i in comp for j in comp if i < j and dup(i, j))
        groups.append(DuplicateGroup(
            kept=[ids[i] for i in leaders],
            dropped=[ids[i] for i in order if i in suppressed],
            max_distance=mx))
    return groups


# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------

_CACHE_DIR = Path(CACHE_DIR) / "dedupe"


def _cache_key(asset: MediaAsset) -> str:
    p = Path(asset.file_path)
    try:
        st = p.stat()
        sig = f"{p}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        sig = f"{p}|missing"
    if asset.media_type == MediaType.VIDEO:
        sig += f"|{asset.best_subclip_in:.2f}|{asset.best_subclip_out:.2f}|{asset.duration_sec:.2f}"
    from src.ingest import raw
    if raw.is_raw(p):
        sig += f"|raw{raw.cache_signature(p)}"   # a RAW developer change re-makes the thumbnail
    return hashlib.sha1(f"v{CACHE_VERSION}|{THUMB_PX}|{sig}".encode()).hexdigest()[:20]


def _still_thumbnail(path: str, out: Path, max_px: int = THUMB_PX) -> None:
    """Oriented thumbnail through ImageIO (HEIC, JPEG); DNG ProRAW goes through the Core Image RAW developer."""
    from src.ingest import raw
    if raw.is_raw(path):
        raw.write_thumbnail(path, out, max_px, quality=90)
        return
    import Quartz
    from Foundation import NSURL
    src = Quartz.CGImageSourceCreateWithURL(NSURL.fileURLWithPath_(path), None)
    if src is None:
        raise RuntimeError("ImageIO cannot open file")
    opts = {
        Quartz.kCGImageSourceCreateThumbnailFromImageAlways: True,
        Quartz.kCGImageSourceCreateThumbnailWithTransform: True,
        Quartz.kCGImageSourceThumbnailMaxPixelSize: max_px,
        Quartz.kCGImageSourceShouldCacheImmediately: True,
    }
    im = Quartz.CGImageSourceCreateThumbnailAtIndex(src, 0, opts)
    if im is None:
        raise RuntimeError("ImageIO thumbnail failed")
    dest = Quartz.CGImageDestinationCreateWithURL(NSURL.fileURLWithPath_(str(out)), "public.jpeg", 1, None)
    Quartz.CGImageDestinationAddImage(dest, im, {Quartz.kCGImageDestinationLossyCompressionQuality: 0.9})
    if not Quartz.CGImageDestinationFinalize(dest):
        raise RuntimeError("cannot write thumbnail")


# Rough HLG to SDR for analysis only: bt2020 matrix to RGB, then lift contrast
# and saturation a little. Real grading is done by the render stage (plan D1).
_VIDEO_VF = "fps=3,scale={px}:-2:in_color_matrix=bt2020:flags=bilinear,format=rgb24,eq=contrast=1.12:saturation=1.3:gamma=0.9"


def _video_thumbnail(asset: MediaAsset, out: Path) -> float:
    """Extract the midpoint frame of the best subclip, return a motion score."""
    from PIL import Image
    dur = asset.duration_sec or 0.0
    a, b = asset.best_subclip_in, asset.best_subclip_out
    if b <= a or b > dur + 0.5:
        a, b = 0.0, max(dur, 0.5)
    b = min(b, a + 4.0)  # decode at most 4 s
    with tempfile.TemporaryDirectory(prefix="dd_") as td:
        cmd = ["ffmpeg", "-v", "error", "-hwaccel", "videotoolbox", "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}",
               "-i", asset.file_path, "-an", "-vf", _VIDEO_VF.format(px=THUMB_PX), "-q:v", "3",
               os.path.join(td, "f_%03d.jpg")]
        r = subprocess.run(cmd, capture_output=True, text=True)
        frames = sorted(Path(td).glob("f_*.jpg"))
        if not frames:  # retry without hwaccel
            r = subprocess.run([c for c in cmd if c not in ("-hwaccel", "videotoolbox")],
                               capture_output=True, text=True)
            frames = sorted(Path(td).glob("f_*.jpg"))
        if not frames:
            raise RuntimeError(f"ffmpeg produced no frame: {r.stderr[-200:]}")
        shutil.copy(frames[len(frames) // 2], out)
        small = []
        for f in frames:
            with Image.open(f) as im:
                small.append(np.asarray(im.convert("L").resize((96, 54)), dtype=np.float32))
    if len(small) < 2:
        return 0.0
    # Mean absolute change between the first and last sampled frame and between
    # neighbours; take the larger so slow pans and fast action both register.
    adj = float(np.mean([np.abs(small[i + 1] - small[i]).mean() for i in range(len(small) - 1)]))
    span = float(np.abs(small[-1] - small[0]).mean())
    return max(adj, span)


def _measure_luma(info: FrameInfo) -> None:
    from PIL import Image
    try:
        with Image.open(info.thumb_path) as im:
            g = np.asarray(im.convert("L"), dtype=np.float32)
        info.luma, info.luma_std = round(float(g.mean()), 2), round(float(g.std()), 2)
        lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
        h, w = lap.shape
        th, tw = max(1, h // 8), max(1, w // 8)
        tiles = [float(lap[y:y + th, x:x + tw].var()) for y in range(0, h - th + 1, th) for x in range(0, w - tw + 1, tw)]
        info.sharp_peak = round(float(np.percentile(tiles, 90)), 2) if tiles else info.sharpness
    except Exception:
        info.luma, info.luma_std = 128.0, 40.0


def _sharpness(path: Path) -> float:
    from PIL import Image
    with Image.open(path) as im:
        g = np.asarray(im.convert("L"), dtype=np.float32)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return float(lap.var())


# ---------------------------------------------------------------------------
# Vision analysis
# ---------------------------------------------------------------------------

def vision_available() -> bool:
    try:
        import Vision  # noqa: F401
        import Quartz  # noqa: F401
        return True
    except Exception:
        return False


def _vision_analyze(thumb: Path, info: FrameInfo) -> None:
    import Vision
    from Foundation import NSURL

    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(NSURL.fileURLWithPath_(str(thumb)), None)
    fp = Vision.VNGenerateImageFeaturePrintRequest.alloc().init()
    cl = Vision.VNClassifyImageRequest.alloc().init()
    face = Vision.VNDetectFaceRectanglesRequest.alloc().init()
    human = Vision.VNDetectHumanRectanglesRequest.alloc().init()
    text = Vision.VNRecognizeTextRequest.alloc().init()
    text.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelFast)
    text.setUsesLanguageCorrection_(False)
    ok, err = handler.performRequests_error_([fp, cl, face, human, text], None)
    if not ok:
        raise RuntimeError(f"Vision failed: {err}")

    obs = fp.results()
    if obs:
        info.vec = np.frombuffer(bytes(obs[0].data()), dtype=np.float32).copy()
    info.labels = {str(o.identifier()): round(float(o.confidence()), 4)
                   for o in (cl.results() or []) if o.confidence() >= 0.02}
    faces = face.results() or []
    info.faces = len(faces)
    info.face_area = max((f.boundingBox().size.width * f.boundingBox().size.height for f in faces), default=0.0)
    info.humans = len(human.results() or [])

    cov, chars, words = 0.0, 0, []
    for o in text.results() or []:
        cands = o.topCandidates_(1)
        if not cands or cands[0].confidence() < 0.4:
            continue
        s = str(cands[0].string())
        if sum(c.isalnum() for c in s) < 2:
            continue
        bb = o.boundingBox()
        cov += bb.size.width * bb.size.height
        chars += sum(c.isalnum() for c in s)
        words.append(s)
    info.text_coverage = round(min(cov, 1.0), 4)
    info.text_chars = chars
    info.text_sample = " ".join(words)[:120]


# ---------------------------------------------------------------------------
# Analysis with cache
# ---------------------------------------------------------------------------

_mem: Dict[str, FrameInfo] = {}
_mem_lock = threading.Lock()


def _load_cached(key: str, asset_id: str) -> Optional[FrameInfo]:
    meta, npy, jpg = (_CACHE_DIR / f"{key}.json"), (_CACHE_DIR / f"{key}.npy"), (_CACHE_DIR / f"{key}.jpg")
    if not (meta.exists() and jpg.exists()):
        return None
    try:
        d = json.loads(meta.read_text())
        info = FrameInfo(asset_id=asset_id, thumb_path=str(jpg), **{k: v for k, v in d.items() if k not in ("asset_id", "thumb_path", "vec")})
        info.vec = np.load(npy) if npy.exists() else None
        return info
    except Exception:
        return None


def _store(key: str, info: FrameInfo) -> None:
    d = asdict(info)
    d.pop("vec")
    tmp = _CACHE_DIR / f"{key}.json.tmp"
    tmp.write_text(json.dumps(d))
    if info.vec is not None:
        np.save(_CACHE_DIR / f"{key}.npy.tmp.npy", info.vec)
        os.replace(_CACHE_DIR / f"{key}.npy.tmp.npy", _CACHE_DIR / f"{key}.npy")
    os.replace(tmp, _CACHE_DIR / f"{key}.json")


def is_cached(asset: MediaAsset) -> bool:
    """True when ``analyze(asset)`` would be served from the cache (no work, no writes)."""
    key = _cache_key(asset)
    return (_CACHE_DIR / f"{key}.json").exists() and (_CACHE_DIR / f"{key}.jpg").exists()


def cached_info(asset: MediaAsset) -> Optional[FrameInfo]:
    """The cached analysis, or None when there is none. Never computes."""
    return _load_cached(_cache_key(asset), asset.id)


def analyze(asset: MediaAsset) -> FrameInfo:
    """Representative frame plus Vision analysis for one asset (cached)."""
    import objc
    key = _cache_key(asset)
    with _mem_lock:
        if key in _mem:
            return _mem[key]
    info = _load_cached(key, asset.id)
    if info is not None and (info.luma < 0 or info.sharp_peak < 0) and info.error is None:
        _measure_luma(info)
        _store(key, info)
    if info is None:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        jpg = _CACHE_DIR / f"{key}.jpg"
        info = FrameInfo(asset_id=asset.id, thumb_path=str(jpg))
        try:
            with objc.autorelease_pool():
                if asset.media_type == MediaType.VIDEO:
                    info.motion = _video_thumbnail(asset, jpg)
                else:
                    _still_thumbnail(asset.file_path, jpg)
                info.sharpness = round(_sharpness(jpg), 2)
                _measure_luma(info)
                _vision_analyze(jpg, info)
        except Exception as e:  # keep the asset, never drop on analysis failure
            logger.warning("dedupe: cannot analyze %s: %s", asset.id, e)
            info.error = str(e)
        if info.error is None:
            _store(key, info)
    with _mem_lock:
        _mem[key] = info
    return info


_WARM_NAMES = ("CGImageSourceCreateWithURL", "CGImageSourceCreateThumbnailAtIndex", "CGImageDestinationCreateWithURL",
               "CGImageDestinationAddImage", "CGImageDestinationFinalize", "kCGImageSourceCreateThumbnailFromImageAlways",
               "kCGImageSourceCreateThumbnailWithTransform", "kCGImageSourceThumbnailMaxPixelSize",
               "kCGImageSourceShouldCacheImmediately", "kCGImageDestinationLossyCompressionQuality")


def _warm_frameworks() -> None:
    """pyobjc binds framework names lazily, and two threads asking for a not yet bound name at once can fail with a
    KeyError (seen as 'cannot analyze' on a cold start). Bind the ones the workers use once, before they start."""
    try:
        import Quartz
        for name in _WARM_NAMES:
            getattr(Quartz, name, None)
    except Exception:  # noqa: BLE001  without the frameworks every asset is unanalyzable anyway, and says so
        pass


def analyze_many(assets: Sequence[MediaAsset], workers: int = 8) -> Dict[str, FrameInfo]:
    _warm_frameworks()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        infos = list(ex.map(analyze, assets))
    return {a.id: i for a, i in zip(assets, infos)}


def feature_distance(a: MediaAsset, b: MediaAsset) -> float:
    """Vision feature print distance between two assets' representative frames.

    Euclidean distance between the Vision feature print vectors, identical to
    VNFeaturePrintObservation.computeDistance (checked in tests). Returns
    float('inf') when either asset could not be analyzed. Cached.
    """
    ia, ib = analyze(a), analyze(b)
    if ia.vec is None or ib.vec is None:
        return float("inf")
    return float(np.linalg.norm(ia.vec - ib.vec))


def is_duplicate_pair(a: MediaAsset, b: MediaAsset) -> bool:
    """True when the two assets count as the same shot under the module's
    thresholds (distance plus capture time). Use this, not a bare distance
    comparison, for the planner's final "no two shots in the film" assertion."""
    dt = None
    if a.created_at is not None and b.created_at is not None:
        dt = (a.created_at - b.created_at).total_seconds()
    return is_edge(feature_distance(a, b), dt)


def distance_matrix(vecs: Sequence[Optional[np.ndarray]]) -> np.ndarray:
    n = len(vecs)
    d = np.full((n, n), np.inf, dtype=np.float64)
    ok = [i for i, v in enumerate(vecs) if v is not None]
    if ok:
        m = np.stack([vecs[i] for i in ok]).astype(np.float64)
        sq = (m * m).sum(1)
        dd = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * m @ m.T, 0.0))
        d[np.ix_(ok, ok)] = dd
    np.fill_diagonal(d, 0.0)
    return d


# ---------------------------------------------------------------------------
# Junk classifier
# ---------------------------------------------------------------------------

_DOC_LABELS = ("document", "map", "printed_page", "receipt", "handwriting")
_PLAIN_LABELS = ("textile", "curtain", "bedding", "dashboard", "seat")


def _score(labels: Dict[str, float], names: Sequence[str]) -> float:
    return max((labels.get(n, 0.0) for n in names), default=0.0)


def classify_junk(info: FrameInfo) -> Optional[JunkVerdict]:
    """Return a verdict when the frame is a sign, board, map, document,
    screenshot, store aisle or people-free plain interior, else None.

    Whitelist, checked first: a detected face, or food and tableware, is never
    junk. Rules below the whitelist apply only when nobody is in frame, except
    the store rule, which tolerates a single passer-by.
    """
    L = info.labels
    top = sorted(L.items(), key=lambda kv: -kv[1])[:4]

    def verdict(reason: str) -> JunkVerdict:
        return JunkVerdict(info.asset_id, reason, top, info.text_coverage, info.text_chars)

    if info.faces >= 1 or _score(L, ("food", "plate")) >= FOOD_KEEP_SCORE:
        return None
    nobody = info.humans == 0

    if L.get("screenshot", 0.0) >= JUNK_SCREENSHOT_SCORE and nobody:
        return verdict("screenshot")
    if nobody and _score(L, _DOC_LABELS) >= JUNK_DOC_SCORE and L.get("machine", 0.0) < JUNK_MACHINE_VETO:
        return verdict("document_or_map")
    if nobody and info.text_chars >= JUNK_TEXT_CHARS and L.get("outdoor", 0.0) < OUTDOOR_VETO:
        return verdict("text_heavy")
    if nobody and _score(L, ("sign", "street_sign")) >= JUNK_SIGN_SCORE:
        return verdict("sign")
    if L.get("interior_shop", 0.0) >= JUNK_STORE_SCORE and info.humans <= JUNK_STORE_MAX_HUMANS:
        return verdict("store")
    if nobody and _score(L, _PLAIN_LABELS) >= JUNK_PLAIN_SCORE:
        return verdict("plain_interior")
    if L.get("license_plate", 0.0) >= JUNK_PLATE_SCORE:
        return verdict("license_plate")
    if L.get("machine", 0.0) >= 0.8 and _score(L, ("wheel", "tire", "rim")) >= 0.7:
        return verdict("vehicle_closeup")
    if _score(L, ("art", "decoration", "frame")) >= 0.7 and info.text_chars >= 20:
        return verdict("framed_sign")
    if _score(L, ("atm", "keypad")) >= JUNK_PAYMENT_SCORE and info.text_chars >= JUNK_PAYMENT_CHARS:
        return verdict("payment_display")
    if nobody and L.get("kitchen", 0.0) >= JUNK_KITCHEN_SCORE:
        return verdict("kitchen")
    if (nobody and _score(L, ("hospital",)) >= JUNK_CLINICAL_SCORE
            and L.get("outdoor", 0.0) < JUNK_INTERIOR_OUTDOOR_VETO):
        return verdict("service_interior")
    if (_score(L, ("car", "automobile", "vehicle")) >= JUNK_VEHICLE_INTERIOR
            and _score(L, ("seat", "dashboard", "steering_wheel", "car_seat")) >= JUNK_VEHICLE_INTERIOR):
        return verdict("vehicle_interior")
    return None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def _is_moving_video(asset: MediaAsset, info: FrameInfo) -> bool:
    return asset.media_type == MediaType.VIDEO and info.motion >= MOTION_MIN


def filter_assets(assets: List[MediaAsset], workers: int = 8) -> Tuple[List[MediaAsset], CurationReport]:
    """Drop junk frames and near-duplicates. Returns (kept, report).

    `kept` holds the original asset objects in their original order. Call this
    on scored assets, before chapter selection. Assets that Vision cannot
    analyze are kept untouched and listed in report.failed.
    """
    import time
    t0 = time.time()
    rep = CurationReport(total=len(assets))
    infos = analyze_many(assets, workers=workers)

    junk_ids = set()
    for a in assets:
        info = infos[a.id]
        if info.error:
            rep.failed.append(a.id)
            continue
        v = classify_junk(info)
        if v is not None:
            rep.junk.append(v)
            junk_ids.add(a.id)

    cand = [a for a in assets if a.id not in junk_ids and not infos[a.id].error]
    vecs = [infos[a.id].vec for a in cand]
    dist = distance_matrix(vecs)
    sharp_ref = np.array([infos[a.id].sharpness for a in cand])

    # blurry flag is relative to the sharpest member among its near neighbours
    def rank_for(i: int) -> tuple:
        a, info = cand[i], infos[cand[i].id]
        near = [j for j in range(len(cand)) if dist[i, j] < DUP_DISTANCE]
        ref = sharp_ref[near].max() if near else info.sharpness
        blurry = info.sharpness < BLUR_ABS_FLOOR and info.sharpness < BLUR_REL_FRACTION * ref
        return rank_key(a.star_rating, _is_moving_video(a, info), a.width * a.height,
                        info.sharpness, blurry, a.id)

    ranks = [rank_for(i) for i in range(len(cand))]
    rep.groups = build_groups([a.id for a in cand], dist, [a.created_at for a in cand], ranks)
    dropped = {d for g in rep.groups for d in g.dropped}

    kept = [a for a in assets if a.id not in junk_ids and a.id not in dropped]
    rep.kept = len(kept)
    rep.seconds = time.time() - t0
    return kept, rep
