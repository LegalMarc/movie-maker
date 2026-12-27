"""Match the two phones (C2): a bounded white-balance gain (and, from project-wide evidence only, an exposure offset) that
brings the shots of the other camera toward the colour of the chapter's reference camera.

What it is for, and what the measurement said
---------------------------------------------
C1 (``correction.py``) corrects every shot on its own evidence. A shot whose own evidence is weak (no clear neutral, a large
cast that C1 damped, frames that disagree) keeps part of its error. The other phone usually stood at the same place a few
minutes earlier or later, in the same light, and its trusted shots are a second opinion that costs nothing: the neutral
surfaces in both pictures should be the same colour. This module takes that second opinion, only where C1 was unsure, only
from partners C1 trusted, and only as much as the evidence supports.

The measured difference between the two phones themselves is small once C1 has run: on 1,092 shot pairs captured within three
minutes of each other the median difference of the neutral surfaces is under 1 percent in red and blue. So there is no large per-camera correction to apply. What there is: shots whose own estimate was weak,
which disagree with several confident partners by several percent. Those get a match.

How a difference is measured
----------------------------
Every shot is reduced to a small signal thumbnail (``THUMB_BLOCK`` pixel blocks of a 512 pixel frame, up to three frames for
a video), cached under ``<cache>/match/``. Two shots are compared in what the viewer sees: each thumbnail goes through its own
C1 correction and the look (``correction_measure.graded``) and is decoded to display-linear light. The statistic is the
colour of the neutral surfaces: the median of the ``NEUTRAL_TAKE`` least coloured pixels of the mid-tone band, as red and blue
against green in the log domain (the same idea as C1's and C8's white-balance estimators, which is why it is tight: the median
absolute difference between two shots of one place is 4 percent, against 20 to 28 percent for whole-frame channel statistics,
which are mostly content). The iteration in ``solve_wb`` finds the scene-linear gain that gives the other shot the partners'
neutral colour through the real pipeline.

Where the evidence comes from (``tier``), best first
    pair       the shot's own partners: shots of the reference camera captured within ``PAIR_SEC`` and ``PAIR_KM`` of it
               (capture time and GPS; a phone without GPS borrows its position from the geotagged shots nearest in time,
               ``geo.gps``), whose C1 white balance was trusted, plus the chapter's reference shot when it is close in time
               (or whenever a person named it)
    chapter    the other shots of the chapter that have pair evidence, pooled, when the shot has none of its own
    profile    the project's profile of the two cameras: the same estimate over a time-spread sample of the whole library

How much is applied. The full gain is scaled by (1 - C1's own confidence in the shot), because C1 already applied that share
of what it believed; by n / (n + 1) for n effective partners (the split-half reliability of one partner is about one half:
the shot's difference to its partners is real structure, but one partner is a noisy witness of it); by how well the partners
agree; and by the project strength. Pooled tiers must also be statistically significant (twice their standard error). The
result is bounded to ``WB_MAX`` against green, snapped to C1's quantisation steps, and not applied at all when it is more than
``TOO_BIG`` times the bound (that is the light changing between the shots, not a camera). Exposure is estimated from the
project-wide sample only, because the exposure difference of two shots of one place is mostly framing; it is bounded to
``EV_MAX`` and on the real project it is below the 0.1 stop step. Every shot that gets no match records why not.

The reference of a chapter is the shot of the camera with more shots in that chapter that C1 trusted most, or the shot a person
named (``camera_match: {reference: <asset id>}`` on the chapter in story.yaml, or ``match_reference`` in the review decisions).
Its camera is the standard of the chapter. The match composes with C1 as one more scene-linear gain, so it stays valid when
the working space of the correction changes.
"""
from __future__ import annotations

from src.core import codeid

import dataclasses
import hashlib
import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.render import color, correction as C, correction_measure as CM, working as W

logger = logging.getLogger(__name__)

MATCH_VERSION = 1             # bump when what a match record stores or how a match is chosen changes

# ---- thumbnails
THUMB_BLOCK = 8               # a 512 pixel frame is averaged in 8x8 blocks: 64x36 pixels, 2304 per frame

# ---- the statistic
NEUTRAL_LO, NEUTRAL_HI = 0.04, 0.80   # display-linear luma band the neutral surfaces are taken from
NEUTRAL_TAKE = 0.08           # share of the band's pixels (the least coloured) that count as neutral surfaces
MIN_PIXELS = 300              # pixels a shot needs inside the band
SOLVE_STEPS = 6
SOLVE_DAMP = 0.9
SOLVE_TOL = 0.003             # log gain: the iteration stops when the remaining difference is below this

# ---- partners
PAIR_SEC = 180.0              # captured within this many seconds of each other ("a few minutes")
PAIR_KM = 0.10                # and within this distance, both positions measured
PAIR_KM_INFERRED = 0.30       # ... when a position was borrowed from neighbours in time
MAX_PARTNERS = 5              # partners per shot, nearest in time first
REF_SEC = 1800.0              # the chapter's reference shot counts as a partner when it is this close in time (a named one always)
PARTNER_CONF_OK, PARTNER_CONF_BAD = 0.9, 0.5   # C1 white-balance confidence at which a partner is fully / not at all trusted
CHROMA_OK, CHROMA_BAD = 4.0, 9.0     # median CIELAB chroma of the neutral surfaces: at 4 they are neutral, at 9 they are not
AGREE_OK, AGREE_BAD = 0.03, 0.08     # weighted spread (log gain) of the partners' neutral colours
WITNESS_GAP_SEC = 90.0        # video clips of one camera whose capture starts within this many seconds of the end of the previous one are one take: one witness (IMG_1570 and IMG_1571 of the film start 62 s after the first ends)
BURST_SEC = 2.0               # photos of one camera this close together are a burst: one witness
MIN_NEFF = 0.8                # effective partners a shot needs for a pair-tier match
K_PAIR = 1.0                  # pseudo-count of the n / (n + K) reliability of a shot's partners

# ---- pooled tiers
CHAPTER_MIN_SHOTS = 3         # shots with pair evidence a chapter needs before its pooled estimate is used
PROFILE_MIN_SHOTS = 8
PROFILE_MAX_SHOTS = 40        # library shots sampled (spread over time) for a camera profile
K_POOL = 3.0
SIGNIFICANCE = 2.0            # a pooled estimate must exceed this many standard errors
POOL_AGREE_BAD = 0.15         # a pool whose spread (weighted standard deviation, log gain) exceeds this is not one population

# ---- what may be applied
WB_MAX = 0.10                 # largest red or blue gain change against green
EV_MAX = 0.3                  # stops
TOO_BIG = 2.0                 # an estimate beyond this many times the bound is the light, not the camera

LUMA = W.LUMA_709              # the weights of the picture the viewer sees: the neutral band, and a gain split into white balance and exposure
NO_NEUTRAL = "no neutral surface of its own"   # the reason of a shot the statistic cannot describe, so no pooled tier is applied to it


# ------------------------------------------------------------------------------------------------ records

# The match is expressed in Rec.709 terms, the terms the phones differ in and its gates (WB_MAX, TOO_BIG, the 1 percent steps,
# SIGNIFICANCE) were calibrated in: a log gain ``g`` is the gain a viewer's neutral needs in Rec.709 linear light, ``Match.wb`` is
# luma-normalised with Rec.709 weights, and only at the moment a gain is applied to a shot (``gain_2020``) does it become the diagonal
# working-space (BT.2020) gain that gives a neutral grey the same change. C1's gates do the same (``correction_measure.gate_matrix``).
def gain_2020(g709) -> np.ndarray:
    """The working-space gain (red, green, blue) that does to a neutral grey what the Rec.709 gain ``g709`` does."""
    return W.M_709_TO_2020 @ np.asarray(g709, dtype=np.float64)


def _norm709(g: np.ndarray) -> np.ndarray:
    return g / float(np.dot(LUMA, g))


def _bounded709(wb: Sequence[float], limit: float) -> np.ndarray:
    """Red and blue held within ``limit`` of green (as ``correction.bounded_wb``, in Rec.709 terms), luma-normalised."""
    r = float(np.clip(wb[0] / wb[1], 1.0 / (1.0 + limit), 1.0 + limit))
    b = float(np.clip(wb[2] / wb[1], 1.0 / (1.0 + limit), 1.0 + limit))
    return _norm709(np.array([r, 1.0, b]))


def _quantise709(wb: Sequence[float], ev: float) -> Tuple[Tuple[float, float, float], float]:
    """C1's steps (``QUANT_WB`` of red and blue against green, ``QUANT_EV`` of exposure toward zero), in Rec.709 terms."""
    r, b = (round((wb[i] / wb[1]) / CM.QUANT_WB) * CM.QUANT_WB for i in (0, 2))
    n = _norm709(np.array([r, 1.0, b]))
    q = float(np.sign(ev) * np.floor(abs(ev) / CM.QUANT_EV + 1e-9) * CM.QUANT_EV) + 0.0
    return (float(n[0]), float(n[1]), float(n[2])), q


@dataclass(frozen=True)
class Match:
    """The match component of one shot's correction (applied on top of C1): white balance (luma-normalised in Rec.709 terms),
    exposure, the evidence it stands on and a plain reason."""
    wb: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    ev: float = 0.0
    confidence: float = 0.0                     # the share of the full difference that was applied, 0..1
    tier: str = ""                              # pair | chapter | profile
    partners: Tuple[str, ...] = ()              # asset ids of the shots compared with
    reference: Optional[str] = None             # asset id of the chapter's reference shot
    reasons: Tuple[str, ...] = ()

    def is_identity(self) -> bool:
        return self.ev == 0.0 and all(abs(w - 1.0) < 1e-9 for w in self.wb)

    def gain(self) -> Tuple[float, float, float]:
        """The working-space gain to multiply onto the shot's correction (``gain_2020`` of the Rec.709 gain and exposure)."""
        g = gain_2020(np.asarray(self.wb) * 2.0 ** self.ev)
        return (float(g[0]), float(g[1]), float(g[2]))

    def to_json(self) -> dict:
        return {"wb": [round(x, 5) for x in self.wb], "ev": round(self.ev, 3), "confidence": round(self.confidence, 3), "tier": self.tier,
                "partners": list(self.partners), "reference": self.reference, "reasons": list(self.reasons)}

    @staticmethod
    def from_json(d: dict) -> "Match":
        return Match(tuple(float(x) for x in d["wb"]), float(d["ev"]), float(d.get("confidence", 0.0)), d.get("tier", ""),  # type: ignore[arg-type]
                     tuple(d.get("partners", ())), d.get("reference"), tuple(d.get("reasons", ())))


def apply(corr: Optional[C.Correction], match: Optional[Match]) -> Optional[C.Correction]:
    """The shot's C1 correction with its match multiplied in: ``None`` when neither does anything."""
    if match is None or match.is_identity():
        return corr
    base = corr or C.Correction()
    g = tuple(float(a * b) for a, b in zip(base.gain, match.gain()))
    out = dataclasses.replace(base, gain=g)   # keeps the saturation and the tone-curve slot (C6)
    return None if out.is_identity() else out


@dataclass(frozen=True)
class Capture:
    """Where and when one library asset was captured."""
    asset_id: str
    camera: Optional[str]
    created_at: Optional[datetime]
    lat: Optional[float] = None
    lon: Optional[float] = None
    inferred: bool = False
    path: str = ""
    video: bool = False
    duration: float = 0.0


def capture_index(assets: Iterable) -> Dict[str, Capture]:
    """{asset id: Capture} from ``MediaAsset`` objects (positions already inferred, clocks already offset)."""
    out: Dict[str, Capture] = {}
    for a in assets:
        out[a.id] = Capture(a.id, a.camera_model, a.created_at, a.gps_lat, a.gps_lon, bool(a.gps_inferred), str(a.file_path),
                            a.media_type.value == "video", float(a.duration_sec or 0.0))
    return out


def load_capture_index(cache_dir: Path, manifest=None) -> Dict[str, Capture]:
    """The capture index from the ingest scan cache (``<cache>/scan_manifest.json``, what ``prepare_assets`` reads), with the
    manifest's per-camera clock offsets and the position inference applied the way the planner applies them. Empty when
    there is no scan cache."""
    p = Path(cache_dir) / "scan_manifest.json"
    try:
        from src.core.models import MediaAsset
        from src.geo.gps import apply_camera_offsets, infer_gps
        assets = [MediaAsset.model_validate(x) for x in json.loads(p.read_text())]
        offsets = getattr(manifest, "camera_offsets", None) or {}
        if offsets:
            apply_camera_offsets(assets, offsets)
        infer_gps(assets)
    except (OSError, ValueError) as e:
        logger.debug("camera match: no capture index (%s)", e)
        return {}
    return capture_index(assets)


def _km(a: Capture, b: Capture) -> Optional[float]:
    if None in (a.lat, a.lon, b.lat, b.lon):
        return None
    from src.core.manifest import haversine_km
    return float(haversine_km(a.lat, a.lon, b.lat, b.lon))


def same_moment(a: Capture, b: Capture, sec: float = PAIR_SEC) -> Optional[float]:
    """The time apart (seconds) when two assets were captured within ``sec`` of each other at the same place, else None. A
    phone with no position at all is placed by time only."""
    if a.created_at is None or b.created_at is None:
        return None
    try:
        dt = abs((a.created_at - b.created_at).total_seconds())
    except TypeError:   # one clock with a time zone and one without: they cannot be compared
        return None
    if dt > sec:
        return None
    km = _km(a, b)
    if km is not None and km > (PAIR_KM_INFERRED if (a.inferred or b.inferred) else PAIR_KM):
        return None
    return float(dt)


# ------------------------------------------------------------------------------------------------ thumbnails

def block_mean(frame: np.ndarray, k: int = THUMB_BLOCK) -> np.ndarray:
    h, w = (frame.shape[0] // k) * k, (frame.shape[1] // k) * k
    return frame[:h, :w].reshape(h // k, k, w // k, k, 3).mean(axis=(1, 3))


def thumbs_from_frames(frames: Sequence[np.ndarray]) -> np.ndarray:
    """(N, 3) float16 signal pixels of all frames of a shot, block averaged."""
    return np.concatenate([block_mean(f).reshape(-1, 3) for f in frames]).astype(np.float16)


def thumb_signature() -> str:
    """Hash of the thumbnail constants and of the code that makes them (so changing either re-measures)."""
    h = hashlib.sha256()
    h.update(f"{MATCH_VERSION}|{THUMB_BLOCK}|{CM.FRAME_SIDE}|{CM.FRACTIONS}|{CM.estimator_signature()}".encode())
    for fn in (block_mean, thumbs_from_frames, CM.read_video_frames, CM.frame_times, color.still_encoded, color._pil_encoded, color._array16_encoded, color._decode_rows, color.capture_picture):
        h.update(codeid.source(fn).encode())
    return h.hexdigest()[:12]


@dataclass
class Thumbs:
    """A shot as the match reads it: pooled pixels in the encoded working space, the source kind and C1's measurement from the same frames."""
    sig: np.ndarray            # (N, 3) float32, encoded working space 0..1 (``working.encode``): the same for every source kind
    hlg: bool                  # the source kind, for the records only: grading no longer depends on it
    auto: C.Auto               # C1's automatic correction at full strength


def canonical_range(duration: float) -> Tuple[float, float]:
    """The part of a library video that stands in for it: the middle of its first minute, at most 3 seconds."""
    d = min(max(duration, 0.0), 3.0)
    return max(0.0, (min(duration, 60.0) - d) / 2.0), d


def thumbs_key(src: Path, kind: str, source_in: float, duration: float, speed: float, look: str, extra: str = "") -> str:
    return CM.record_key(src, kind, source_in, duration, speed, look, f"match|{thumb_signature()}|{extra}")


def _thumbs_path(cache_dir: Path, key: str) -> Path:
    return Path(cache_dir) / "match" / f"{key}.npz"


def load_thumbs(cache_dir: Path, key: str) -> Optional[Thumbs]:
    try:
        z = np.load(_thumbs_path(cache_dir, key), allow_pickle=False)
        return Thumbs(z["sig"].astype(np.float32), bool(z["hlg"]), C.Auto.from_json(json.loads(str(z["auto"]))))
    except (OSError, ValueError, KeyError):
        return None


def store_thumbs(cache_dir: Path, key: str, t: Thumbs) -> None:
    p = _thumbs_path(cache_dir, key)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part.npz")
    np.savez_compressed(tmp, sig=t.sig.astype(np.float16), hlg=np.array(t.hlg), auto=json.dumps(t.auto.to_json()))
    tmp.replace(p)


def measure_thumbs(path: Path, video: bool, source_in: float, duration: float, speed: float, look: str, cache_dir: Path,
                   probe: Callable, load_still: Callable, measure: bool = True) -> Optional[Thumbs]:
    """The cached thumbnails of a shot (decoded now when missing and ``measure``). C1's own measurement of the same frames
    comes along, so a partner's confidence is known without a second look."""
    from src.ingest import raw
    key = thumbs_key(path, "video" if video else "photo", source_in if video else 0.0, duration if video else 0.0,
                     speed if video else 1.0, look, "" if video or not raw.is_raw(path) else raw.cache_signature(path))
    t = load_thumbs(cache_dir, key)
    if t is not None or not measure:
        return t
    if video:
        info = probe(path)
        hlg = bool(info["hlg"])
        frames = CM.read_video_frames(path, CM.frame_times(source_in, duration, speed), info)
    else:
        hlg = False
        frames = [color.still_encoded(load_still(path), CM.FRAME_SIDE)]
    if not frames:
        return None
    rec = CM.analyse(frames, look, hlg=hlg)
    t = Thumbs(thumbs_from_frames(frames).astype(np.float32), hlg, C.Auto.from_json(rec["auto"]))
    store_thumbs(cache_dir, key, t)
    return t


# ------------------------------------------------------------------------------------------------ the statistic

@dataclass
class Neutral:
    """The colour of a shot's neutral surfaces as the viewer sees them."""
    lr: float          # log(red / green) of the median neutral pixel, display-linear
    lb: float          # log(blue / green)
    chroma: float      # median CIELAB chroma of those pixels (small: they really are neutral)
    luma: float        # median display-linear luma of the whole band


def output_linear(sig: np.ndarray, corr: Optional[C.Correction], look: str) -> np.ndarray:
    """What these working-space pixels look like after the shot's correction and the look, at the exposure they were captured at, as
    display-linear light (the sRGB curve, which is how C8 reads the master). Not the lattice: the render's gain and shoulder are left
    out (``color.capture_picture``), because this statistic was calibrated on pictures as the camera rendered them. The render gain
    puts the neutral band into the shoulder, which compresses the red and blue gaps between two cameras (a 0.123 red gap read 0.082)
    and shifts the chroma of the neutrals the gates read. The shot's highlight curve (C6) is left out for the same reason: it is chosen on the
    render's lattice and rolls off from 0.30 working light, inside this neutral band, which would read the curve instead of the cameras."""
    x = np.asarray(sig, dtype=np.float32)
    if C.has_table(corr):
        x = C.apply_shaper(x, C.shaper_table(corr).astype(np.float32))
    return W.srgb_eotf(color.atlantic_look(color.capture_picture(W.decode(x.astype(np.float64)))))


def neutral_of(sig: np.ndarray, corr: Optional[C.Correction], look: str) -> Optional[Neutral]:
    """The neutral-surface statistic of a shot after ``corr`` and the look; None when too few pixels fall inside the band."""
    from src.qa import colour as Q
    lin = output_linear(sig, corr, look)
    y = lin @ LUMA
    keep = (y >= NEUTRAL_LO) & (y <= NEUTRAL_HI)
    if int(keep.sum()) < MIN_PIXELS:
        return None
    x = lin[keep]
    lab = Q.rgb_to_lab(255.0 * W.srgb_oetf(np.clip(x, 0.0, 1.0)))
    cs = np.hypot(lab[:, 1], lab[:, 2])
    k = max(20, int(NEUTRAL_TAKE * len(x)))
    pick = np.argpartition(cs, k - 1)[:k]
    med = np.median(np.maximum(x[pick], 1e-5), axis=0)
    return Neutral(float(np.log(med[0] / med[1])), float(np.log(med[2] / med[1])), float(np.median(cs[pick])), float(np.median(y[keep])))


def _scaled(corr: Optional[C.Correction], g: np.ndarray) -> C.Correction:
    base = corr or C.Correction()
    return dataclasses.replace(base, gain=tuple(float(v) for v in np.asarray(base.gain) * gain_2020(np.exp(g))))   # type: ignore[arg-type]


def solve_wb(sig: np.ndarray, corr: Optional[C.Correction], look: str, target: Tuple[float, float]) -> Optional[np.ndarray]:
    """The log gain (red, blue; green fixed) that, multiplied onto ``corr``, gives the shot the neutral colour ``target``
    (log red/green, log blue/green) through the real pipeline. A damped fixed point iteration: the look is smooth, so its
    output moves about one-for-one with the gain. None when the shot cannot be measured."""
    g = np.zeros(3)
    for _ in range(SOLVE_STEPS):
        n = neutral_of(sig, _scaled(corr, g), look)
        if n is None:
            return None
        resid = np.array([target[0] - n.lr, 0.0, target[1] - n.lb])
        if float(np.max(np.abs(resid))) < SOLVE_TOL:
            break
        g = g + SOLVE_DAMP * resid
    return g[[0, 2]]


def solve_ev(sig: np.ndarray, corr: Optional[C.Correction], look: str, target_luma: float) -> Optional[float]:
    """The exposure change in stops that gives the shot the band median luma ``target_luma`` through the real pipeline."""
    ev = 0.0
    for _ in range(SOLVE_STEPS):
        n = neutral_of(sig, _scaled(corr, np.full(3, ev * np.log(2.0))), look)
        if n is None:
            return None
        resid = float(np.log2(target_luma / max(n.luma, 1e-6)))
        if abs(resid) < 0.01:
            break
        ev += SOLVE_DAMP * resid
    return float(ev)


def split_gain(g: np.ndarray) -> Tuple[Tuple[float, float, float], float]:
    """A log channel gain as (luma-normalised white-balance gains, exposure in stops)."""
    lin = np.exp(g)
    luma = float(LUMA @ lin)
    wb = _norm709(lin)
    return (float(wb[0]), float(wb[1]), float(wb[2])), float(np.log2(luma))


def _ramp(x: float, ok: float, bad: float) -> float:
    """1 at ``ok``, 0 at ``bad``, linear between (works whichever of the two is larger)."""
    return float(np.clip((x - bad) / (ok - bad), 0.0, 1.0))


def weighted_median(v: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = np.cumsum(w)
    return float(v[min(int(np.searchsorted(c, 0.5 * c[-1])), len(v) - 1)])


def weighted_dev(v: np.ndarray, w: np.ndarray) -> float:
    """Weighted mean absolute deviation from the weighted median: unlike the median absolute deviation it sees a population
    that splits in two halves."""
    return float(np.sum(w * np.abs(v - weighted_median(v, w))) / np.sum(w))


# ------------------------------------------------------------------------------------------------ the sources of thumbnails

@dataclass(frozen=True)
class Shot:
    """One shot of the storyboard as the match sees it."""
    clip_id: str
    asset_id: str
    group: str                    # the chapter id, or "cold_open" / "reprise"
    camera: Optional[str]
    path: str
    video: bool
    source_in: float = 0.0
    duration: float = 0.0
    speed: float = 1.0


class ThumbSource:
    """Thumbnails of shots (their own range) and of library assets (a canonical range), measured on demand in a thread pool
    and remembered. ``measure`` false reads the cache only and records what was missing."""

    def __init__(self, look: str, cache_dir: Path, probe: Optional[Callable], load_still: Optional[Callable], jobs: int = 3, measure: bool = True):
        self.look, self.cache_dir, self.probe, self.load_still, self.jobs, self.measure = look, Path(cache_dir), probe, load_still, jobs, measure
        self._mem: Dict[str, Optional[Thumbs]] = {}
        self._lock = threading.Lock()
        self.missing = False

    def _args(self, item) -> Tuple[Path, bool, float, float, float]:
        if isinstance(item, Shot):
            return Path(item.path), item.video, item.source_in, item.duration, item.speed
        a, b = canonical_range(item.duration) if item.video else (0.0, 0.0)
        return Path(item.path), item.video, a, b, 1.0

    def _id(self, item) -> str:
        path, video, a, b, sp = self._args(item)
        return f"{path}|{video}|{a:.3f}|{b:.3f}|{sp:.3f}"

    def get(self, item) -> Optional[Thumbs]:
        ident = self._id(item)
        with self._lock:
            if ident in self._mem:
                return self._mem[ident]
        path, video, a, b, sp = self._args(item)
        t: Optional[Thumbs] = None
        try:
            t = measure_thumbs(path, video, a, b, sp, self.look, self.cache_dir, self.probe, self.load_still, self.measure)  # type: ignore[arg-type]
        except Exception as e:  # noqa: BLE001  an unreadable source is reported by the render itself
            logger.warning("camera match: could not read %s: %s", path.name, e)
        if t is None and not self.measure:
            self.missing = True
        with self._lock:
            self._mem[ident] = t
        return t

    def prefetch(self, items: Sequence) -> None:
        todo = list({self._id(i): i for i in items}.values())
        if len(todo) > 1 and self.measure:
            with ThreadPoolExecutor(max_workers=max(1, self.jobs)) as ex:
                list(ex.map(self.get, todo))
        else:
            for i in todo:
                self.get(i)


# ------------------------------------------------------------------------------------------------ evidence

@dataclass
class Evidence:
    """What one shot's partners say: the log gain (red, blue) that gives the shot their neutral colour, and how reliable that is."""
    g: np.ndarray                  # (2,) log gain of red and blue against green
    n_eff: float                   # summed partner weights
    agree: float                   # 0..1, how well the partners agree with each other
    partners: Tuple[str, ...]
    ev: Optional[float] = None     # exposure in stops that gives the band median luma of the partners (only where asked for)


def partner_candidates(cap: Capture, ref_camera: str, library: Dict[str, Capture], limit: int = MAX_PARTNERS * 2) -> List[Tuple[float, Capture]]:
    """Library assets of the reference camera captured at the same moment and place as ``cap``, nearest in time first."""
    out = []
    for c in library.values():
        if c.camera != ref_camera or c.asset_id == cap.asset_id:
            continue
        dt = same_moment(cap, c)
        if dt is not None:
            out.append((dt, c))
    out.sort(key=lambda t: (t[0], t[1].asset_id))
    return out[:limit]


@dataclass
class Partner:
    asset_id: str
    thumbs: Thumbs
    corr: Optional[C.Correction]
    dt: float
    named: bool = False
    camera: Optional[str] = None        # the library capture's camera, start and length: what makes two partners one take
    when: Optional[datetime] = None
    span: float = 0.0
    video: bool = False


def witness_weights(items: Sequence[Tuple["Neutral", float, "Partner"]]) -> List[float]:
    """The weights of the partners with consecutive clips of one camera counted as ONE witness. Two video clips shot back to back (the
    next starts within ``WITNESS_GAP_SEC`` of the end of the one before) or photos of one burst (``BURST_SEC``) are one take of one
    scene in one light, not independent evidence: their summed weight is that of the stronger one. A named reference and a partner
    without a capture time stay on their own."""
    w = [wi for _, wi, _ in items]
    order = sorted((i for i, (_, _, p) in enumerate(items) if p.when is not None and not p.named), key=lambda i: (items[i][2].camera or "", items[i][2].when))
    groups: List[List[int]] = []
    for i in order:
        p = items[i][2]
        last = groups[-1][-1] if groups else None
        if last is not None:
            q = items[last][2]
            gap = (p.when - q.when).total_seconds() - q.span
            if q.camera == p.camera and q.video == p.video and gap <= (WITNESS_GAP_SEC if p.video else BURST_SEC):
                groups[-1].append(i)
                continue
        groups.append([i])
    out = list(w)
    for g in groups:
        if len(g) > 1:
            total, top = sum(w[i] for i in g), max(w[i] for i in g)
            for i in g:
                out[i] = w[i] * top / total if total > 0 else 0.0
    return out


def evidence_for(sig: np.ndarray, corr: Optional[C.Correction], look: str, partners: Sequence[Partner], with_ev: bool = False,
                 hlg: Optional[bool] = None) -> Tuple[Optional[Evidence], str]:
    """(the partners' evidence for a shot, a plain reason when there is none). ``hlg``: whether the shot is HLG video; with it, the
    exposure evidence (``with_ev``) is read from partners of the same source kind only. A photo and a video of one place differ in
    exposure by how the working space calibrated them (``working.RENDER_GAIN``), which is not a difference between two phones."""
    own = neutral_of(sig, corr, look)
    if own is None:
        return None, "too few mid-tone pixels to measure"
    if own.chroma >= CHROMA_BAD:
        return None, f"{NO_NEUTRAL} to compare (candidates at chroma {own.chroma:.0f})"
    items = []
    for p in partners:
        n = neutral_of(p.thumbs.sig, p.corr, look)
        if n is None:
            continue
        trust = 1.0 if p.named else _ramp(p.thumbs.auto.confidence, PARTNER_CONF_OK, PARTNER_CONF_BAD)
        w = trust * _ramp(n.chroma, CHROMA_OK, CHROMA_BAD) * (1.0 - 0.5 * float(np.clip((p.dt - 60.0) / 120.0, 0.0, 1.0)))
        if p.named:
            w = max(w, 0.5)
        if w > 0.0:
            items.append((n, w, p))
    if not items:
        return None, "no trusted partner with a neutral surface at the same moment"
    w = np.array(witness_weights(items))
    t = np.array([[n.lr, n.lb] for n, _, _ in items])
    target = (weighted_median(t[:, 0], w), weighted_median(t[:, 1], w))
    spread = max(weighted_dev(t[:, 0], w), weighted_dev(t[:, 1], w)) if len(items) > 1 else 0.0
    agree = _ramp(spread, AGREE_OK, AGREE_BAD)
    g = solve_wb(sig, corr, look, target)
    if g is None:
        return None, "too few mid-tone pixels to measure"
    ev = None
    if with_ev:
        same = [(items[i][0], float(w[i])) for i in range(len(items)) if hlg is None or bool(items[i][2].thumbs.hlg) == hlg]
        if same:
            lum = weighted_median(np.array([n.luma for n, _ in same]), np.array([wi for _, wi in same]))
            ev = solve_ev(sig, corr, look, lum)
    return Evidence(g, float(min(w.sum(), float(len(w)))), agree, tuple(p.asset_id for _, _, p in items), ev), ""


@dataclass
class Pooled:
    """Pair evidence of many shots pooled into one estimate: a population's difference between the cameras."""
    g: np.ndarray                  # (2,) log gain of red and blue
    ev: Optional[float]
    n: float                       # contributing shots (weighted)
    significant: bool
    spread: float


def pool_shots(items: Sequence[Tuple[Evidence, float]]) -> Optional[Pooled]:
    """Pool shot-level evidence. ``items``: (evidence, C1 confidence of the shot). Shots C1 was unsure about count most, since
    those are the ones the evidence is applied to; a shot C1 was sure about still counts a tenth, so a chapter of confident
    shots can show that the cameras agree. The pool is a weighted mean and standard deviation, not a median: a population
    that splits in two halves has no centre, and the mean says so."""
    use = [(e, c) for e, c in items if e.n_eff >= MIN_NEFF * 0.5]
    if not use:
        return None
    w = np.array([(0.1 + 0.9 * (1.0 - c)) * min(e.n_eff, 3.0) / 3.0 * e.agree for e, c in use])
    if w.sum() <= 0:
        return None
    gs = np.array([e.g for e, _ in use])
    g, sd = _mean_sd(gs, w)
    n = float(len(use))
    kish = float(w.sum() ** 2 / np.sum(w ** 2))
    se = sd / np.sqrt(max(kish, 1.0)) + 1e-3
    evs = [(e.ev, wi) for (e, _), wi in zip(use, w) if e.ev is not None]
    ev = None
    ev_sig = False
    if len(evs) >= 3:
        ev_v, ev_w = np.array([[a] for a, _ in evs]), np.array([b for _, b in evs])
        m, sdv = _mean_sd(ev_v, ev_w)
        ev = float(m[0])
        ev_sig = bool(abs(ev) > SIGNIFICANCE * (float(sdv[0]) / np.sqrt(max(float(ev_w.sum() ** 2 / np.sum(ev_w ** 2)), 1.0)) + 1e-3))
        if not ev_sig:
            ev = 0.0
    sig = bool(np.any(np.abs(g) > SIGNIFICANCE * se)) or ev_sig
    return Pooled(g, ev, n, sig, float(np.max(sd)))


def _mean_sd(v: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted mean and standard deviation per column. A mean, not a median: a pool that splits in two halves has no
    centre, and the mean says so (it lands near zero with a large spread)."""
    m = (w[:, None] * v).sum(axis=0) / w.sum()
    return m, np.sqrt((w[:, None] * (v - m) ** 2).sum(axis=0) / w.sum())


# ------------------------------------------------------------------------------------------------ the match of one shot

def to_match(g: np.ndarray, f: float, ev: float, f_ev: float, tier: str, partners: Sequence[str], reference: Optional[str]) -> Tuple[Optional[Match], str]:
    """(the match to apply or None, a plain reason). ``g``: full log gain (red, blue against green) and ``f`` the share of it
    to apply (0..1); ``ev``: full exposure in stops and ``f_ev`` its share. Bounded, snapped to C1's steps, refused when too big
    to be a camera."""
    gfull = np.array([g[0], 0.0, g[1]])
    wb_full, _ = split_gain(gfull)
    big = max(abs(wb_full[0] / wb_full[1] - 1.0), abs(wb_full[2] / wb_full[1] - 1.0))
    if big > TOO_BIG * WB_MAX or abs(ev) > TOO_BIG * EV_MAX:
        return None, (f"no match: the {tier} evidence differs by {100 * big:.0f} percent in colour and {ev:+.2f} EV, more than two phones "
                      f"differ (it is the light changing between the shots, not the camera)")
    wb, _ = split_gain(f * gfull)
    wb = tuple(float(v) for v in _bounded709(wb, WB_MAX))
    e = float(np.clip(f_ev * ev, -EV_MAX, EV_MAX))
    wb, e = _quantise709(wb, e)
    m = Match(wb, e, float(f), tier, tuple(dict.fromkeys(partners)), reference)
    if m.is_identity():
        return None, f"no match: the {tier} evidence is below the smallest step once scaled to what C1 left unsure ({100 * f:.0f} percent applied)"
    why = (f"matched toward the {tier} evidence: red {100 * (wb[0] / wb[1] - 1):+.1f} percent, blue {100 * (wb[2] / wb[1] - 1):+.1f} percent, "
           f"exposure {e:+.1f} EV ({100 * f:.0f} percent of the full colour difference)")
    return Match(wb, e, float(f), tier, tuple(dict.fromkeys(partners)), reference, (why,)), why


# ------------------------------------------------------------------------------------------------ references

@dataclass
class Reference:
    group: str
    camera: Optional[str] = None
    clip_id: Optional[str] = None
    asset_id: Optional[str] = None
    source: str = ""              # auto | declared | ""
    confidence: float = 0.0
    note: str = ""

    def to_json(self) -> dict:
        return {"group": self.group, "camera": self.camera, "clip": self.clip_id, "asset": self.asset_id, "source": self.source,
                "confidence": round(self.confidence, 3), "note": self.note}


def choose_references(shots: Sequence[Shot], autos: Dict[str, C.Auto], declared: Optional[Dict[str, str]] = None) -> Dict[str, Reference]:
    """The reference of every chapter. ``declared``: {chapter id: asset id} named in story.yaml or the decisions (it wins when
    the asset is a shot of the chapter). Otherwise the camera with more distinct shots in the chapter (ties: the camera with
    more shots in the film, then by name) and, of its shots, the one C1 trusted most (ties: the first)."""
    declared = declared or {}
    film: Dict[str, Set[str]] = {}
    for s in shots:
        if s.camera:
            film.setdefault(s.camera, set()).add(s.asset_id)
    out: Dict[str, Reference] = {}
    for g in dict.fromkeys(s.group for s in shots):
        if g in ("cold_open", "reprise"):
            continue
        members = [s for s in shots if s.group == g and s.camera]
        note = ""
        if not members:
            out[g] = Reference(g)
            continue
        want = declared.get(g)
        if want:
            hit = next((s for s in members if s.asset_id == want), None)
            if hit is not None:
                out[g] = Reference(g, hit.camera, hit.clip_id, hit.asset_id, "declared", autos[hit.clip_id].confidence if hit.clip_id in autos else 0.0)
                continue
            note = f"the named reference {want} is not a shot of this chapter; chosen automatically"
        count: Dict[str, Set[str]] = {}
        for s in members:
            count.setdefault(str(s.camera), set()).add(s.asset_id)
        cam = sorted(count, key=lambda c: (-len(count[c]), -len(film.get(c, ())), c))[0]
        best, best_c = None, -1.0
        for s in members:
            if s.camera != cam:
                continue
            conf = autos[s.clip_id].confidence if s.clip_id in autos else 0.0
            if conf > best_c + 1e-9:
                best, best_c = s, conf
        assert best is not None
        out[g] = Reference(g, cam, best.clip_id, best.asset_id, "auto", max(best_c, 0.0), note)
    return out


# ------------------------------------------------------------------------------------------------ a storyboard

@dataclass
class Report:
    matches: Dict[str, Match] = field(default_factory=dict)       # clip id -> its match
    skipped: Dict[str, str] = field(default_factory=dict)         # clip id -> why it got none (other-camera shots only)
    references: Dict[str, Reference] = field(default_factory=dict)
    profiles: Dict[str, dict] = field(default_factory=dict)       # "camera -> camera" -> what the project-wide sample says
    detail: Dict[str, dict] = field(default_factory=dict)         # clip id -> the numbers behind its match or its refusal
    missing: bool = False                                         # thumbnails were missing and not measured (cache-only run)

    def to_json(self) -> dict:
        return {"matches": {k: v.to_json() for k, v in sorted(self.matches.items())}, "skipped": dict(sorted(self.skipped.items())),
                "references": {k: v.to_json() for k, v in sorted(self.references.items())}, "profiles": self.profiles,
                "detail": dict(sorted(self.detail.items()))}


def shots_of(sb) -> List[Shot]:
    """The shots of a storyboard as ``Shot``s: chapter shots in their chapter, cold-open and reprise shots in their own groups."""
    from src.core.models import MediaType
    out: List[Shot] = []
    groups = [(ch.chapter_id, ch.clips) for ch in sb.chapters] + [("cold_open", sb.cold_open), ("reprise", sb.reprise)]
    for gid, clips in groups:
        for c in clips:
            video = c.media_type == MediaType.VIDEO
            out.append(Shot(c.clip_id, c.asset_id, gid, c.camera_model, c.source_path, video, c.source_in_sec if video else 0.0,
                            c.duration_sec if video else 0.0, c.speed if video else 1.0))
    return out


def declared_references(manifest, shots: Sequence[Shot], decision_assets: Sequence[str] = ()) -> Tuple[Dict[str, str], Set[str]]:
    """({chapter id: asset id} the manifest or the decisions name as the chapter's reference, {chapters switched off}).
    The decisions win over story.yaml, being the later and human choice; an asset is read as the reference of the chapter
    its shots are in."""
    declared: Dict[str, str] = {}
    off: Set[str] = set()
    for ch in (getattr(manifest, "chapters", None) or []):
        cm = getattr(ch, "camera_match", None)
        if cm is None:
            continue
        if not cm.enabled:
            off.add(ch.id)
        if cm.reference:
            declared[ch.id] = cm.reference
    for aid in decision_assets:
        for s in shots:
            if s.asset_id == aid and s.group not in ("cold_open", "reprise"):
                declared[s.group] = aid
                break
    return declared, off


def match_storyboard(shots: Sequence[Shot], corr: Dict[str, C.Correction], c1: C.CorrectionSpec, strength: float, look: str, source: ThumbSource,
                     library: Dict[str, Capture], declared: Optional[Dict[str, str]] = None, disabled: Optional[Set[str]] = None,
                     skip: Optional[Dict[str, str]] = None) -> Report:
    """The camera match of every shot of a storyboard.

    ``corr``: each shot's C1 correction (mood and grade included), ``c1``: the project's C1 setting (used to give library
    partners the correction C1 would give them), ``strength``: the project's ``camera_match`` 0..1, ``library``: the capture
    index, ``declared``: {chapter: reference asset}, ``disabled``: chapters left out, ``skip``: {clip id: why} shots that are
    left out (a grade that replaces the automatic correction)."""
    rep = Report()
    declared, disabled, skip = declared or {}, disabled or set(), skip or {}
    shots = [s for s in shots if s.camera]
    if not shots or strength <= 0.0:
        return rep
    source.prefetch(shots)
    thumbs = {s.clip_id: source.get(s) for s in shots}
    autos = {k: t.auto for k, t in thumbs.items() if t is not None}
    rep.references = choose_references(shots, autos, declared)
    film: Dict[str, Set[str]] = {}
    for s in shots:
        film.setdefault(str(s.camera), set()).add(s.asset_id)
    project_cam = sorted(film, key=lambda c: (-len(film[c]), c))[0]
    by_clip = {s.clip_id: s for s in shots}

    def ref_camera(s: Shot) -> str:
        r = rep.references.get(s.group)
        return (r.camera if r is not None and r.camera else None) or project_cam

    subjects: List[Shot] = []
    for s in shots:
        if s.camera == ref_camera(s):
            continue
        if s.group in disabled:
            rep.skipped[s.clip_id] = "camera match is switched off for this chapter"
        elif s.clip_id in skip:
            rep.skipped[s.clip_id] = skip[s.clip_id]
        elif thumbs.get(s.clip_id) is None:
            rep.skipped[s.clip_id] = "the shot could not be read"
        else:
            subjects.append(s)
    if not subjects:
        rep.missing = source.missing
        return rep

    # partners of every subject, from the library (nearest in time), then the thumbnails they need
    cand: Dict[str, List[Tuple[float, Capture]]] = {}
    for s in subjects:
        cap = library.get(s.asset_id)
        cand[s.clip_id] = partner_candidates(cap, ref_camera(s), library) if cap is not None else []
    source.prefetch([c for v in cand.values() for _, c in v])

    def partners_of(s: Shot) -> List[Partner]:
        out: List[Partner] = []
        for dt, c in cand[s.clip_id]:
            t = source.get(c)
            if t is None:
                continue
            out.append(Partner(c.asset_id, t, C.resolve(t.auto, c1), dt, camera=c.camera, when=c.created_at, span=c.duration, video=c.video))
        out = sorted(out, key=lambda p: (-_ramp(p.thumbs.auto.confidence, PARTNER_CONF_OK, PARTNER_CONF_BAD), p.dt, p.asset_id))[:MAX_PARTNERS]
        ref = rep.references.get(s.group)
        if ref is not None and ref.clip_id and ref.clip_id in by_clip and ref.asset_id != s.asset_id and ref.camera == ref_camera(s):
            rs = by_clip[ref.clip_id]
            rt = thumbs.get(rs.clip_id)
            cap, rcap = library.get(s.asset_id), library.get(rs.asset_id)
            dt = same_moment(cap, rcap, REF_SEC) if cap is not None and rcap is not None else None
            if rt is not None and (ref.source == "declared" or dt is not None) and all(p.asset_id != rs.asset_id for p in out):
                out.append(Partner(rs.asset_id, rt, corr.get(rs.clip_id), dt if dt is not None else 0.0, named=ref.source == "declared"))
        return out

    evidence: Dict[str, Evidence] = {}
    no_ev: Dict[str, str] = {}
    for s in subjects:
        t = thumbs[s.clip_id]
        assert t is not None
        ev, why = evidence_for(t.sig, corr.get(s.clip_id), look, partners_of(s))
        if ev is None:
            no_ev[s.clip_id] = why
        elif ev.n_eff >= MIN_NEFF:
            evidence[s.clip_id] = ev
        else:
            no_ev[s.clip_id] = f"only {ev.n_eff:.1f} effective partner at the same moment (needs {MIN_NEFF})"

    # the project-wide sample of each pair of cameras: white balance for the fallback tier, exposure as a camera trait
    profiles: Dict[Tuple[str, str], Profile] = {}
    for key in sorted({(str(s.camera), ref_camera(s)) for s in subjects}):
        profiles[key] = _profile(key[0], key[1], library, source, c1, look)
        rep.profiles[f"{key[0]} -> {key[1]}"] = profiles[key].describe()

    # chapter pools
    chapter_pool: Dict[Tuple[str, str], Optional[Pooled]] = {}
    for g in dict.fromkeys(s.group for s in subjects):
        for cam in sorted({str(s.camera) for s in subjects if s.group == g}):
            items = [(evidence[s.clip_id], autos[s.clip_id].confidence) for s in subjects if s.group == g and s.camera == cam and s.clip_id in evidence]
            p = pool_shots(items) if len(items) >= CHAPTER_MIN_SHOTS else None
            chapter_pool[(g, cam)] = p if p is not None and p.significant and p.spread <= POOL_AGREE_BAD else None

    for s in subjects:
        conf_k = autos[s.clip_id].confidence
        lam = float(np.clip(1.0 - conf_k, 0.0, 1.0))
        ref = rep.references.get(s.group)
        ref_id = ref.asset_id if ref is not None else None
        prof = profiles[(str(s.camera), ref_camera(s))]
        ev_full, f_ev = prof.exposure(strength)
        g, f, tier, partners = np.zeros(2), 0.0, "", ()
        d: dict = {"c1_confidence": round(conf_k, 3)}
        why = ""
        if s.clip_id in evidence:
            ev = evidence[s.clip_id]
            g, f, tier, partners = ev.g, lam * (ev.n_eff / (ev.n_eff + K_PAIR)) * ev.agree * strength, "pair", ev.partners
            d.update(n_eff=round(ev.n_eff, 2), agree=round(ev.agree, 2))
        else:
            why = no_ev.get(s.clip_id, "no pair evidence")
            if not why.startswith((NO_NEUTRAL, "too few mid-tone")):     # the pools describe neutral surfaces: a shot without one is outside them
                cp = chapter_pool.get((s.group, str(s.camera)))
                pooled, tier = (cp, "chapter") if cp is not None else (prof.wb_if_usable(), "profile")
                if pooled is not None:
                    g, f = pooled.g, lam * (pooled.n / (pooled.n + K_POOL)) * strength
                    d.update(pooled_shots=round(pooled.n, 1))
                else:
                    tier = ""
        if tier:
            d.update(tier=tier, full_red_pct=round(100 * float(np.expm1(g[0])), 1), full_blue_pct=round(100 * float(np.expm1(g[1])), 1), applied_share=round(f, 3))
        match, mwhy = to_match(g, f, ev_full, f_ev, tier or "exposure", partners, ref_id) if (tier or ev_full) else (None, "")
        if match is not None:
            rep.matches[s.clip_id] = match
        else:
            rep.skipped[s.clip_id] = mwhy or (why + "; and neither the chapter nor the project has a significant, consistent difference between the cameras")
        rep.detail[s.clip_id] = d
    rep.missing = source.missing
    return rep


@dataclass
class Profile:
    """The project-wide sample of one pair of cameras. ``wb``: the pooled white-balance difference of shots C1 was unsure about,
    the fallback for such a shot that has no partners of its own. ``ev``: the exposure difference of shots C1 was sure about,
    which is a property of the camera and applies to every shot of it. Either is None when the library has too little."""
    wb: Optional[Pooled] = None
    ev: Optional[Pooled] = None
    sure: int = 0
    unsure: int = 0

    def exposure(self, strength: float) -> Tuple[float, float]:
        """(exposure in stops, share) the camera profile applies; zero unless it is significant."""
        if self.ev is None or not self.ev.significant or self.ev.ev is None:
            return 0.0, 0.0
        return float(self.ev.ev), float(self.ev.n / (self.ev.n + K_POOL) * strength)

    def wb_if_usable(self) -> Optional[Pooled]:
        w = self.wb
        return w if (w is not None and w.significant and w.spread <= POOL_AGREE_BAD) else None

    def describe(self) -> dict:
        if self.wb is None and self.ev is None:
            return {"shots": 0, "note": "too few close-in-time pairs in the library for a profile"}
        out: dict = {"sure_shots": self.sure, "unsure_shots": self.unsure}
        if self.wb is not None:
            out["unsure"] = {"shots": round(self.wb.n, 1), "red_pct": round(100 * float(np.expm1(self.wb.g[0])), 2),
                             "blue_pct": round(100 * float(np.expm1(self.wb.g[1])), 2), "significant": self.wb.significant, "spread": round(self.wb.spread, 3)}
        if self.ev is not None:
            out["sure"] = {"shots": round(self.ev.n, 1), "red_pct": round(100 * float(np.expm1(self.ev.g[0])), 2),
                           "blue_pct": round(100 * float(np.expm1(self.ev.g[1])), 2), "ev": None if self.ev.ev is None else round(self.ev.ev, 3),
                           "significant": self.ev.significant}
        return out


def _profile(cam: str, ref_cam: str, library: Dict[str, Capture], source: ThumbSource, c1: C.CorrectionSpec, look: str) -> Profile:
    """The project-wide estimate for one pair of cameras: library assets of ``cam`` that have partners of ``ref_cam`` at the same
    moment, a sample of at most ``PROFILE_MAX_SHOTS`` spread over time, each compared the way a shot of the film is. Shots C1 was
    sure about (white-balance confidence ``PARTNER_CONF_OK`` or more) say how the cameras differ once both are neutral: that is
    the exposure trait (C1 neutralises both, so its colour residual is C1's own noise). Shots C1 was unsure about say what the
    partners add where C1 is weak: that is the white-balance fallback."""
    xs = [c for c in library.values() if c.camera == cam and c.created_at is not None and partner_candidates(c, ref_cam, library, 1)]
    xs.sort(key=lambda c: (c.created_at, c.asset_id))
    if len(xs) > PROFILE_MAX_SHOTS:
        idx = np.linspace(0, len(xs) - 1, PROFILE_MAX_SHOTS).round().astype(int)
        xs = [xs[i] for i in sorted(set(idx.tolist()))]
    if len(xs) < PROFILE_MIN_SHOTS:
        return Profile()
    cands = {c.asset_id: partner_candidates(c, ref_cam, library) for c in xs}
    source.prefetch(xs + [p for v in cands.values() for _, p in v])
    sure, unsure = [], []
    for c in xs:
        t = source.get(c)
        if t is None:
            continue
        parts = []
        for dt, pc in cands[c.asset_id]:
            pt = source.get(pc)
            if pt is not None:
                parts.append(Partner(pc.asset_id, pt, C.resolve(pt.auto, c1), dt, camera=pc.camera, when=pc.created_at, span=pc.duration, video=pc.video))
        parts = sorted(parts, key=lambda p: (-_ramp(p.thumbs.auto.confidence, PARTNER_CONF_OK, PARTNER_CONF_BAD), p.dt, p.asset_id))[:MAX_PARTNERS]
        is_sure = t.auto.confidence >= PARTNER_CONF_OK
        ev, _ = evidence_for(t.sig, C.resolve(t.auto, c1), look, parts, with_ev=is_sure, hlg=bool(t.hlg))
        if ev is not None and ev.n_eff >= MIN_NEFF:
            (sure if is_sure else unsure).append((ev, t.auto.confidence))
    return Profile(pool_shots(unsure) if len(unsure) >= PROFILE_MIN_SHOTS else None, pool_shots(sure) if len(sure) >= PROFILE_MIN_SHOTS else None,
                   len(sure), len(unsure))


# ------------------------------------------------------------------------------------------------ C1 and C2 together

def resolve_storyboard(sb, manifest, project_root, spec: C.CorrectionSpec, grades: Dict[str, C.Grade], moods: Set[str], look: str, cache_dir: Path,
                       probe: Optional[Callable], load_still: Optional[Callable], jobs: int = 3, measure: bool = True,
                       only: Optional[Set[str]] = None, library: Optional[Dict[str, Capture]] = None) -> Tuple[Dict[str, C.Correction], Set[str], Optional[Report]]:
    """({clip id: final correction}, {clip ids whose measurement is missing and was not made}, the camera match report or None).

    The final correction is C1's (``correction_measure.corrections_for``) with the camera match multiplied in. Both
    ``VideoAssembler.bind_corrections`` and ``movie-maker clean`` call this, so a shot's cache key is the same in both. The
    match needs C1 on, a project (for the references) and strength above zero; without them this is exactly C1. A match needs
    the other shots of the film (partners, references), so C1 is resolved for every shot of the storyboard whenever the match
    is on, and ``only`` merely selects what is returned."""
    from src.director import layout as L

    clips = list(L.all_clips(sb))
    use_match = bool(spec.enabled and spec.strength > 0.0 and spec.camera_match > 0.0 and manifest is not None)
    pick = clips if (only is None or use_match) else [c for c in clips if c.clip_id in only]
    corr, missing = CM.corrections_for(pick, spec, grades, moods, look, Path(cache_dir), probe, load_still, jobs=jobs, measure=measure)
    report: Optional[Report] = None
    if use_match and len(clips) > 1:
        try:
            shots = shots_of(sb)
            skip = {}
            for c in clips:
                g = next((grades[k] for k in (getattr(c, "asset_id", None), Path(c.source_path).name) if k in grades), None)
                if g is not None and not g.auto:
                    skip[c.clip_id] = "the shot's grade replaces the automatic correction"
            decisions: List[str] = []
            if project_root is not None:
                try:
                    from src.editorial.overrides import load_overrides
                    decisions = load_overrides(project_root).match_references()
                except Exception as e:  # noqa: BLE001  unreadable decisions never block a render
                    logger.warning("camera match: decisions not read: %s", e)
            declared, off = declared_references(manifest, shots, decisions)
            lib = library if library is not None else load_capture_index(Path(cache_dir), manifest)
            source = ThumbSource(look, Path(cache_dir), probe, load_still, jobs, measure)
            report = match_storyboard(shots, corr, spec, spec.camera_match, look, source, lib, declared, off, skip)
            for cid, m in report.matches.items():
                new = apply(corr.get(cid), m)
                if new is None:
                    corr.pop(cid, None)
                else:
                    corr[cid] = new
            if report.missing:   # cache-only run (clean): which shots are matched is unknown, so every shot of a two-camera group is unresolved
                cams: Dict[str, Set[str]] = {}
                for s in shots:
                    if s.camera:
                        cams.setdefault(s.group, set()).add(s.camera)
                multi = {g for g, v in cams.items() if len(v) > 1} | ({"cold_open", "reprise"} if len({c for v in cams.values() for c in v}) > 1 else set())
                missing = set(missing) | {s.clip_id for s in shots if s.group in multi}
            if report.matches:
                logger.info("camera match: %d shots matched toward their chapter's reference camera", len(report.matches))
        except Exception as e:  # noqa: BLE001  the match is an improvement, never a reason to fail a render
            logger.warning("camera match failed, shots keep their C1 correction: %s", e)
            report = None
    if only is not None:
        corr = {k: v for k, v in corr.items() if k in only}
        missing = {k for k in missing if k in only}
    return corr, set(missing), report
