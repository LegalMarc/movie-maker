"""Diegetic ambience beds built from the trip's own footage (plan D8).

Pipeline per chapter:
  1. decode each MOV to 48 kHz stereo float (ffmpeg)
  2. classify 1 s windows (0.5 s hop) with Apple SoundAnalysis (SNClassifierIdentifierVersion1)
  3. reject speech / laughter / music / vehicles / handling thumps / clipping / near silence
  4. score the surviving windows (ambience labels, boosted by ``character_hint``)
  5. stitch the best contiguous runs with equal-power crossfades, loop to length,
     filter, fade, normalize to about -30 LUFS

Everything is deterministic for the same inputs and cached by content hash under
``data/cache/ambience/``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

from src.audio.loudness import (
    SAMPLE_RATE,
    db_to_gain,
    gain_to_lufs,
    high_shelf,
    highpass,
    integrated_lufs,
    rms_dbfs,
)

logger = logging.getLogger(__name__)

CACHE_VERSION = "v2"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache" / "ambience"

WIN_SEC = 1.0
HOP_SEC = 0.5

# --- label groups (Apple SNClassifierIdentifierVersion1 vocabulary) -------------------------

SPEECH_LABELS = {
    "speech", "shout", "yell", "battle_cry", "children_shouting", "screaming", "whispering",
    "laughter", "baby_laughter", "giggling", "snicker", "belly_laugh", "chuckle_chortle",
    "crying_sobbing", "baby_crying", "singing", "choir_singing", "yodeling", "rapping",
    "humming", "whistling", "chatter", "crowd", "babble", "cheering", "applause", "clapping",
    "booing", "gasp", "cough", "sneeze", "sigh", "breathing", "snoring", "burp", "hiccup",
    "nose_blowing", "chewing", "slurp",
}
MUSIC_LABELS = {
    "music", "guitar", "acoustic_guitar", "electric_guitar", "bass_guitar", "piano", "keyboard_musical",
    "synthesizer", "organ", "drum_kit", "orchestra", "violin_fiddle", "cello", "accordion", "ukulele",
    "plucked_string_instrument", "brass_instrument", "wind_instrument", "bagpipes", "harmonica",
    "ringtone", "telephone_bell_ringing",
}
VEHICLE_LABELS = {
    "car_horn", "vehicle_skidding", "car_passing_by", "race_car", "truck", "air_horn", "reverse_beeps",
    "bus", "emergency_vehicle", "police_siren", "ambulance_siren", "fire_engine_siren", "motorcycle",
    "traffic_noise", "rail_transport", "train", "train_horn", "railroad_car", "aircraft", "helicopter",
    "airplane", "engine", "lawn_mower", "chainsaw", "engine_knocking", "engine_starting",
    "engine_idling", "engine_accelerating_revving", "motorboat_speedboat", "siren", "foghorn",
    "power_tool", "hedge_trimmer", "drill", "saw", "mechanical_fan", "air_conditioner", "vacuum_cleaner",
    "hair_dryer", "power_windows",
}
HANDLING_LABELS = {
    "door", "door_slam", "door_sliding", "knock", "tap", "thump_thud", "slap_smack", "squeak",
    "zipper", "keys_jangling", "crumpling_crinkling", "click", "typing", "beep", "person_walking",
    "person_running", "person_shuffling", "camera", "dishes_pots_pans", "cutlery_silverware",
    "wind_noise_microphone", "bicycle", "skateboard", "dog_bark", "dog", "cat_meow",
}

# label -> weight when used as ambience evidence
AMBIENT_WEIGHTS: Dict[str, float] = {
    "ocean": 1.0, "sea_waves": 1.0, "water": 0.8, "waterfall": 0.9, "stream_burbling": 0.9,
    "gurgling": 0.7, "wind": 0.9, "wind_rustling_leaves": 0.9, "rain": 0.9, "raindrop": 0.6,
    "bird": 0.9, "bird_vocalization": 0.9, "bird_chirp_tweet": 0.9, "insect": 0.6, "cricket_chirp": 0.7,
    "frog": 0.6, "frog_croak": 0.6, "pigeon_dove_coo": 0.5, "fowl": 0.3, "boiling": 0.8,
    "underwater_bubbling": 0.8, "liquid_splashing": 0.6, "liquid_trickle_dribble": 0.6,
    "liquid_dripping": 0.5, "fire_crackle": 0.4, "thunderstorm": 0.5, "whoosh_swoosh_swish": 0.2,
    "boat_water_vehicle": 0.3, "sailing": 0.4,
}

HINT_LABELS: List[Tuple[Tuple[str, ...], Tuple[str, ...]]] = [
    (("ocean", "sea", "surf", "wave", "coast", "harbour", "harbor", "shore", "beach"),
     ("ocean", "sea_waves", "water", "liquid_splashing")),
    (("wind", "windy", "breeze", "gale", "cliff"),
     ("wind", "wind_rustling_leaves")),
    (("water", "bubbl", "fumarol", "steam", "geotherm", "spring", "boil", "hot"),
     ("boiling", "underwater_bubbling", "gurgling", "water", "stream_burbling", "liquid_trickle_dribble")),
    (("bird", "garden", "forest", "park", "tea", "trees", "birdsong"),
     ("bird", "bird_vocalization", "bird_chirp_tweet", "insect", "wind_rustling_leaves", "frog")),
    (("rain", "storm", "mist"), ("rain", "raindrop", "thunderstorm")),
    (("stream", "river", "waterfall", "cascade", "lake"),
     ("stream_burbling", "waterfall", "water", "gurgling")),
]

# --- rejection thresholds -------------------------------------------------------------------
SPEECH_REJECT = 0.20
MUSIC_REJECT = 0.35
VEHICLE_REJECT = 0.30
HANDLING_REJECT = 0.45
NEAR_SILENCE_DBFS = -62.0
CLIP_FRACTION = 0.001
CREST_REJECT_DB = 24.0
LF_JUMP_REJECT_DB = 15.0


@dataclass
class WindowInfo:
    src: str
    t0: float
    rms_db: float
    crest_db: float
    lf_jump_db: float
    clip_frac: float
    labels: Dict[str, float]
    score: float = 0.0
    reject: Optional[str] = None
    top: List[Tuple[str, float]] = field(default_factory=list)


# --------------------------------------------------------------------------------------------
# decoding + SoundAnalysis
# --------------------------------------------------------------------------------------------


def decode_audio(path: Path, start: float = 0.0, dur: Optional[float] = None) -> Optional[np.ndarray]:
    """Decode a media file's first audio stream to (n, 2) float32 at 48 kHz. None if no audio."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    if dur is not None:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-i", str(path), "-map", "0:a:0", "-vn", "-ac", "2", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 or not r.stdout:
        return None
    a = np.frombuffer(r.stdout, dtype="<f4")
    a = a[: (a.size // 2) * 2].reshape(-1, 2)
    return a.copy()


def soundanalysis_available() -> bool:
    try:
        import SoundAnalysis  # noqa: F401
        return True
    except Exception:
        return False


_OBS_CLASS = None


def _observer_class():
    """Define the SNResultsObserving class once per process (pyobjc forbids redefinition)."""
    global _OBS_CLASS
    if _OBS_CLASS is not None:
        return _OBS_CLASS
    import objc
    from CoreMedia import CMTimeGetSeconds
    from Foundation import NSObject

    class _Obs(NSObject, protocols=[objc.protocolNamed("SNResultsObserving")]):
        def init(self):
            self = objc.super(_Obs, self).init()
            self.rows = []
            self.err = None
            return self

        def request_didProduceResult_(self, req, res):
            t0 = CMTimeGetSeconds(res.timeRange().start)
            labels = {}
            for c in res.classifications():
                conf = float(c.confidence())
                if conf >= 0.02:
                    labels[str(c.identifier())] = conf
            self.rows.append((t0, labels))

        def request_didFailWithError_(self, req, err):
            self.err = str(err)

        def requestDidComplete_(self, req):
            pass

    _OBS_CLASS = _Obs
    return _Obs


def classify_file(path: Path) -> List[Tuple[float, Dict[str, float]]]:
    """Run SNClassifySoundRequest over a media/audio file.

    Returns [(window_start_sec, {label: confidence >= 0.02})] with 1 s windows, 0.5 s hop.
    """
    import objc
    import SoundAnalysis as SA
    from CoreMedia import CMTimeGetSeconds, CMTimeMake
    from Foundation import NSURL

    _Obs = _observer_class()

    url = NSURL.fileURLWithPath_(str(path))
    analyzer, err = SA.SNAudioFileAnalyzer.alloc().initWithURL_error_(url, None)
    if analyzer is None:
        raise RuntimeError(f"SoundAnalysis cannot open {path}: {err}")
    req, err = SA.SNClassifySoundRequest.alloc().initWithClassifierIdentifier_error_(
        SA.SNClassifierIdentifierVersion1, None
    )
    if req is None:
        raise RuntimeError(f"SoundAnalysis classifier unavailable: {err}")
    req.setWindowDuration_(CMTimeMake(16000, 16000))
    req.setOverlapFactor_(0.5)
    obs = _Obs.alloc().init()
    ok, err = analyzer.addRequest_withObserver_error_(req, obs, None)
    if not ok:
        raise RuntimeError(f"SoundAnalysis addRequest failed: {err}")
    analyzer.analyze()
    if obs.err:
        raise RuntimeError(obs.err)
    return sorted(obs.rows, key=lambda r: r[0])


def _file_key(path: Path) -> str:
    st = Path(path).stat()
    return hashlib.sha256(f"{Path(path).resolve()}|{st.st_size}|{st.st_mtime_ns}|{CACHE_VERSION}".encode()).hexdigest()[:20]


def classify_file_cached(path: Path, cache_dir: Path) -> List[Tuple[float, Dict[str, float]]]:
    d = Path(cache_dir) / "analysis"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{_file_key(path)}.json"
    if f.exists():
        try:
            return [(float(t), l) for t, l in json.loads(f.read_text())]
        except Exception:
            pass
    rows = classify_file(path)
    f.write_text(json.dumps(rows))
    return rows


# --------------------------------------------------------------------------------------------
# per-window acoustic measures
# --------------------------------------------------------------------------------------------


def window_metrics(win: np.ndarray) -> Tuple[float, float, float, float]:
    """(rms_dbfs, crest_db, lf_jump_db, clip_fraction) for one (n, 2) window."""
    m = win.mean(axis=1).astype(np.float64)
    rms = rms_dbfs(m)
    peak = float(np.max(np.abs(win))) if win.size else 0.0
    crest = 20 * np.log10(max(peak, 1e-9)) - rms
    clip = float(np.mean(np.abs(win) >= 0.99))
    # low-frequency transient: 20 ms frame energy of <150 Hz content, biggest rise frame-to-frame
    from scipy.signal import butter, sosfilt

    sos = butter(2, 150, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    lf = sosfilt(sos, m)
    fr = int(0.02 * SAMPLE_RATE)
    n = len(lf) // fr
    if n < 4:
        return rms, crest, 0.0, clip
    e = (lf[: n * fr].reshape(n, fr) ** 2).mean(axis=1)
    db = 10 * np.log10(np.maximum(e, 1e-12))
    floor = np.percentile(db, 30)
    # a thump only counts when it rises well above the quiet floor of the window
    jump = np.max(np.diff(db)) if db.max() > -55 else 0.0
    jump = max(float(jump), 0.0) if (db.max() - floor) > LF_JUMP_REJECT_DB else 0.0
    return rms, crest, jump, clip


def hint_labels(character_hint: Optional[str]) -> Dict[str, float]:
    if not character_hint:
        return {}
    words = re.findall(r"[a-z]+", character_hint.lower())
    out: Dict[str, float] = {}
    for keys, labels in HINT_LABELS:
        if any(w.startswith(k) for w in words for k in keys):
            for l in labels:
                out[l] = 1.0
    return out


def score_window(w: WindowInfo, hint: Dict[str, float]) -> None:
    """Fill w.reject / w.score / w.top from labels and acoustic measures."""
    lab = w.labels
    w.top = sorted(lab.items(), key=lambda kv: -kv[1])[:4]

    def mx(group) -> float:
        return max((lab.get(k, 0.0) for k in group), default=0.0)

    if mx(SPEECH_LABELS) >= SPEECH_REJECT:
        w.reject = "speech"
    elif mx(MUSIC_LABELS) >= MUSIC_REJECT:
        w.reject = "music"
    elif mx(VEHICLE_LABELS) >= VEHICLE_REJECT:
        w.reject = "vehicle"
    elif mx(HANDLING_LABELS) >= HANDLING_REJECT:
        w.reject = "handling"
    elif w.rms_db < NEAR_SILENCE_DBFS:
        w.reject = "near_silence"
    elif w.clip_frac >= CLIP_FRACTION:
        w.reject = "clipping"
    elif w.crest_db > CREST_REJECT_DB:
        w.reject = "crest"
    elif w.lf_jump_db >= LF_JUMP_REJECT_DB:
        w.reject = "lf_thump"
    amb = max((lab.get(k, 0.0) * wt for k, wt in AMBIENT_WEIGHTS.items()), default=0.0)
    hb = max((lab.get(k, 0.0) for k in hint), default=0.0)
    penalty = 0.5 * (mx(HANDLING_LABELS) + mx(MUSIC_LABELS) + mx(VEHICLE_LABELS))
    w.score = amb + 0.8 * hb - penalty
    if w.reject is None and amb < 0.10:
        # nothing identifiable as ambience: probably indistinct room tone or handling
        w.reject = "no_ambience_label"


def analyze_file(path: Path, hint: Dict[str, float], cache_dir: Path) -> Tuple[List[WindowInfo], Optional[np.ndarray]]:
    audio = decode_audio(path)
    if audio is None or audio.shape[0] < SAMPLE_RATE:
        return [], audio
    rows = classify_file_cached(path, cache_dir)
    out: List[WindowInfo] = []
    wn = int(WIN_SEC * SAMPLE_RATE)
    for t0, labels in rows:
        s = int(round(t0 * SAMPLE_RATE))
        win = audio[s : s + wn]
        if win.shape[0] < wn // 2:
            continue
        rms, crest, jump, clip = window_metrics(win)
        w = WindowInfo(str(path), float(t0), rms, crest, jump, clip, labels)
        score_window(w, hint)
        out.append(w)
    return out, audio


# --------------------------------------------------------------------------------------------
# run selection + stitching
# --------------------------------------------------------------------------------------------


@dataclass
class Run:
    src: str
    t0: float
    t1: float
    score: float
    labels: Dict[str, float]

    @property
    def dur(self) -> float:
        return self.t1 - self.t0


def find_runs(windows: Sequence[WindowInfo], min_run_sec: float) -> List[Run]:
    runs: List[Run] = []
    cur: List[WindowInfo] = []

    def flush():
        if not cur:
            return
        t0, t1 = cur[0].t0, cur[-1].t0 + WIN_SEC
        if t1 - t0 >= min_run_sec:
            agg: Dict[str, float] = {}
            for w in cur:
                for k, v in w.labels.items():
                    agg[k] = agg.get(k, 0.0) + v / len(cur)
            runs.append(Run(cur[0].src, t0, t1, float(np.mean([w.score for w in cur])), agg))
        cur.clear()

    prev: Optional[WindowInfo] = None
    for w in windows:
        contiguous = prev is not None and prev.src == w.src and (w.t0 - prev.t0) <= HOP_SEC + 1e-6
        if w.reject is None:
            if cur and not contiguous:
                flush()
            cur.append(w)
        else:
            flush()
        prev = w
    flush()
    return runs


def equal_power_join(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    n = min(n, len(a), len(b))
    if n <= 0:
        return np.concatenate([a, b], axis=0)
    t = np.linspace(0.0, np.pi / 2, n, endpoint=False)[:, None]
    mid = a[-n:] * np.cos(t) + b[:n] * np.sin(t)
    return np.concatenate([a[:-n], mid, b[n:]], axis=0)


def stitch(segments: List[np.ndarray], xfade_sec: float) -> np.ndarray:
    out = segments[0]
    xf = int(xfade_sec * SAMPLE_RATE)
    for s in segments[1:]:
        out = equal_power_join(out, s, xf)
    return out


def fit_to_duration(segments: List[np.ndarray], duration_sec: float, xfade_sec: float) -> np.ndarray:
    """Stitch with crossfades, cycling the segment list until at least duration_sec exists."""
    need = int(duration_sec * SAMPLE_RATE)
    xf = int(xfade_sec * SAMPLE_RATE)
    out = segments[0]
    i = 1
    guard = 0
    while len(out) < need and guard < 10000:
        out = equal_power_join(out, segments[i % len(segments)], xf)
        i += 1
        guard += 1
    return out[:need]


def _fade(x: np.ndarray, in_sec: float, out_sec: float) -> np.ndarray:
    x = x.copy()
    ni, no = min(int(in_sec * SAMPLE_RATE), len(x) // 2), min(int(out_sec * SAMPLE_RATE), len(x) // 2)
    if ni:
        x[:ni] *= np.sin(np.linspace(0, np.pi / 2, ni))[:, None].astype(x.dtype)
    if no:
        x[-no:] *= np.cos(np.linspace(0, np.pi / 2, no))[:, None].astype(x.dtype)
    return x


def _bed_key(video_paths: Sequence[Path], duration_sec: float, hint: Optional[str], target_lufs: float, xfade: float) -> str:
    h = hashlib.sha256()
    for p in video_paths:
        p = Path(p)
        st = p.stat()
        h.update(f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    h.update(f"|{duration_sec:.2f}|{hint or ''}|{target_lufs}|{xfade}|{CACHE_VERSION}".encode())
    return h.hexdigest()[:20]


def build_ambience_bed_with_report(
    video_paths: List[Path],
    duration_sec: float,
    out_path: Path,
    character_hint: Optional[str] = None,
    cache_dir: Optional[Path] = None,
    target_lufs: float = -30.0,
    xfade_sec: float = 2.0,
) -> Tuple[Optional[Path], dict]:
    """Build a bed; returns (path or None, report). See :func:`build_ambience_bed`."""
    cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(out_path)
    video_paths = [Path(p) for p in video_paths if Path(p).exists()]
    if not video_paths or duration_sec <= 0 or not soundanalysis_available():
        return None, {"error": "no inputs or SoundAnalysis unavailable"}

    key = _bed_key(video_paths, duration_sec, character_hint, target_lufs, xfade_sec)
    cached = cache_dir / f"bed_{key}.wav"
    cached_report = cache_dir / f"bed_{key}.json"
    if cached.exists() and cached_report.exists():
        report = json.loads(cached_report.read_text())
        report["cache_hit"] = True
        _publish(cached, out_path)
        return out_path, report
    if cached_report.exists() and json.loads(cached_report.read_text()).get("usable") is False:
        return None, json.loads(cached_report.read_text())

    hint = hint_labels(character_hint)
    all_windows: List[WindowInfo] = []
    audio_by_src: Dict[str, np.ndarray] = {}
    for p in sorted(video_paths):
        try:
            wins, audio = analyze_file(p, hint, cache_dir)
        except Exception as e:  # one bad file must not kill the chapter
            logger.warning("ambience: skipping %s (%s)", p.name, e)
            continue
        if wins and audio is not None:
            all_windows.extend(wins)
            audio_by_src[str(p)] = audio

    rejects: Dict[str, int] = {}
    for w in all_windows:
        rejects[w.reject or "accepted"] = rejects.get(w.reject or "accepted", 0) + 1
    report: dict = {
        "character_hint": character_hint,
        "hint_labels": sorted(hint),
        "files": len(video_paths),
        "windows": len(all_windows),
        "window_outcomes": rejects,
        "cache_hit": False,
    }

    xf = xfade_sec
    runs = find_runs(all_windows, min_run_sec=2 * xf + 0.5)
    if not runs and xf > 1.5:
        xf = 1.5
        runs = find_runs(all_windows, min_run_sec=2 * xf + 0.5)
    if not runs:
        report["usable"] = False
        cached_report.write_text(json.dumps(report, indent=1))
        return None, report

    # choose runs: best score first, variety across files, until about 1.2x duration of material
    max_per_run = 18.0
    ranked = sorted(runs, key=lambda r: -(r.score + 0.05 * min(r.dur, max_per_run)))
    chosen: List[Run] = []
    per_src: Dict[str, int] = {}
    total = 0.0
    for r in ranked:
        if per_src.get(r.src, 0) >= 2:
            continue
        chosen.append(r)
        per_src[r.src] = per_src.get(r.src, 0) + 1
        total += min(r.dur, max_per_run) - xf
        if total >= duration_sec * 1.2 or len(chosen) >= 14:
            break
    if total < duration_sec:  # allow more than 2 per file before looping
        for r in ranked:
            if r in chosen:
                continue
            chosen.append(r)
            total += min(r.dur, max_per_run) - xf
            if total >= duration_sec * 1.2 or len(chosen) >= 20:
                break
    chosen.sort(key=lambda r: (r.src, r.t0))

    segments: List[np.ndarray] = []
    used = []
    for r in chosen:
        a = audio_by_src[r.src]
        t0, t1 = r.t0, r.t1
        if t1 - t0 > max_per_run:
            mid = (t0 + t1) / 2
            t0, t1 = mid - max_per_run / 2, mid + max_per_run / 2
        seg = a[int(t0 * SAMPLE_RATE) : int(t1 * SAMPLE_RATE)].astype(np.float64)
        seg = gain_to_lufs(seg, target_lufs, max_gain_db=24.0)  # level-match runs
        segments.append(seg)
        top = sorted(r.labels.items(), key=lambda kv: -kv[1])[:3]
        used.append({
            "file": Path(r.src).name, "t0": round(t0, 2), "t1": round(t1, 2),
            "score": round(r.score, 3), "top_labels": [(k, round(v, 2)) for k, v in top],
        })

    bed = fit_to_duration(segments, duration_sec, xf)
    bed = highpass(bed, 70.0)
    bed = high_shelf(bed, 6000.0, -3.0)
    bed = _fade(bed, 1.5, 1.5)
    cur = integrated_lufs(bed)
    if not np.isfinite(cur):
        report["usable"] = False
        cached_report.write_text(json.dumps(report, indent=1))
        return None, report
    bed = gain_to_lufs(bed, target_lufs, max_gain_db=40.0)
    peak = float(np.max(np.abs(bed)))
    if peak > 0.9:
        bed = bed * (0.9 / peak)
    sf.write(str(cached), bed.astype(np.float32), SAMPLE_RATE, subtype="FLOAT")

    agg: Dict[str, float] = {}
    for r in chosen:
        w = min(r.dur, max_per_run)
        for k, v in r.labels.items():
            agg[k] = agg.get(k, 0.0) + v * w
    tot = sum(min(r.dur, max_per_run) for r in chosen)
    dominant = sorted(((k, v / tot) for k, v in agg.items()), key=lambda kv: -kv[1])[:6]
    report.update({
        "usable": True,
        "xfade_sec": xf,
        "runs_used": used,
        "source_material_sec": round(tot, 1),
        "looped": tot - xf * len(chosen) < duration_sec,
        "dominant_labels": [(k, round(v, 2)) for k, v in dominant],
        "bed_lufs": round(integrated_lufs(bed), 2),
        "duration_sec": duration_sec,
    })
    cached_report.write_text(json.dumps(report, indent=1))
    _publish(cached, out_path)
    return out_path, report


def _publish(cached: Path, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.resolve() != cached.resolve():
        shutil.copyfile(cached, out_path)


def build_ambience_bed(
    video_paths: List[Path],
    duration_sec: float,
    out_path: Path,
    character_hint: Optional[str] = None,
    cache_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Build a speech-free ambience bed (48 kHz stereo float WAV, ~-30 LUFS) from the
    chapter's own footage. Returns None when no usable audio exists (the caller should
    then fall back to a neighbouring chapter's bed). Cached under data/cache/ambience/.
    """
    path, _ = build_ambience_bed_with_report(video_paths, duration_sec, out_path, character_hint, cache_dir)
    return path


# --------------------------------------------------------------------------------------------
# clip-native audio
# --------------------------------------------------------------------------------------------


@dataclass
class ClipAudio:
    path: Path
    has_speech: bool
    speech_conf: float
    rms_db: float


def _speech_conf(audio_path: Path, cache_dir: Optional[Path] = None) -> float:
    try:
        rows = classify_file(audio_path)
    except Exception as e:
        logger.warning("speech check failed for %s: %s", audio_path, e)
        return 0.0
    return max((max((v for k, v in labels.items() if k in SPEECH_LABELS), default=0.0) for _, labels in rows), default=0.0)


def extract_clip_audio_info(
    src: Path, in_sec: float, dur_sec: float, out_path: Path, speech_threshold: float = SPEECH_REJECT
) -> Optional[ClipAudio]:
    """Native audio of a video shot: 48 kHz stereo, 120 ms fades, with a speech measure."""
    audio = decode_audio(Path(src), start=max(in_sec, 0.0), dur=dur_sec)
    if audio is None or audio.shape[0] < int(0.2 * SAMPLE_RATE):
        return None
    want = int(round(dur_sec * SAMPLE_RATE))
    if audio.shape[0] < want:  # short source: pad with silence so placement math stays exact
        audio = np.concatenate([audio, np.zeros((want - audio.shape[0], 2), np.float32)])
    audio = _fade(audio[:want].astype(np.float32), 0.12, 0.12)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), audio, SAMPLE_RATE, subtype="FLOAT")
    conf = _speech_conf(out_path) if soundanalysis_available() else 0.0
    return ClipAudio(out_path, conf >= speech_threshold, conf, rms_dbfs(audio.mean(axis=1)))


def extract_clip_audio(src: Path, in_sec: float, dur_sec: float, out_path: Path) -> Optional[Path]:
    """Path-only form of :func:`extract_clip_audio_info` (None if the clip has no audio)."""
    info = extract_clip_audio_info(src, in_sec, dur_sec, out_path)
    return info.path if info else None
