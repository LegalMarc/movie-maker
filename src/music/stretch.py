"""
Music reuse after small timing changes (P9).

A re-plan that moves a chapter by a second or two changes a cue's duration, which used to change
its cache hash and make ACE-Step render the whole cue again (about 8 to 40 s per job, several
jobs per cue, 23 GB of memory). Within ``MAX_STRETCH`` (3 percent) the cached render of the same
cue can be time-stretched to the new length instead: pitch kept, tempo scaled by the same ratio.

Four pieces live here:

* ``time_stretch``: the audio method (ffmpeg ``atempo``, see ``choose_method`` for why).
* ``family_key`` / ``exact_key``: what makes two cues "the same music". The family key leaves out
  everything that only moves with the cue's length (duration, absolute start, bar counts, the
  exact energy of each arc segment) and keeps everything that changes what ACE renders (caption,
  layers, key, base bpm, meter, seed policy, generation settings, tier and arc topology).
* ``StretchRegistry``: a JSON file in the music cache that remembers, per family, which chosen
  render came from which cue. Only genuine renders are registered, never stretched ones, so the
  ratio is always measured from the original and never compounds.
* ``stretch_cue``: the cue the stretched audio belongs to. Its bpm is the base bpm divided by the
  ratio and its arc, bar lines and pre-roll scale with it, so the assembly, the critic and the
  beat grid all see the same tempo the audio has.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

MAX_STRETCH = 0.03  # reuse a cached render when the new duration is within +-3 percent of it
STRETCH_VERSION = "s1"
REGISTRY_NAME = "stretch_registry.json"
SR = 48000


# ---------------------------------------------------------------------------------------------
# audio
# ---------------------------------------------------------------------------------------------


def _ffmpeg() -> str:
    for cand in ("/opt/homebrew/bin/ffmpeg", shutil.which("ffmpeg")):
        if cand and os.path.exists(cand):
            return cand
    return "ffmpeg"


def _ffmpeg_filters() -> str:
    try:
        return subprocess.run([_ffmpeg(), "-hide_banner", "-filters"], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return ""


def have_rubberband_filter() -> bool:
    """True when this ffmpeg build has the ``rubberband`` filter (it does not on this machine)."""
    import re

    return bool(re.search(r"^\s*[A-Z.]{2,3}\s+rubberband\s", _ffmpeg_filters(), re.M))


def _run_ffmpeg_filter(x: np.ndarray, sr: int, af: str) -> np.ndarray:
    import soundfile as sf

    with tempfile.TemporaryDirectory() as td:
        a, b = Path(td) / "a.wav", Path(td) / "b.wav"
        sf.write(str(a), x, sr, subtype="FLOAT")
        subprocess.run([_ffmpeg(), "-v", "error", "-y", "-i", str(a), "-af", af, "-c:a", "pcm_f32le", str(b)], check=True)
        y, _ = sf.read(str(b), dtype="float32", always_2d=True)
    return y


def _stretch_atempo(x: np.ndarray, ratio: float, sr: int) -> np.ndarray:
    # atempo takes a speed factor: output length = input length / factor
    return _run_ffmpeg_filter(x, sr, f"atempo={1.0 / ratio:.8f}")


def _stretch_rubberband(x: np.ndarray, ratio: float, sr: int) -> np.ndarray:
    if not have_rubberband_filter():
        raise RuntimeError("this ffmpeg build has no rubberband filter")
    return _run_ffmpeg_filter(x, sr, f"rubberband=tempo={1.0 / ratio:.8f}:pitch=1.0:transients=crisp:detector=compound:phase=laminar:window=standard:smoothing=off:formant=shifted:pitchq=quality:channels=together")


def _stretch_librosa(x: np.ndarray, ratio: float, sr: int) -> np.ndarray:
    import warnings

    import librosa

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # librosa 0.11 warns about unused hop_length and n_fft on every call
        cols = [librosa.effects.time_stretch(np.ascontiguousarray(x[:, c]), rate=1.0 / ratio) for c in range(x.shape[1])]
    n = min(len(c) for c in cols)
    return np.stack([c[:n] for c in cols], axis=1).astype("float32")


METHODS: Dict[str, Callable[[np.ndarray, float, int], np.ndarray]] = {
    "atempo": _stretch_atempo,
    "librosa": _stretch_librosa,
    "rubberband": _stretch_rubberband,
}
DEFAULT_METHOD = "atempo"


def choose_method() -> str:
    """ffmpeg ``rubberband`` when the build has it (best transients and phase), else ``atempo``.
    ``atempo`` is in every ffmpeg build."""
    return "rubberband" if have_rubberband_filter() else DEFAULT_METHOD


def time_stretch(x: np.ndarray, ratio: float, sr: int = SR, method: Optional[str] = None) -> np.ndarray:
    """Stretch ``x`` (n, channels) to ``ratio`` times its length, pitch kept. ratio > 1 is slower
    and longer. Tempo (bpm) scales by 1/ratio."""
    if ratio <= 0:
        raise ValueError("ratio must be positive")
    if abs(ratio - 1.0) < 1e-6:
        return x
    method = method or choose_method()
    if method not in METHODS:
        raise ValueError(f"unknown stretch method {method!r}; have {sorted(METHODS)}")
    y = METHODS[method](x, ratio, sr)
    # ffmpeg and the vocoders can differ from the exact length by a few samples: make it exact
    want = int(round(x.shape[0] * ratio))
    if y.shape[0] < want:
        y = np.pad(y, ((0, want - y.shape[0]), (0, 0)), mode="edge")
    return y[:want]


def stretched_path(cache_dir: Path, src: Path, ratio: float, method: str) -> Path:
    key = hashlib.sha256(f"{STRETCH_VERSION}|{Path(src).name}|{ratio:.6f}|{method}".encode()).hexdigest()[:10]
    return Path(cache_dir) / "stretched" / f"{Path(src).stem}_x{ratio:.4f}_{key}.wav"


def stretch_file(src: Path, ratio: float, cache_dir: Path, method: Optional[str] = None) -> Path:
    """Cached stretch of a WAV file under ``cache_dir/stretched`` (key = file name, ratio, method)."""
    import soundfile as sf

    method = method or choose_method()
    out = stretched_path(cache_dir, src, ratio, method)
    if out.exists() and out.stat().st_size > 10000:
        return out
    from .assembly import load_stereo_48k

    y = time_stretch(load_stereo_48k(Path(src)), ratio, SR, method)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.wav")
    sf.write(str(tmp), y, SR, subtype="FLOAT")
    tmp.replace(out)
    return out


# ---------------------------------------------------------------------------------------------
# identity: which cues are the same music
# ---------------------------------------------------------------------------------------------


def _cfg_dict(cfg) -> dict:
    return dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else dict(cfg or {})


def _tier_topology(cue) -> List[str]:
    """Tiers in order of appearance (sparse, mid, full ...), without how many bars each one lasts."""
    return [t for _, _, t in cue.tier_regions()]


def family_key(cue, cfg) -> str:
    """Hash of what decides the character of the audio, without anything that scales with length.

    In: id, caption, layers, key, meter, base bpm, pre-roll bars, ending, seeds, tier and cover
    settings, generation settings, tag sequence of the arc and the tier sequence.
    Out: duration, absolute start, bar counts, arc energies and times, hits (all move with the plan)."""
    from . import assembly
    from .ace_generator import ACE_CACHE_VERSION

    d = {
        "v": ACE_CACHE_VERSION, "id": cue.id, "caption": cue.caption, "layers": cue.layers, "key": cue.keyscale,
        "ts": cue.timesignature, "bpm": round(float(cue.base_bpm or cue.bpm), 3), "pre_bars": cue.pre_bars, "ending": cue.ending,
        "seeds": list(cue.seeds), "tier_edges": list(cue.tier_edges), "cover_strengths": dict(cue.cover_strengths),
        "tier_db": dict(cue.tier_db), "tier_db_default": assembly.TIER_DB, "cfg": _cfg_dict(cfg),
        "tags": [p.tag for p in cue.arc], "tiers": _tier_topology(cue),
    }
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]


def exact_key(cue, cfg) -> str:
    """Hash of everything that changes the render, duration included (what the ACE cache keys on)."""
    from . import assembly
    from .ace_generator import _base_job, _job_hash

    base_tier, _ = cue.arrangement()
    d = {
        "family": family_key(cue, cfg), "job": _job_hash(_base_job(cue, 0, base_tier, cfg)),
        "regions": cue.tier_regions(), "lead": round(cue.lead_sec, 4), "bar": round(cue.bar_sec, 5),
        "tier_db": dict(cue.tier_db), "tier_db_default": assembly.TIER_DB,
    }
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------------------------


@dataclass
class RegistryEntry:
    exact: str
    family: str
    duration_sec: float
    wav: str  # file name inside the cache dir
    seed: int
    cue: dict

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


class StretchRegistry:
    """``cache_dir/stretch_registry.json``: genuine chosen renders per family. Tolerant of a missing or
    damaged file (it then holds nothing and nothing is stretched)."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.path = self.cache_dir / REGISTRY_NAME
        self.entries: Dict[str, List[dict]] = {}
        try:
            self.entries = json.loads(self.path.read_text())
        except Exception:
            self.entries = {}

    def register(self, cue, cfg, wav: Path, seed: int) -> None:
        fam, ex = family_key(cue, cfg), exact_key(cue, cfg)
        e = RegistryEntry(ex, fam, float(cue.duration_sec), Path(wav).name, int(seed), cue_to_dict(cue)).to_dict()
        lst = [x for x in self.entries.get(fam, []) if x["exact"] != ex]
        lst.append(e)
        self.entries[fam] = lst[-12:]  # a family never needs more sources than a handful of durations

    def find(self, cue, cfg, max_stretch: float = MAX_STRETCH) -> Optional[Tuple[dict, float]]:
        """Closest registered render of the same family within ``max_stretch``, as (entry, ratio) where
        ratio = new duration / source duration. None when there is none or its file is gone."""
        best = None
        for e in self.entries.get(family_key(cue, cfg), []):
            r = cue.duration_sec / e["duration_sec"]
            if abs(r - 1.0) <= max_stretch + 1e-9 and (self.cache_dir / e["wav"]).exists():
                if best is None or abs(r - 1.0) < abs(best[1] - 1.0):
                    best = (e, r)
        return best

    def has_exact(self, cue, cfg) -> bool:
        ex = exact_key(cue, cfg)
        return any(e["exact"] == ex for e in self.entries.get(family_key(cue, cfg), []))

    def save(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.entries, indent=1, sort_keys=True))
        tmp.replace(self.path)


# ---------------------------------------------------------------------------------------------
# the cue the stretched audio belongs to
# ---------------------------------------------------------------------------------------------


def cue_to_dict(cue) -> dict:
    return dataclasses.asdict(cue)


def cue_from_dict(d: dict):
    from .cue_sheet import ArcPoint, Cue

    d = dict(d)
    d["arc"] = [ArcPoint(**a) for a in d["arc"]]
    return Cue(**d)


def stretch_cue(source, new, ratio: float):
    """The cue that the source render, stretched by ``ratio`` (new duration / source duration),
    actually realises, placed at the new plan's position.

    Audio truth comes from the source: its arc, bar levels, caption and layers. They are scaled:
    the bpm becomes base bpm / ratio (so ``bar_sec``, the pre-roll ``lead_sec``, the half-beat stop
    gap and every bar-quantised splice and riser point scale by ``ratio`` too), arc times scale by
    ``ratio``. Plan truth comes from the new cue: id, start, section ids, kinds, transition and
    ending. Card hits are re-quantised from the new plan's exact card times to the stretched bar
    grid. ``stretch_ratio`` and ``base_bpm`` record what was done."""
    base = float(source.base_bpm or source.bpm)
    arc = [dataclasses.replace(p, rel_time_sec=round(p.rel_time_sec * ratio, 3)) for p in source.arc]
    cue = dataclasses.replace(
        source, id=new.id, start_sec=new.start_sec, duration_sec=new.duration_sec, bpm=base / ratio, arc=arc,
        section_ids=list(new.section_ids), kinds=list(new.kinds), transition_in=new.transition_in,
        crossfade_bars=new.crossfade_bars, ending=new.ending, lift=new.lift, level_bias_db=new.level_bias_db,
        requested_bpm=new.requested_bpm, grid_error_sec=0.0, hits=[], hits_raw=list(new.hits_raw),
        base_bpm=base, stretch_ratio=float(ratio),
    )
    bar = cue.bar_sec
    cue.hits = [round(round(h / bar) * bar, 3) for h in (new.hits_raw or new.hits)]
    return cue
