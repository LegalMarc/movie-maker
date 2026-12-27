"""
Bridge module for ACE-Step 1.5 music foundation model.
Orchestrates multi-movement documentary scoring on Apple Silicon MLX. Movement prompts and
seeds come from the project manifest; nothing here is project specific.
"""

import logging
import os
import subprocess
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.core.jobs import JOB_TYPES, acquire, job

logger = logging.getLogger(__name__)


class AceStepMusicGenerator:
    """Orchestrates ACE-Step 1.5 generation on Apple Silicon using the local MLX backend."""

    def __init__(self, workspace_root: Path):
        self.workspace_root = Path(workspace_root)
        self.ace_dir = self.workspace_root / "external" / "ACE-Step-1.5"
        self.ace_python = self.ace_dir / ".venv" / "bin" / "python"
        self.script_path = self.ace_dir / "generate_soundtrack.py"
        self.sync_script()

    def sync_script(self) -> None:
        """Keep the wrapper inside the ACE tree identical to src/music/generate_soundtrack.py."""
        src_script = self.workspace_root / "src" / "music" / "generate_soundtrack.py"
        if src_script.exists() and self.ace_dir.exists():
            if not self.script_path.exists() or self.script_path.read_bytes() != src_script.read_bytes():
                shutil.copyfile(src_script, self.script_path)

    def is_available(self) -> bool:
        """Checks if ACE-Step 1.5 environment and weights are installed."""
        self.sync_script()
        if not self.ace_python.exists() or not self.script_path.exists():
            return False
        checkpoints_dir = self.ace_dir / "checkpoints"
        turbo_dir = checkpoints_dir / "acestep-v15-turbo"
        return turbo_dir.exists() and any(turbo_dir.glob("*.safetensors"))

    def generate_cue(
        self,
        prompt: str,
        duration_sec: float,
        output_path: Path,
        seed: int = 42,
    ) -> bool:
        """Generates a single musical cue using ACE-Step 1.5."""
        if not self.is_available():
            logger.warning("ACE-Step 1.5 checkpoints not yet available, cannot generate cue.")
            return False

        logger.info(f"Generating ACE-Step cue ({duration_sec:.1f}s): '{prompt[:50]}...'")
        cmd = [
            str(self.ace_python),
            str(self.script_path),
            "--prompt", prompt,
            "--duration", str(round(duration_sec, 1)),
            "--output", str(output_path),
            "--seed", str(seed),
            "--steps", "8",
        ]
        try:
            # Generations longer than ~2 min die silently (SIGKILL, exit 137) inside the MLX VAE
            # decode with the auto-selected 1024-frame chunk on this machine. 256-frame chunks
            # decode a 150 s cue fine. An explicit ACESTEP_MLX_VAE_CHUNK in the caller's env wins.
            env = dict(os.environ)
            env.setdefault("ACESTEP_MLX_VAE_CHUNK", "256")
            # one ACE generation on the machine at a time (about 23 GB resident); see src/core/jobs.py
            with job("ace", description=f"ACE-Step cue {duration_sec:.0f}s: {prompt[:40]}"):
                res = subprocess.run(cmd, cwd=str(self.ace_dir), capture_output=True, text=True, check=True, env=env)
            logger.info(f"ACE-Step generated successfully: {output_path}")
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"ACE-Step generation failed: {e.stderr or e.stdout}")
            return False

    def compose_score_for_timeline(
        self,
        movement_durations: List[float],
        output_path: Path,
        crossfade_sec: float = 4.0,
        movements: Optional[List[Tuple[str, str, int]]] = None,
    ) -> Path:
        """Timeline-fitted score, exact length sum(durations), no looping (D9).

        ``movements`` is a list of (key, prompt, seed) matching ``movement_durations``."""
        if movements is None:
            raise ValueError("movements (key, prompt, seed) are required; they come from the project manifest")
        return _compose_score_for_timeline(self, movement_durations, output_path, crossfade_sec, movements)


# ---------------------------------------------------------------------------
# Timeline-fitted score (D9)
# ---------------------------------------------------------------------------

SCORE_SAMPLE_RATE = 48000
DEFAULT_GEN_SEC = 150.0
GEN_HEADROOM_SEC = 20.0
FINAL_FADE_SEC = 2.5  # safety tail only; the real cadence is aligned to the end (D20)
SILENCE_DBFS = -50.0
SILENCE_BLOCK_SEC = 0.25


def plan_score_segments(
    movement_durations: List[float], crossfade_sec: float = 4.0
) -> List[Tuple[float, float]]:
    """Return (segment_length_sec, start_offset_in_output_sec) per movement.

    Movements 1..n-1 are ``d_i + crossfade`` long (their tail overlaps the next
    movement); the last is ``d_n``. Output length is exactly ``sum(durations)``.
    """
    n = len(movement_durations)
    if n < 1:
        raise ValueError("movement_durations must not be empty")
    if any(d <= crossfade_sec for d in movement_durations):
        raise ValueError(f"every movement must be longer than the crossfade ({crossfade_sec}s)")
    plan, start = [], 0.0
    for i, d in enumerate(movement_durations):
        seg = d + (crossfade_sec if i < n - 1 else 0.0)
        plan.append((seg, start))
        start += d
    return plan


def _equal_power_crossfade(a, b, n: int):
    """Join stereo arrays a and b overlapping n samples with equal-power curves."""
    import numpy as np

    t = np.linspace(0.0, np.pi / 2, n, endpoint=False)[:, None]
    mid = a[-n:] * np.cos(t) + b[:n] * np.sin(t)
    return np.concatenate([a[:-n], mid, b[n:]], axis=0)


def _load_stereo_48k(path: Path):
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    data = data[:, :2]
    if sr != SCORE_SAMPLE_RATE:
        from scipy.signal import resample_poly
        from math import gcd

        g = gcd(sr, SCORE_SAMPLE_RATE)
        data = resample_poly(data, SCORE_SAMPLE_RATE // g, sr // g, axis=0).astype("float32")
    return data


def trim_trailing_silence(data, threshold_db: float = SILENCE_DBFS, block_sec: float = SILENCE_BLOCK_SEC):
    """Cut a generation at the end of its last block whose RMS exceeds threshold_db (dBFS).

    ACE-Step cues often end their natural cadence well before the requested length and then
    hold digital near-silence. Aligning the END of such a file to the film end would put the
    silence over the finale, so the dead tail is removed first (D20)."""
    import numpy as np

    blk = max(1, int(round(block_sec * SCORE_SAMPLE_RATE)))
    n = data.shape[0] // blk
    if n == 0:
        return data
    x = data[: n * blk].astype("float64").reshape(n, blk, -1)
    rms_db = 10 * np.log10(np.maximum((x * x).mean(axis=(1, 2)), 1e-12))
    loud = np.nonzero(rms_db > threshold_db)[0]
    if loud.size == 0:
        return data
    return data[: (int(loud[-1]) + 1) * blk]


def assemble_score_from_movements(
    movement_wavs: List[Path],
    movement_durations: List[float],
    output_path: Path,
    crossfade_sec: float = 4.0,
    final_fade_sec: float = FINAL_FADE_SEC,
):
    """Trim, crossfade and fade the movement WAVs into one score of exact length.

    Movements before the last are trimmed from their end. The last movement loses its
    silent tail, then is taken from its END so its natural cadence lands on the final frame, then a
    ``final_fade_sec`` fade-out is applied. No looping anywhere.
    """
    import numpy as np
    import soundfile as sf

    sr = SCORE_SAMPLE_RATE
    plan = plan_score_segments(movement_durations, crossfade_sec)
    n = len(movement_wavs)
    if n != len(plan):
        raise ValueError("movement_wavs and movement_durations differ in length")
    xf = int(round(crossfade_sec * sr))
    segs = []
    for i, (wav, (seg_len, _)) in enumerate(zip(movement_wavs, plan)):
        data = _load_stereo_48k(wav)
        need = int(round(seg_len * sr))
        if data.shape[0] < need:
            raise ValueError(f"{Path(wav).name} is {data.shape[0]/sr:.1f}s, need {seg_len:.1f}s")
        if i == n - 1:
            data = trim_trailing_silence(data)
            if data.shape[0] < need:
                raise ValueError(f"{Path(wav).name} has only {data.shape[0]/sr:.1f}s of music before its silent tail, need {seg_len:.1f}s")
            segs.append(data[-need:])
        else:
            segs.append(data[:need])
    out = segs[0]
    for s in segs[1:]:
        out = _equal_power_crossfade(out, s, xf)
    total = int(round(sum(movement_durations) * sr))
    out = out[:total]
    fade_n = min(int(round(final_fade_sec * sr)), out.shape[0])
    if fade_n > 0:
        # cosine-squared fade to silence
        ramp = np.cos(np.linspace(0.0, np.pi / 2, fade_n)) ** 2
        out[-fade_n:] *= ramp[:, None].astype("float32")
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.98:
        out = out * (0.98 / peak)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), out, sr, subtype="FLOAT")
    return output_path


def _movement_cache_path(cache_dir: Path, name: str, prompt: str, seed: int, gen_sec: float) -> Path:
    import hashlib

    key = hashlib.sha256(f"{prompt}|{seed}|{gen_sec:.1f}".encode()).hexdigest()[:10]
    return cache_dir / f"mov_{name}_s{seed}_g{int(gen_sec)}_{key}.wav"


def _compose_score_for_timeline(
    self: "AceStepMusicGenerator",
    movement_durations: List[float],
    output_path: Path,
    crossfade_sec: float = 4.0,
    movements: Optional[List[Tuple[str, str, int]]] = None,
) -> Path:
    """Compose a score whose length is exactly ``sum(movement_durations)``.

    Each movement is generated once at ``max(150, needed + 20)`` seconds and cached
    by prompt + seed + generation length, so a one-second edit shift only re-trims.
    """
    output_path = Path(output_path)
    if len(movement_durations) != len(movements):
        raise ValueError(f"expected {len(movements)} movement durations")
    plan = plan_score_segments(movement_durations, crossfade_sec)
    cache_dir = output_path.parent / "ace_movements_ext"
    cache_dir.mkdir(parents=True, exist_ok=True)
    wavs = []
    for (name, prompt, seed), (seg_len, _) in zip(movements, plan):
        gen_sec = max(DEFAULT_GEN_SEC, float(int(seg_len + GEN_HEADROOM_SEC + 0.999)))
        wav = _movement_cache_path(cache_dir, name, prompt, seed, gen_sec)
        if not wav.exists() or wav.stat().st_size < 10000:
            # Reuse any cached generation long enough for this need (same prompt+seed).
            reusable = [
                p for p in cache_dir.glob(f"mov_{name}_s{seed}_g*_*.wav")
                if p.stat().st_size > 10000 and int(p.name.split("_g")[1].split("_")[0]) >= seg_len + 2
            ]
            if reusable:
                wav = sorted(reusable)[0]
            elif not self.generate_cue(prompt, gen_sec, wav, seed=seed):
                raise RuntimeError(f"Failed to generate ACE-Step movement: {name}")
        wavs.append(wav)
    return assemble_score_from_movements(wavs, movement_durations, output_path, crossfade_sec)




# ---------------------------------------------------------------------------
# Cue-sheet scoring (D32-D35): candidates, critic, repaint, assembly
# ---------------------------------------------------------------------------

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

from .stretch import MAX_STRETCH  # noqa: E402  (re-exported: the reuse threshold, see src/music/stretch.py)

ACE_CACHE_VERSION = "v1"
MIN_RETIME_CLARITY = 2.0


@dataclass
class GenConfig:
    """How a cue is rendered. All fields feed the cache hash."""

    sec_per_line: float = 4.0
    descriptors: bool = False
    thinking: bool = True
    steps: int = 8
    shift: float = 3.0
    caption_suffix: str = ""
    arc_prose: bool = True  # non-arranged mode only: append Cue.arc_prose() to the caption
    arrange: bool = True  # D36: texture follows the arc (sparse base + denser tiers)
    arrange_mode: str = "cover"  # "cover": time-locked covers of the base per tier, spliced on bar lines; "repaint": chained repaints
    cover_strengths: Dict = field(default_factory=lambda: {"mid": 0.45, "full": 0.3, "peak": 0.25})  # lower = further from the sparse base
    splice_bars: float = 0.5
    sparse_suffix: str = ", steady, unchanging, constant level, no development, no build, no climax"  # keeps the base from evolving on its own (probe: RMS span 29-50 dB down to 2.5-6 dB)
    repaint_mode: str = "aggressive"
    repaint_strength: float = 0.5
    extra: Dict = field(default_factory=dict)  # extra ACE job fields (e.g. use_cot_caption)


@dataclass
class CueResult:
    id: str
    section_ids: List[str]
    start_sec: float
    duration_sec: float
    bpm_requested: float  # the cue's bpm; for a stretched cue the base bpm divided by stretch_ratio
    bpm_measured: float
    retime_factor: float
    beat_period_sec: float
    beat_origin_sec: float  # film time of a beat at/after the cue start (0 offset after alignment)
    bar_sec: float
    seed: int
    repainted: bool
    score: float
    terms: Dict[str, float]
    rejected: Optional[str]
    candidates: List[Dict]
    wav: str
    gain_db: float
    ride: Dict[str, float] = field(default_factory=dict)
    stretch_ratio: float = 1.0  # 1.0 = rendered for this length; otherwise the cached render was time-stretched by this ratio (new length / cached length)
    stretch_source_duration_sec: Optional[float] = None  # duration of the cue the cached render was made for
    bpm_base: Optional[float] = None  # bpm of the cached render before the stretch
    stretch_method: Optional[str] = None


@dataclass
class ScoreResult:
    path: Path
    total_sec: float
    cues: List[CueResult]
    boundaries: List[float]
    hit_times: List[Tuple[float, str]]
    end_shift_sec: float
    wall_sec: float
    generation_wall_sec: float
    plan_problems: List[str] = field(default_factory=list)

    @property
    def stretched(self) -> List[dict]:
        """Cues that reused a time-stretched cached render: id, ratio, bpm before and after, source length.
        Goes into render.json so a score made from stretched audio is visible there."""
        return [{"id": c.id, "ratio": round(c.stretch_ratio, 5), "bpm_base": c.bpm_base, "bpm": round(c.bpm_requested, 3),
                 "source_duration_sec": c.stretch_source_duration_sec, "duration_sec": round(c.duration_sec, 3), "method": c.stretch_method}
                for c in self.cues if c.stretch_ratio != 1.0]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["path"] = str(self.path)
        d["stretched"] = self.stretched
        return d


def _job_for(cue, seed: int, out: Path, cfg: GenConfig, **extra) -> dict:
    job = {
        "id": f"{cue.id}_s{seed}",
        "output": str(out),
        "caption": cue.caption + (cue.arc_prose() if cfg.arc_prose else "") + cfg.caption_suffix,
        "lyrics": cue.lyrics(cfg.sec_per_line, cfg.descriptors, gen_duration=cue.generation_duration()),
        "bpm": cue.bpm,
        "keyscale": cue.keyscale,
        "timesignature": str(cue.timesignature),
        "duration": cue.generation_duration(),
        "seed": int(seed),
        "inference_steps": cfg.steps,
        "shift": cfg.shift,
        "thinking": cfg.thinking,
    }
    job.update(cfg.extra)
    job.update(extra)
    return job


def _job_hash(job: dict) -> str:
    d = {k: v for k, v in job.items() if k not in ("output", "id")}
    return hashlib.sha256((ACE_CACHE_VERSION + json.dumps(d, sort_keys=True, default=str)).encode()).hexdigest()[:10]


def _cue_seeds(cue, n: int) -> List[int]:
    if cue.seeds and len(cue.seeds) >= n:
        return list(cue.seeds[:n])
    base = int(hashlib.sha1(cue.id.encode()).hexdigest()[:6], 16) % 9000 + 1000
    seeds = list(cue.seeds)
    k = 0
    while len(seeds) < n:
        s = base + 17 * k
        k += 1
        if s not in seeds:
            seeds.append(s)
    return seeds


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)


class _WorkerPool:
    """Persistent ACE worker processes (``generate_soundtrack.py --serve``). Models load once per
    worker and stay resident; jobs are pulled from a shared queue so a slow job never idles the
    other worker. RESOURCE NOTE: each MLX server (DiT + 1.7B LM) holds about 23 GB resident, so the
    default everywhere is ONE worker (``workers=1``); raise it only on an idle machine. The pool is
    a context manager and always shuts its servers down when the batch ends."""

    def __init__(self, gen: "AceStepMusicGenerator", workers: int, log_dir: Path):
        self.gen, self.n, self.log_dir = gen, max(1, workers), Path(log_dir)
        self.procs: List[subprocess.Popen] = []
        self.logs = []
        self._lease = None

    def __enter__(self):
        # The ACE slot is held while the servers are resident (start to shutdown), so two processes can never both
        # hold 23 GB models. It blocks here, before any server starts, while another process holds it.
        # Each worker is a separate 23 GB server, so a pool of n books n times the type's memory.
        self._lease = acquire("ace", description=f"ACE-Step server pool x{self.n}",
                              memory_gb=JOB_TYPES["ace"].memory_gb * self.n)
        try:
            self.gen.sync_script()
            self.log_dir.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ)
            env.setdefault("ACESTEP_MLX_VAE_CHUNK", "256")
            for i in range(self.n):
                lf = open(self.log_dir / f"worker_{os.getpid()}_{i}.log", "w")
                self.logs.append(lf)
                self.procs.append(subprocess.Popen(
                    [str(self.gen.ace_python), str(self.gen.script_path), "--serve"], cwd=str(self.gen.ace_dir),
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf, text=True, env=env, bufsize=1,
                ))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        try:
            self._shutdown()
        finally:
            lease, self._lease = getattr(self, "_lease", None), None
            if lease is not None:
                lease.release()

    def _shutdown(self) -> None:
        for p in self.procs:
            try:
                p.stdin.write("quit\n")
                p.stdin.flush()
                p.stdin.close()
            except Exception:
                pass
        for p in self.procs:
            try:
                p.wait(timeout=60)
            except Exception:
                p.kill()
        for lf in self.logs:
            lf.close()
        # housekeeping: nothing in the ACE scratch dir outlives the batch
        tmp = self.gen.ace_dir / "output" / "soundtrack_tmp"
        if tmp.is_dir():
            for f in tmp.iterdir():
                try:
                    if f.is_file():
                        f.unlink()
                except OSError:
                    pass

    def run(self, jobs: List[dict]) -> Dict[str, dict]:
        import queue

        q: "queue.Queue[dict]" = queue.Queue()
        for j in jobs:
            q.put(j)
        results: Dict[str, dict] = {}
        errors: List[str] = []
        lock = threading.Lock()

        def work(proc: subprocess.Popen) -> None:
            while True:
                try:
                    j = q.get_nowait()
                except queue.Empty:
                    return
                try:
                    proc.stdin.write(json.dumps(j) + "\n")
                    proc.stdin.flush()
                    while True:
                        line = proc.stdout.readline()
                        if not line:
                            raise RuntimeError("worker died")
                        if line.startswith("RESULT "):
                            r = json.loads(line[7:])
                            break
                except Exception as e:
                    with lock:
                        errors.append(f"{j.get('id')}: {e!r}")
                    return
                with lock:
                    results[r.get("id")] = r
                    if not r.get("ok"):
                        errors.append(f"{r.get('id')}: {r.get('error')}")
                logger.info("ace job %s ok=%s %.0fs", r.get("id"), r.get("ok"), r.get("sec", 0))

        threads = [threading.Thread(target=work, args=(p,)) for p in self.procs]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise RuntimeError(f"ACE jobs failed: {errors}")
        return results


def _run_jobs(self: "AceStepMusicGenerator", jobs: List[dict], workers: int = 1, log_dir: Optional[Path] = None) -> Dict[str, dict]:
    """Run ACE jobs and return {job id: result}; raises if any failed. Jobs whose output already
    exists are skipped. Uses the persistent pool of the surrounding ``compose`` when there is one,
    otherwise starts a short-lived pool."""
    if not self.is_available():
        raise RuntimeError("ACE-Step 1.5 is not available")
    pending = [j for j in jobs if not (Path(j["output"]).exists() and Path(j["output"]).stat().st_size > 10000)]
    if not pending:
        return {}
    pool = getattr(self, "_pool", None)
    if pool is not None:
        res = pool.run(pending)
    else:
        with _WorkerPool(self, min(workers, len(pending)), Path(log_dir) if log_dir else self.ace_dir / "output") as p:
            res = p.run(pending)
    missing = [j["id"] for j in pending if not Path(j["output"]).exists()]
    if missing:
        raise RuntimeError(f"ACE jobs produced no output: {missing}")
    return res


def _generate_cue_candidates(
    self: "AceStepMusicGenerator", cue, n: int = 3, cache_dir: Optional[Path] = None,
    cfg: Optional[GenConfig] = None, workers: int = 1,
) -> List[Tuple[int, Path]]:
    """Render ``n`` seeds of one cue (cached by the full parameter hash). Returns [(seed, wav)].
    With ``cfg.arrange`` (default) each candidate is an arranged render: sparse base plus time-locked
    covers per texture tier, spliced on bar lines. One ACE server serves the whole call and is shut
    down when it returns."""
    cache = Path(cache_dir or (self.workspace_root / "data" / "inputs" / "music" / "ace_cues")).resolve()
    if getattr(self, "_pool", None) is not None:
        return _generate_many(self, [cue], n, cache_dir, cfg, workers)[cue.id]
    self._pool = _WorkerPool(self, workers, cache / "logs")
    self._pool.__enter__()
    try:
        return _generate_many(self, [cue], n, cache_dir, cfg, workers)[cue.id]
    finally:
        pool, self._pool = self._pool, None
        pool.__exit__(None, None, None)


def _generate_many(self, cues, n, cache_dir, cfg, workers) -> Dict[str, List[Tuple[int, Path]]]:
    cfg = cfg or GenConfig()
    cache_dir = Path(cache_dir or (self.workspace_root / "data" / "inputs" / "music" / "ace_cues")).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    if cfg.arrange:
        fn = _generate_arranged_covers if cfg.arrange_mode == "cover" else _generate_arranged
        return fn(self, cues, n, cache_dir, cfg, workers)
    jobs, table = [], {}
    for cue in cues:
        table[cue.id] = []
        for seed in _cue_seeds(cue, n):
            job = _job_for(cue, seed, Path("x"), cfg)
            out = cache_dir / f"cue_{_safe(cue.id)}_s{seed}_{_job_hash(job)}.wav"
            job["output"] = str(out)
            jobs.append(job)
            table[cue.id].append((seed, out))
    _run_jobs(self, jobs, workers=workers, log_dir=cache_dir / "logs")
    return table


def _base_job(cue, seed: int, base_tier: str, cfg: GenConfig) -> dict:
    job = _job_for(cue, seed, Path("x"), cfg)
    job["caption"] = cue.layer_caption(base_tier).replace(", instrumental", "") + cfg.sparse_suffix + ", instrumental" + cfg.caption_suffix
    job["lyrics"] = cue.tier_lyrics(base_tier, job["duration"], cfg.sec_per_line)
    return job


def _pass_job(cue, seed: int, k: int, tier: str, a: float, b: float, src: Path, cfg: GenConfig) -> dict:
    job = _job_for(
        cue, seed + 7 * (k + 1), Path("x"), cfg, task_type="repaint", src_audio=str(src),
        repainting_start=round(cue.lead_sec + a, 3), repainting_end=round(cue.lead_sec + b, 3),
        thinking=False, repaint_mode=cfg.repaint_mode, repaint_strength=cfg.repaint_strength,
    )
    job["caption"] = cue.layer_caption(tier) + cfg.caption_suffix
    return job


def _cover_job(cue, seed: int, tier: str, src: Path, cfg: GenConfig) -> dict:
    job = _job_for(
        cue, seed, Path("x"), cfg, task_type="cover", src_audio=str(src), thinking=False,
        audio_cover_strength=float({**cfg.cover_strengths, **cue.cover_strengths}.get(tier, 0.4)),
    )
    job["id"] = f"{cue.id}_s{seed}_{tier}"
    job["caption"] = cue.layer_caption(tier) + cfg.caption_suffix
    job["lyrics"] = cue.tier_lyrics(tier, job["duration"], cfg.sec_per_line)
    return job


def _arranged_plan(cue, seed: int, cache_dir: Path, cfg: GenConfig) -> Tuple[dict, List[Tuple[str, dict]], Path]:
    """Jobs and output paths of one arranged candidate without running anything: the sparse base job,
    [(tier, cover job)] and the path of the spliced result. Every path is fixed by the job hashes, so
    this also answers "is this candidate already cached" (``_candidate_path``)."""
    from . import assembly

    base_tier, _ = cue.arrangement()
    base = _base_job(cue, seed, base_tier, cfg)
    base_out = cache_dir / f"cue_{_safe(cue.id)}_s{seed}_base_{_job_hash(base)}.wav"
    base["output"] = str(base_out)
    tiers = sorted({t for _, _, t in cue.tier_regions()} - {base_tier}, key=lambda t: TIER_ORDER_LOCAL[t])
    covers = []
    for tier in tiers:
        job = _cover_job(cue, seed, tier, base_out, cfg)
        job["output"] = str(cache_dir / f"cue_{_safe(cue.id)}_s{seed}_cov{tier}_{_job_hash(job)}.wav")
        covers.append((tier, job))
    key = hashlib.sha256(json.dumps(
        [base_out.name, sorted((t, Path(j["output"]).name) for t, j in covers),
         cue.tier_regions(), cfg.splice_bars, cue.lead_sec, round(cue.bar_sec, 4), cue.tier_db, assembly.TIER_DB], default=str).encode()).hexdigest()[:10]
    return base, covers, cache_dir / f"cue_{_safe(cue.id)}_s{seed}_arr_{key}.wav"


def _candidate_path(cue, seed: int, cache_dir: Path, cfg: GenConfig) -> Optional[Path]:
    """Where the finished candidate for (cue, seed) lives. None for the legacy chained-repaint mode."""
    if not cfg.arrange:
        job = _job_for(cue, seed, Path("x"), cfg)
        return cache_dir / f"cue_{_safe(cue.id)}_s{seed}_{_job_hash(job)}.wav"
    if cfg.arrange_mode != "cover":
        return None
    return _arranged_plan(cue, seed, cache_dir, cfg)[2]


def _needs_generation(cue, n: int, cache_dir: Path, cfg: GenConfig) -> bool:
    """True when ACE would have to run for the first ``n`` candidates of this cue. ACE jobs depend on the
    music (caption, layers, bpm, key, seed) and on the generation length, which is whole bars, so a plan
    that moves a cue by less than a bar usually needs no job at all: the cached layers are only spliced
    again. Only when a job is missing is a time-stretched cached render an alternative."""
    def done(p: Path) -> bool:
        return p.exists() and p.stat().st_size > 10000

    for seed in _cue_seeds(cue, n):
        if not cfg.arrange:
            if not done(_candidate_path(cue, seed, cache_dir, cfg)):
                return True
        elif cfg.arrange_mode != "cover":
            return True
        else:
            base, covers, _ = _arranged_plan(cue, seed, cache_dir, cfg)
            if not all(done(Path(j["output"])) for j in [base] + [j for _, j in covers]):
                return True
    return False


def _generate_arranged_covers(self, cues, n, cache_dir, cfg, workers) -> Dict[str, List[Tuple[int, Path]]]:
    """Arrangement by time-locked covers (D36, measured to work on turbo): render a SPARSE base,
    then one cover of the whole base per denser tier with that tier's caption (cover keeps the
    base's timing, onset-envelope correlation 0.85 to 0.92, lag 0 ms) and splice the tiers together
    on bar lines (``assembly.splice_layers``). Repaint was tried first and changed texture too little
    (perc ratio 0.11 to 0.14) or leaked outside the region (aggressive, auto mask)."""
    from . import assembly

    plans = {(cue.id, seed): _arranged_plan(cue, seed, cache_dir, cfg) for cue in cues for seed in _cue_seeds(cue, n)}
    _run_jobs(self, [p[0] for p in plans.values()], workers=workers, log_dir=cache_dir / "logs")
    _run_jobs(self, [j for p in plans.values() for _, j in p[1]], workers=workers, log_dir=cache_dir / "logs")
    table = {}
    for cue in cues:
        base_tier, _ = cue.arrangement()
        table[cue.id] = []
        regions = cue.tier_regions()
        for seed in _cue_seeds(cue, n):
            base, covers, out = plans[(cue.id, seed)]
            if not out.exists():
                import soundfile as sf

                layers = {base_tier: assembly.load_stereo_48k(Path(base["output"]))}
                for tier, job in covers:
                    layers[tier] = assembly.load_stereo_48k(Path(job["output"]))
                layers = assembly.level_layers(layers, cue.lead_sec, cue.duration_sec, cue.tier_db)
                x = assembly.splice_layers(layers, regions, cue.lead_sec, cue.bar_sec, cfg.splice_bars)
                sf.write(str(out), x, assembly.SR, subtype="FLOAT")
            table[cue.id].append((seed, out))
    return table


TIER_ORDER_LOCAL = {"sparse": 0, "mid": 1, "full": 2, "peak": 3}


def _generate_arranged(self, cues, n, cache_dir, cfg, workers) -> Dict[str, List[Tuple[int, Path]]]:
    """Arrangement by repaint (D36). Per (cue, seed): render a SPARSE base, then chain repaints of
    the build and peak regions with progressively denser captions (mid, full, peak). Jobs of the same
    stage are batched through the one worker so the model loads once."""
    state = {}  # (cue.id, seed) -> current wav
    plans = {}
    jobs = []
    for cue in cues:
        base, passes = cue.arrangement()
        plans[cue.id] = passes
        for seed in _cue_seeds(cue, n):
            job = _base_job(cue, seed, base, cfg)
            out = cache_dir / f"cue_{_safe(cue.id)}_s{seed}_base_{_job_hash(job)}.wav"
            job["output"] = str(out)
            jobs.append(job)
            state[(cue.id, seed)] = out
    _run_jobs(self, jobs, workers=workers, log_dir=cache_dir / "logs")
    by_id = {c.id: c for c in cues}
    for k in range(max((len(p) for p in plans.values()), default=0)):
        jobs = []
        for (cid, seed), cur in list(state.items()):
            if k >= len(plans[cid]):
                continue
            tier, a, b = plans[cid][k]
            job = _pass_job(by_id[cid], seed, k, tier, a, b, cur, cfg)
            out = cache_dir / f"cue_{_safe(cid)}_s{seed}_p{k}{tier}_{_job_hash(job)}.wav"
            job["output"] = str(out)
            jobs.append(job)
            state[(cid, seed)] = out
        _run_jobs(self, jobs, workers=workers, log_dir=cache_dir / "logs")
    return {c.id: [(seed, state[(c.id, seed)]) for seed in _cue_seeds(c, n)] for c in cues}


def _analyze_cached(cue, wav: Path, cache_dir: Path, need_sec: float):
    """Critic report for one candidate, cached next to the WAV (arrays included for plots)."""
    from . import critic

    key = hashlib.sha256(
        json.dumps({"w": wav.name, "arc": cue.params(), "weights": critic.WEIGHTS, "need": need_sec, "v": 7}, sort_keys=True, default=str).encode()
    ).hexdigest()[:12]
    f = cache_dir / "critic" / f"{wav.stem}_{key}.json"
    if f.exists():
        try:
            rep = critic.CriticReport.from_dict(json.loads(f.read_text()))
            return rep
        except Exception:
            pass
    rep = critic.analyze_file(wav, cue, need_sec=need_sec, cache_dir=cache_dir)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rep.to_dict(arrays=True)))
    return rep


def _repaint_attempts(self, cue, best_seed, best_wav, best_rep, cache_dir, cfg, workers, max_rounds=1):
    """Try repainting the weakest arc region of the best candidate; keep a result only if the
    critic score improves. Returns (seed, wav, report, repainted)."""
    from . import critic

    cur = (best_seed, best_wav, best_rep, False)
    for rnd in range(max_rounds):
        span = critic.weakest_segment(cur[2], cue)
        if span is None:
            break
        a, b = span
        # which tag does that region want? use the arc segment at its midpoint
        mid = (a + b) / 2
        want = next((p for s0, s1, p in cue.segment_spans() if s0 <= mid < s1), cue.arc[-1])
        hint = {"build": "rising intensity, crescendo, building momentum", "pre-chorus": "rising intensity, building",
                "chorus": "full, powerful, climactic, big dynamics", "drop": "full, powerful, big impact",
                "breakdown": "sparse, quiet, space", "outro": "winding down, resolving", "intro": "sparse, quiet opening",
                "verse": "steady groove, moderate dynamics"}.get(want.tag, "")
        jobs, outs = [], []
        for k in range(2):
            seed = cur[0] + 1000 * (rnd * 2 + k + 1)
            job = _job_for(cue, seed, Path("x"), cfg, task_type="repaint", src_audio=str(cur[1]),
                           repainting_start=round(cue.lead_sec + a, 3), repainting_end=round(cue.lead_sec + b, 3),
                           thinking=False, caption=cue.caption + ", " + hint, repaint_mode="aggressive")
            out = cache_dir / f"cue_{_safe(cue.id)}_rp_{cur[1].stem[-10:]}_{seed}_{_job_hash(job)}.wav"
            job["output"] = str(out)
            jobs.append(job)
            outs.append((seed, out))
        _run_jobs(self, jobs, workers=workers, log_dir=cache_dir / "logs")
        improved = False
        for seed, out in outs:
            rep = _analyze_cached(cue, out, cache_dir, cue.duration_sec)
            if rep.rejected is None and rep.score > cur[2].score + 0.01:
                cur = (seed, out, rep, True)
                improved = True
        if not improved:
            break
    return cur


def _compose_score_from_cue_sheet(
    self: "AceStepMusicGenerator",
    cues,
    out_wav: Path,
    n_candidates: int = 3,
    cache_dir: Optional[Path] = None,
    cfg: Optional[GenConfig] = None,
    workers: int = 1,
    repaint_below: float = 0.0,
    level_to_energy: bool = True,
    final_fade_sec: float = 0.0,
    ride_strength: float = 1.0,
    risers: bool = True,
    extra_seed_below: float = 0.6,
    max_extra_rounds: int = 2,
    min_density_corr: float = 0.6,
    allow_stretch: bool = True,
    max_stretch: float = MAX_STRETCH,
    force_regen=(),
) -> "ScoreResult":
    """Render, critique, repaint and assemble a cue sheet into one score of exact length.

    Pipeline: n seeds per cue (cached) -> critic -> best -> repaint weak region if the best score
    is below ``repaint_below`` -> tempo correction to the requested bpm -> beat alignment of the
    cue start -> level to the energy plan -> bar-aligned crossfades / hits -> end alignment of the
    final cadence (trailing silence trimmed first).

    Reuse (P9, src/music/stretch.py): a cue with no cached render of its exact length, whose music
    (caption, layers, key, base bpm, seeds, generation settings, tier and arc topology) matches a
    cached render made for a length within ``max_stretch`` (3 percent), is not generated. The cached
    chosen render is time-stretched to the new length instead, pitch kept, tempo and the cue's bpm
    scaled by the same ratio; the report lists it under ``stretched`` and in each cue's
    ``stretch_ratio``. ``allow_stretch=False`` renders everything; ``force_regen`` (``True`` or a
    collection of cue ids) renders just those cues."""
    from . import assembly, critic
    from .cue_sheet import validate_cue_sheet
    import numpy as np

    t_start = time.time()
    cfg = cfg or GenConfig()
    out_wav = Path(out_wav).resolve()
    cache_dir = Path(cache_dir or out_wav.parent / "ace_cues").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    problems = validate_cue_sheet(cues)
    for p in problems:
        logger.warning("cue sheet: %s", p)

    t0 = time.time()
    self._pool = _WorkerPool(self, workers, cache_dir / "logs")
    self._pool.__enter__()
    try:
        return _compose_inner(self, cues, out_wav, n_candidates, cache_dir, cfg, workers, repaint_below, level_to_energy, final_fade_sec, problems, t_start, t0, ride_strength, risers, extra_seed_below, max_extra_rounds, min_density_corr,
                              allow_stretch=allow_stretch, max_stretch=max_stretch, force_regen=force_regen)
    finally:
        pool, self._pool = self._pool, None
        pool.__exit__(None, None, None)


def _plan_stretches(cues, n_candidates, cache_dir, cfg, registry, max_stretch, force_regen, method=None) -> Dict[str, dict]:
    """Cues that can reuse a stretched cached render instead of being generated: {cue id: {cue, wav, seed,
    rep, ratio, source}}. A cue qualifies when nothing is cached for its exact length, the registry holds a
    render of the same music within ``max_stretch``, and the stretched audio passes the critic."""
    from . import stretch as st

    out: Dict[str, dict] = {}
    if cfg.arrange and cfg.arrange_mode != "cover":
        return out  # the legacy chained-repaint mode has no stable candidate paths
    method = method or st.choose_method()
    for cue in cues:
        if force_regen is True or cue.id in set(force_regen or ()):
            continue
        if not _needs_generation(cue, n_candidates, cache_dir, cfg):
            continue
        found = registry.find(cue, cfg, max_stretch)
        if found is None:
            continue
        entry, ratio = found
        try:
            src = st.cue_from_dict(entry["cue"])
            eff = st.stretch_cue(src, cue, ratio)
            wav = st.stretch_file(cache_dir / entry["wav"], ratio, cache_dir, method)
            rep = _analyze_cached(eff, wav, cache_dir, eff.duration_sec)
        except Exception as e:  # a failed stretch is never fatal: the cue is generated instead
            logger.warning("cue %s: stretch from %s failed (%r), generating instead", cue.id, entry["wav"], e)
            continue
        if rep.rejected is not None:
            logger.warning("cue %s: stretched render rejected by the critic (%s), generating instead", cue.id, rep.rejected)
            continue
        logger.info("cue %s: reusing %s stretched x%.4f (%.1fs to %.1fs, %.2f to %.2f bpm)", cue.id, entry["wav"], ratio,
                    entry["duration_sec"], cue.duration_sec, eff.base_bpm, eff.bpm)
        out[cue.id] = {"cue": eff, "wav": wav, "seed": int(entry["seed"]), "rep": rep, "ratio": ratio,
                       "source_duration": float(entry["duration_sec"]), "method": method, "source": entry["wav"]}
    return out


def _compose_inner(self, cues, out_wav, n_candidates, cache_dir, cfg, workers, repaint_below, level_to_energy, final_fade_sec, problems, t_start, t0, ride_strength, risers, extra_seed_below=0.6, max_extra_rounds=2, min_density_corr=0.6,
                   allow_stretch=True, max_stretch=MAX_STRETCH, force_regen=()):
    from . import assembly, critic, shaper
    from .stretch import StretchRegistry
    import numpy as np

    registry = StretchRegistry(cache_dir)
    stretched = _plan_stretches(cues, n_candidates, cache_dir, cfg, registry, max_stretch, force_regen) if allow_stretch else {}
    table = _generate_many(self, [c for c in cues if c.id not in stretched], n_candidates, cache_dir, cfg, workers)
    gen_wall = time.time() - t0

    # critic (cached) and best-of-N; add seeds for a cue whose candidates are all rejected or weak
    chosen = {}
    for cue in cues:
        if cue.id in stretched:
            sx = stretched[cue.id]
            chosen[cue.id] = (sx["seed"], sx["wav"], sx["rep"], False, [{"seed": sx["seed"], "score": round(sx["rep"].score, 4), "rejected": None, "stretched_from": sx["source"]}])
            continue
        cands = table[cue.id]
        extra_round = 0
        while True:
            reps = [(seed, wav, _analyze_cached(cue, wav, cache_dir, cue.duration_sec)) for seed, wav in cands]
            ok = [r for r in reps if r[2].rejected is None]
            best = max(ok, key=lambda r: r[2].score) if ok else None
            good = best is not None and best[2].score >= extra_seed_below and (
                not cfg.arrange or best[2].metrics.get("density_corr", 1.0) >= min_density_corr)
            if good or extra_round >= max_extra_rounds:
                break
            extra_round += 1
            t1 = time.time()
            cands = _generate_many(self, [cue], n_candidates + 3 * extra_round, cache_dir, cfg, workers)[cue.id]
            gen_wall += time.time() - t1
        ok = [r for r in reps if r[2].rejected is None] or reps
        seed, wav, rep = max(ok, key=lambda r: r[2].score)
        repainted = False
        if rep.score < repaint_below and rep.rejected is None:
            t1 = time.time()
            seed, wav, rep, repainted = _repaint_attempts(self, cue, seed, wav, rep, cache_dir, cfg, workers)
            gen_wall += time.time() - t1
        chosen[cue.id] = (seed, wav, rep, repainted, [{"seed": s, "score": round(r.score, 4), "rejected": r.rejected} for s, _, r in reps])
        if rep.rejected is None:
            registry.register(cue, cfg, wav, seed)  # a genuine render: later plans within 3 percent may reuse it
    try:
        registry.save()
    except OSError as e:
        logger.warning("could not write the stretch registry: %r", e)

    # per-cue audio prep. A stretched cue is processed as the cue its audio realises (scaled bpm, bar grid and arc)
    items, results = [], []
    last = len(cues) - 1
    eff_cues = [stretched[c.id]["cue"] if c.id in stretched else c for c in cues]
    for i, cue in enumerate(eff_cues):
        seed, wav, rep, repainted, cand_info = chosen[cue.id]
        x = assembly.load_stereo_48k(wav)
        lead = int(round(cue.lead_sec * assembly.SR))
        need = lead + int(round(cue.duration_sec * assembly.SR))
        measured = float(rep.metrics.get("bpm_eff", cue.bpm))
        clarity = float(rep.metrics.get("pulse_clarity", 0.0))
        # only trust the tempo measurement (and so retime) when the pulse is clear
        x, factor = assembly.retime_to_bpm(x, measured, cue.bpm) if clarity >= MIN_RETIME_CLARITY else (x, 1.0)
        bpm_final = cue.bpm if factor != 1.0 or abs(measured - cue.bpm) < 0.3 else measured
        # align a beat to the cue start (pre-roll absorbs the shift)
        body = critic.to_mono_analysis(x[lead:], assembly.SR)
        tr = critic.tempo_report(body, cue.bpm, beats_per_bar=cue.timesignature)
        beat = 60.0 / bpm_final
        ph = tr["beat_phase_sec"]
        shift = ph if ph < beat / 2 else ph - beat  # seconds the grid sits after the cue start
        sn = int(round(shift * assembly.SR)) if clarity >= MIN_RETIME_CLARITY else 0
        if sn > 0:
            x = x[sn:]
        elif sn < 0:
            x = np.pad(x, ((-sn, 0), (0, 0)))
        end_shift = 0.0
        if i == last:
            x, end_shift, _ = assembly.end_align(x[:], need) if cue.ending == "cadence" else (x[:need], 0.0, 1.0)
        ride = {}
        if ride_strength > 0:
            x, ride = shaper.ride_to_arc(x, cue, ride_strength)
        gain = 0.0
        if level_to_energy:
            peak_e = max(p.energy for p in cue.arc)
            gain = float(np.clip(assembly.target_level_db(peak_e) + cue.level_bias_db - assembly.reference_db(x[lead:need], cue), -14.0, 14.0))
        items.append(assembly.CueAudio(cue, x, gain))
        results.append(CueResult(
            id=cue.id, section_ids=list(cue.section_ids), start_sec=cue.start_sec, duration_sec=cue.duration_sec,
            bpm_requested=cue.bpm, bpm_measured=round(measured, 2), retime_factor=round(factor, 5),
            beat_period_sec=round(60.0 / bpm_final, 5), beat_origin_sec=round(cue.start_sec, 4), bar_sec=round(cue.bar_sec, 4),
            seed=seed, repainted=repainted, score=round(rep.score, 4), terms={k: round(v, 4) for k, v in rep.terms.items()},
            rejected=rep.rejected, candidates=cand_info, wav=str(wav), gain_db=round(gain, 2), ride=ride,
            stretch_ratio=round(cue.stretch_ratio, 6), bpm_base=cue.base_bpm,
            stretch_source_duration_sec=stretched[cue.id]["source_duration"] if cue.id in stretched else None,
            stretch_method=stretched[cue.id]["method"] if cue.id in stretched else None,
        ))
    info = assembly.assemble(items, out_wav, final_fade_sec=final_fade_sec, risers=risers)
    res = ScoreResult(
        path=out_wav, total_sec=info.total_sec, cues=results, boundaries=info.boundaries, hit_times=info.hit_times,
        end_shift_sec=end_shift, wall_sec=round(time.time() - t_start, 1), generation_wall_sec=round(gen_wall, 1),
        plan_problems=problems,
    )
    out_wav.with_suffix(".score.json").write_text(json.dumps(res.to_dict(), indent=1))
    return res


# bind as methods so callers use ``AceStepMusicGenerator(root).generate_cue_candidates(cue)``
AceStepMusicGenerator.run_jobs = _run_jobs
AceStepMusicGenerator.generate_cue_candidates = _generate_cue_candidates
AceStepMusicGenerator.compose_score_from_cue_sheet = _compose_score_from_cue_sheet


def _default_root() -> Path:
    return Path(__file__).resolve().parents[2]


def generate_cue_candidates(cue, n: int = 3, cache_dir: Optional[Path] = None, workspace_root: Optional[Path] = None, **kw):
    """Module-level convenience: ``[(seed, wav)]`` for ``n`` seeds of ``cue``."""
    return AceStepMusicGenerator(workspace_root or _default_root()).generate_cue_candidates(cue, n, cache_dir, **kw)


def compose_score_from_cue_sheet(cues, out_wav: Path, workspace_root: Optional[Path] = None, **kw) -> "ScoreResult":
    """Module-level convenience for the integrator. See ``_compose_score_from_cue_sheet``."""
    return AceStepMusicGenerator(workspace_root or _default_root()).compose_score_from_cue_sheet(cues, out_wav, **kw)
