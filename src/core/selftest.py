"""``movie-maker selftest`` (R4): a small end-to-end project that renders start to finish and runs the film QA.

The project is generated (``src.core.selftest_project``): ten assets in two places, a portrait photo stored sideways, a
portrait iPhone-style clip, a voice sample, a score. It is rendered by the real ``movie-maker render`` command in a
subprocess whose every folder is in a scratch directory, with these stand-ins and guards installed first:

* F5-TTS, Whisper and ACE-Step are never run: their entry points raise, so the narration takes the explicit
  ``--allow-fallback say_voice`` path (the macOS ``say`` voice) and the score is the given WAV;
* every IP connection attempt (map tiles, routing, the captioner) is refused and counted, so a render that needs the
  network fails the selftest instead of passing on a good day. The maps read a drawn basemap from the cache.

After the render a second process asks for ``render --resume`` of the finished run (every stage must be reused) and a
third builds the review database and the captions. The checks then read the artefacts. ``run_selftest`` returns every
check with a PASS or FAIL and a plain detail; ``tests/test_e2e.py`` asserts them and the CLI prints them.

Each worker process is a fresh interpreter, because ``src.core.config`` reads its folders from the environment at import.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]

# render stages that a resume reuses ("prepare" always re-runs: it is the scan and curation, cheap and not cached)
REUSABLE_STAGES = ["plan", "score", "snap", "picture", "audio", "encode", "film_qa", "delivery"]
EXPECTED_QA_CHECKS = ["sideways frames", "repeated moments", "frozen frames", "black frames", "clicks", "dialogue over narration",
                      "section loudness", "narration level", "title safe areas", "timeline match"]
# the render worker's limit: generous because the selftest shares the machine (it took 9 to 11 minutes at load average 200,
# about 100 s idle); MOVIE_MAKER_SELFTEST_TIMEOUT overrides it
WORKER_TIMEOUT_SEC = int(os.environ.get("MOVIE_MAKER_SELFTEST_TIMEOUT", "1800"))


class SelfTestUnavailable(RuntimeError):
    """This machine cannot run the selftest (not macOS, no `say` voice, no HEIC encoder). Not a failure of the project."""


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""


@dataclass
class SelfTestResult:
    checks: List[Check] = field(default_factory=list)
    seconds: float = 0.0
    timings: Dict[str, float] = field(default_factory=dict)
    workdir: Optional[Path] = None      # set only when the scratch folder was kept

    @property
    def failed(self) -> List[Check]:
        return [c for c in self.checks if not c.ok]

    @property
    def passed(self) -> bool:
        return bool(self.checks) and not self.failed

    def get(self, name: str) -> Check:
        return next(c for c in self.checks if c.name == name)

    def as_dict(self) -> dict:
        return {"passed": self.passed, "seconds": round(self.seconds, 1), "timings": {k: round(v, 1) for k, v in self.timings.items()},
                "checks": [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in self.checks]}


# ------------------------------------------------------------------------------------------------ preflight

def preflight() -> None:
    """Raise ``SelfTestUnavailable`` unless the stand-ins the generated project needs exist on this machine."""
    if sys.platform != "darwin":
        raise SelfTestUnavailable("the selftest needs macOS (Vision for the film QA, `say` for the narration fallback)")
    for tool in ("ffmpeg", "ffprobe", "say"):
        if shutil.which(tool) is None:
            raise SelfTestUnavailable(f"{tool} is not on PATH")
    voices = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    if not re.search(r"^Daniel\b", voices, re.M):
        raise SelfTestUnavailable("the macOS voice Daniel is not installed (System Settings > Accessibility > Spoken Content)")
    try:
        import io

        import pillow_heif
        from PIL import Image
        pillow_heif.register_heif_opener()
        Image.new("RGB", (16, 16)).save(io.BytesIO(), format="HEIF")
    except Exception as e:  # noqa: BLE001
        raise SelfTestUnavailable(f"pillow-heif cannot write HEIC files here: {e}") from e


# ------------------------------------------------------------------------------------------------ the worker process

def _install_guards(out: Path) -> None:
    """Make every model and network entry point raise, and record each attempt in ``out`` when the process ends."""
    import socket

    hits: Dict[str, list] = {"network": [], "f5": [], "asr": [], "ace": []}

    def refuse(kind: str, what: str):
        def f(*a, **k):
            hits[kind].append(what)
            raise RuntimeError(f"selftest: {what} is not run in the self test")
        return f

    from src.voice.synthesizer import VoiceSynthesizer
    for name in ("_synthesize_f5_tts", "_ref_audio", "_load_f5_model"):
        setattr(VoiceSynthesizer, name, refuse("f5", f"F5-TTS ({name})"))
    import src.audio.transcribe as T
    T.transcribe = refuse("asr", "Whisper")
    import src.music.ace_generator as A
    A.compose_score_from_cue_sheet = refuse("ace", "ACE-Step (cue sheet)")
    A.AceStepMusicGenerator = refuse("ace", "ACE-Step")

    real_connect = socket.socket.connect

    def connect(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            hits["network"].append(str(address))
            raise OSError(f"selftest: no network access in the self test ({address})")
        return real_connect(self, address)
    socket.socket.connect = connect

    def save() -> None:
        from src.core import config
        cfg = {k: str(getattr(config, k)) for k in ("MEDIA_DIR", "VOICE_SAMPLE_DIR", "MUSIC_DIR", "OUTPUT_DIR", "CACHE_DIR", "RUNS_DIR", "LOCK_DIR")}
        out.write_text(json.dumps({**hits, "config": cfg}, indent=1))
    atexit.register(save)


def _worker(phase: str, root: Path, extra: List[str]) -> int:
    """One phase of the selftest in this process: ``render`` (also used with ``--resume``) or ``post``."""
    from src.core.selftest_project import PROJECT_ID, SCORE_FILE
    _install_guards(root / f"guards_{'resume' if '--resume' in extra else phase}.json")
    project, media, score = root / "project", root / "media", root / "music" / SCORE_FILE
    if phase == "render":
        from src.cli import app
        args = ["render", "--project", str(project), "--media-dir", str(media), "--score-wav", str(score),
                "--allow-fallback", "say_voice", *extra]
        try:
            app(args, prog_name="movie-maker")
        except SystemExit as e:
            return int(e.code or 0)
        return 0
    if phase == "post":
        from src.core.manifest import ProjectManifest
        from src.editorial.build import _narration_key, build_project
        from src.render import captions as C

        manifest = ProjectManifest.load(project)
        out = root / "out"
        master = out / f"{PROJECT_ID}.mp4"
        sb = json.loads(master.with_suffix(".storyboard.json").read_text())
        rep = build_project(project, asr=False, say=lambda m: None)
        keys = []
        for ch in sb["chapters"]:
            vo = ch.get("voiceover") or {}
            _, key = _narration_key(vo.get("script_text") or "", manifest)
            keys.append({"chapter": ch["chapter_id"], "audio": Path(vo.get("audio_file_path") or "").name, "key": key})
        res = C.build_for_master(master, manifest)
        srt, vtt = C.write_sidecars(master, res.cues)
        (root / "post.json").write_text(json.dumps({
            "editorial": {"warnings": list(rep.warnings), "sentences": rep.sentences, "keys": keys},
            "captions": {"cues": len(res.cues), "texts": [c.text for c in res.cues], "stats": res.stats, "notes": list(res.notes), "problems": list(res.problems),
                         "srt_bytes": srt.stat().st_size, "vtt_bytes": vtt.stat().st_size},
        }, indent=1, default=str))
        return 0
    raise SystemExit(f"unknown phase {phase}")


# ------------------------------------------------------------------------------------------------ the parent

def _run_worker(root: Path, env: Dict[str, str], phase: str, extra: List[str], log: Path) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "src.core.selftest", "worker", phase, str(root), *extra]
    with open(log, "w") as fh:
        return subprocess.run(cmd, cwd=REPO_ROOT, env={**os.environ, **env, "PYTHONUNBUFFERED": "1", "NO_COLOR": "1", "COLUMNS": "200"},
                              stdout=fh, stderr=subprocess.STDOUT, timeout=WORKER_TIMEOUT_SEC)


def _read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def _ffprobe(path: Path, *args: str) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-of", "json", *args, str(path)], capture_output=True, text=True)
    try:
        return json.loads(r.stdout or "{}")
    except ValueError:
        return {}


def _frame(master: Path, t: float, w: int = 960, h: int = 540):
    import numpy as np
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(master), "-frames:v", "1", "-vf", f"scale={w}:{h}",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
    return np.frombuffer(r.stdout, np.uint8).reshape(h, w, 3) if len(r.stdout) == w * h * 3 else None


def _sha(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def run_selftest(workdir: Optional[Path] = None, keep: bool = False, say: Callable[[str], None] = lambda m: None) -> SelfTestResult:
    """Generate the project, render it, resume it, check everything. The scratch folder (several GB of ProRes
    intermediates) is deleted at the end unless ``keep`` or an explicit ``workdir`` is given."""
    preflight()
    t_start = time.time()
    result = SelfTestResult()
    explicit = workdir is not None
    root = Path(workdir) if explicit else Path(tempfile.mkdtemp(prefix="movie-maker-selftest-"))
    root.mkdir(parents=True, exist_ok=True)
    try:
        t = time.time()
        from src.core.selftest_project import build_project
        project = build_project(root, say)
        result.timings["generate"] = time.time() - t

        t = time.time()
        say("render: movie-maker render (checkpointed, ProRes groups, film QA, delivery)")
        first = _run_worker(root, project.env(), "render", [], root / "render.log")
        result.timings["render"] = time.time() - t
        render_json = _read_json(project.out_dir / "selftest_island.render.json")
        if render_json:
            shutil.copy(project.out_dir / "selftest_island.render.json", root / "render.first.json")   # the resume rewrites it

        resume = None
        master_before = ""
        if first.returncode == 0 and render_json.get("run_id"):
            t = time.time()
            say("resume: movie-maker render --resume <finished run>")
            master_before = _sha(project.master) if project.master.exists() else ""
            resume = _run_worker(root, project.env(), "render", ["--resume", render_json["run_id"]], root / "resume.log")
            result.timings["resume"] = time.time() - t
        t = time.time()
        post = None
        if project.master.exists():
            say("post: review database and captions")
            post = _run_worker(root, project.env(), "post", [], root / "post.log")
        result.timings["post"] = time.time() - t

        t = time.time()
        from src.core import selftest_checks as K
        try:
            result.checks = K.evaluate(project, root, first, resume, post, master_before)
        except Exception as e:  # noqa: BLE001  the report must say the checks could not run, not vanish
            result.checks = [Check("the checks themselves", False, f"{type(e).__name__}: {e}")]
        result.timings["checks"] = time.time() - t
    finally:
        result.seconds = time.time() - t_start
        if explicit or keep:
            result.workdir = root
        else:
            shutil.rmtree(root, ignore_errors=True)
    return result


def main(argv: List[str]) -> int:
    if len(argv) >= 3 and argv[0] == "worker":
        return _worker(argv[1], Path(argv[2]), argv[3:])
    print("usage: python -m src.core.selftest worker <render|post> <root> [render options]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
