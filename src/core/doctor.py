"""``movie-maker doctor``: static checks that the machine can run the pipeline.

Every check is a small function returning a ``CheckResult`` (PASS, WARN or FAIL, a one-line detail and a fix hint).
Nothing here loads a model or starts a server: the checks look at files, run ``--version``-style commands and import
Python packages in a subprocess with a short timeout. ``run_checks()`` runs them all and returns a ``DoctorReport``
with the exit code, so the CLI, a future ``iterate`` command and the review page can all call it.
"""

from __future__ import annotations

import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from src.core import config

GIB = 1024 ** 3

# ------------------------------------------------------------------ thresholds

DISK_WARN_GIB = 100.0   # free space on the volume holding data/
DISK_FAIL_GIB = 30.0
MEMORY_WARN_GIB = 25.0  # ACE-Step needs about 23 GB; free + inactive pages should cover it

# ---------------------------------------------------------------- ffmpeg needs

# Filters the code actually puts in ffmpeg graphs (-vf, -af, -filter_complex, lavfi sources).
# Derived by grepping src/ and scripts/ for graph strings: render/color.py (scale, format, lut3d, setparams, vignette,
# noise), render/transitions.py (tpad, trim, setpts, settb, fps, setsar, concat, xfade, fade), render/titles.py and
# render/assembler.py (overlay, fade, color), render/joins.py (blend, for the HDR master's finishing), render/framing.py (split, crop, gblur, lutyuv), render/orientation.py
# (transpose, hflip, vflip), ingest/tonemap.py (tonemap, pad), curate/ and editorial/export.py (eq), voice/synthesizer.py
# (highpass, afftdn, silenceremove, areverse, loudnorm, anullsrc), music/ (atempo, afade), audio/master.py and
# scripts/validate_master.py (ebur128, volumedetect, blackdetect, silencedetect, tile), qa/visual.py (freezedetect, blackdetect, and split with format for the frame pair the colour checks read).
# core/selftest_project.py (aevalsrc, the generated audio tracks), render/correction.py (lut1d shaper, colorchannelmixer for a
# manual saturation grade).
# This ffmpeg build has no zscale, libplacebo, drawtext or subtitles and the code is written around that, so they
# are NOT required (see FFMPEG_NOT_USED). tests/test_doctor.py greps the source and fails when a filter appears in a
# graph without being listed here, so this list cannot drift silently.
REQUIRED_FFMPEG_FILTERS: Tuple[str, ...] = (
    "aevalsrc", "afade", "afftdn", "anullsrc", "areverse", "atempo", "blackdetect", "blend", "color", "colorchannelmixer", "concat", "crop", "ebur128", "eq",
    "fade", "format", "fps", "freezedetect", "gblur", "hflip", "highpass", "loudnorm", "lut1d", "lut3d", "lutyuv", "noise", "overlay", "pad",
    "scale", "setparams", "setpts", "setsar", "settb", "silencedetect", "silenceremove", "split", "tile", "tonemap",
    "tpad", "transpose", "trim", "vflip", "vignette", "volumedetect", "xfade",
)

# Encoders named after -c:v / -c:a in the code (qtrle for the alpha overlay track, pcm_f32le for tempo-shifted music,
# prores_ks for the software ProRes render intermediates, see src/render/intermediate.py).
REQUIRED_FFMPEG_ENCODERS: Tuple[str, ...] = ("aac", "libx264", "pcm_f32le", "prores_ks", "qtrle")

# Used when present, with a fallback when absent: the hardware ProRes engine of Apple silicon (prores_ks is the fallback).
OPTIONAL_FFMPEG_ENCODERS: Tuple[str, ...] = ("prores_videotoolbox",)

# Encoders the delivery presets pick from a table (src/render/delivery.py), so the drift test does not see them. A missing one
# only blocks that preset, so it is a WARN: libx265 for family-preview, and for the HDR master and the appletv-hdr preset (render/hdr.py).
DELIVERY_FFMPEG_ENCODERS: Tuple[str, ...] = ("libx265",)

# Hardware decode used by curate/ (dedupe and motion_kind retry without it, so a missing one only slows analysis).
OPTIONAL_FFMPEG_HWACCELS: Tuple[str, ...] = ("videotoolbox",)

# Filters this build lacks on purpose. The code must not use them.
FFMPEG_NOT_USED: Tuple[str, ...] = ("zscale", "libplacebo", "drawtext", "subtitles")

# Where the code looks for the F5-TTS weights (src/voice/synthesizer.py, _load_f5_model) and the vocoder it fetches.
F5_CHECKPOINT_GLOB = "~/.cache/huggingface/hub/models--SWivid--F5-TTS/**/model_1250000.safetensors"
F5_VOCODER_GLOB = "~/.cache/huggingface/hub/models--charactr--vocos-mel-24khz/snapshots/*/*"

# Python packages the render and curate stages import (module name -> pip name for the hint).
RENDER_PACKAGES: Tuple[Tuple[str, str], ...] = (
    ("numpy", "numpy"), ("scipy", "scipy"), ("yaml", "pyyaml"), ("pydantic", "pydantic"),
    ("soundfile", "soundfile"), ("PIL", "pillow"), ("pillow_heif", "pillow-heif"),
    ("objc", "pyobjc-core"), ("Foundation", "pyobjc-framework-Cocoa"), ("Quartz", "pyobjc-framework-quartz"),
    ("Vision", "pyobjc-framework-vision"),
)


# --------------------------------------------------------------------- results

class Status(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass
class CheckResult:
    name: str
    status: Status
    detail: str = ""
    hint: str = ""   # how to fix it; empty on PASS

    def as_dict(self) -> dict:
        return {"name": self.name, "status": self.status.value, "detail": self.detail, "hint": self.hint}


@dataclass
class DoctorReport:
    results: List[CheckResult] = field(default_factory=list)

    @property
    def counts(self) -> Dict[str, int]:
        return {s.value: sum(1 for r in self.results if r.status is s) for s in Status}

    @property
    def exit_code(self) -> int:
        """1 when any check FAILs, else 0 (WARN does not fail the run)."""
        return 1 if any(r.status is Status.FAIL for r in self.results) else 0

    def as_dict(self) -> dict:
        return {"ok": self.exit_code == 0, "counts": self.counts, "checks": [r.as_dict() for r in self.results]}


def _ok(name: str, detail: str = "") -> CheckResult:
    return CheckResult(name, Status.PASS, detail)


def _warn(name: str, detail: str, hint: str) -> CheckResult:
    return CheckResult(name, Status.WARN, detail, hint)


def _fail(name: str, detail: str, hint: str) -> CheckResult:
    return CheckResult(name, Status.FAIL, detail, hint)


# --------------------------------------------------------------------- helpers

def _run(cmd: Sequence[str], timeout: float = 20.0, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout, **kw)


def _short(items: Iterable[str], limit: int = 8) -> str:
    items = list(items)
    return ", ".join(items[:limit]) + (f" (+{len(items) - limit} more)" if len(items) > limit else "")


def _ffmpeg_path() -> str:
    """The ffmpeg the render uses: src/render/transitions.py prefers /opt/homebrew/bin/ffmpeg over PATH."""
    from src.render.transitions import FFMPEG
    return FFMPEG


def _ffprobe_path() -> str:
    from src.render.transitions import FFPROBE
    return FFPROBE


def parse_filter_names(text: str) -> set:
    """Filter names from ``ffmpeg -filters`` output (a header, then ``<flags> <name> <io> <description>`` lines)."""
    return set(re.findall(r"^\s*[A-Z.]{2,3}\s+([a-z0-9_]+)\s+\S+->\S+\s", text, re.M))


def parse_encoder_names(text: str) -> set:
    """Encoder names from ``ffmpeg -encoders`` output."""
    return set(re.findall(r"^\s*[VAS][.FSXBD]{5}\s+(\S+)\s", text, re.M))


# --------------------------------------------------------------------- ffmpeg

def check_ffmpeg_version() -> CheckResult:
    name = "ffmpeg binary"
    try:
        exe = _ffmpeg_path()
        r = _run([exe, "-version"])
    except FileNotFoundError:
        return _fail(name, "ffmpeg not found", "brew install ffmpeg")
    except Exception as e:  # noqa: BLE001
        return _fail(name, f"ffmpeg did not run: {e}", "brew reinstall ffmpeg")
    if r.returncode != 0:
        return _fail(name, f"{exe} -version exited {r.returncode}", "brew reinstall ffmpeg")
    first = (r.stdout.splitlines() or ["?"])[0]
    version = first.split()[2] if len(first.split()) > 2 else first
    resolved = shutil.which("ffmpeg")
    detail = f"{exe} {version}"
    if resolved and Path(resolved).resolve() != Path(exe).resolve():
        return _warn(name, f"{detail}; PATH has {resolved}",
                     "most stages call plain 'ffmpeg' from PATH while transitions use the Homebrew build; put /opt/homebrew/bin first on PATH")
    return _ok(name, detail)


def check_ffmpeg_filters() -> CheckResult:
    name = "ffmpeg filters"
    try:
        r = _run([_ffmpeg_path(), "-hide_banner", "-filters"])
    except Exception as e:  # noqa: BLE001
        return _fail(name, f"could not list filters: {e}", "brew install ffmpeg")
    have = parse_filter_names(r.stdout)
    missing = [f for f in REQUIRED_FFMPEG_FILTERS if f not in have]
    if missing:
        return _fail(name, f"missing {_short(missing)}", "install a full ffmpeg build: brew install ffmpeg")
    # xfade transition names the code asks for (src/render/transitions.py _XFADE)
    try:
        from src.render.transitions import _XFADE
        h = _run([_ffmpeg_path(), "-hide_banner", "-h", "filter=xfade"])
        absent = [t for t in sorted(set(_XFADE.values())) if not re.search(rf"\b{re.escape(t)}\b", h.stdout)]
        if absent:
            return _fail(name, f"xfade lacks transitions {_short(absent)}", "upgrade ffmpeg: brew upgrade ffmpeg")
    except Exception:  # noqa: BLE001 - the transition list is a refinement, the filter list is the check
        pass
    return _ok(name, f"{len(REQUIRED_FFMPEG_FILTERS)} required filters present")


def check_ffmpeg_encoders() -> CheckResult:
    name = "ffmpeg encoders"
    try:
        r = _run([_ffmpeg_path(), "-hide_banner", "-encoders"])
    except Exception as e:  # noqa: BLE001
        return _fail(name, f"could not list encoders: {e}", "brew install ffmpeg")
    have = parse_encoder_names(r.stdout)
    missing = [e for e in REQUIRED_FFMPEG_ENCODERS if e not in have]
    if missing:
        return _fail(name, f"missing {_short(missing)}", "install ffmpeg with x264: brew install ffmpeg")
    no_delivery = [e for e in DELIVERY_FFMPEG_ENCODERS if e not in have]
    if no_delivery:
        return _warn(name, f"required encoders present; delivery encoder {_short(no_delivery)} missing",
                     "the family-preview preset needs libx265: brew install ffmpeg")
    try:
        hw = _run([_ffmpeg_path(), "-hide_banner", "-hwaccels"]).stdout
    except Exception:  # noqa: BLE001
        hw = ""
    no_enc = [e for e in OPTIONAL_FFMPEG_ENCODERS if e not in have]
    if no_enc:
        return _warn(name, f"required encoders present; optional {_short(no_enc)} missing",
                     "render intermediates fall back to the software ProRes encoder (prores_ks), which is slower")
    no_hw = [h for h in OPTIONAL_FFMPEG_HWACCELS if h not in hw]
    if no_hw:
        return _warn(name, f"encoders present; hwaccel {_short(no_hw)} missing", "decoding for curation falls back to software and is slower")
    return _ok(name, ", ".join(REQUIRED_FFMPEG_ENCODERS) + "; hwaccel " + ", ".join(OPTIONAL_FFMPEG_HWACCELS))


def check_ffprobe() -> CheckResult:
    name = "ffprobe"
    try:
        exe = _ffprobe_path()
        r = _run([exe, "-version"])
    except FileNotFoundError:
        return _fail(name, "ffprobe not found", "brew install ffmpeg (ships ffprobe)")
    except Exception as e:  # noqa: BLE001
        return _fail(name, f"ffprobe did not run: {e}", "brew reinstall ffmpeg")
    if r.returncode != 0:
        return _fail(name, f"{exe} -version exited {r.returncode}", "brew reinstall ffmpeg")
    return _ok(name, f"{exe} {(r.stdout.split() + ['', '', '?'])[2]}")


# ---------------------------------------------------------------------- models

def check_f5_tts() -> CheckResult:
    name = "F5-TTS"
    problems = []
    if importlib.util.find_spec("f5_tts") is None:
        problems.append("python package f5_tts not installed")
    if not glob.glob(os.path.expanduser(F5_CHECKPOINT_GLOB), recursive=True):
        problems.append("checkpoint model_1250000.safetensors not in the Hugging Face cache")
    if not glob.glob(os.path.expanduser(F5_VOCODER_GLOB)):
        problems.append("vocos-mel-24khz vocoder not in the Hugging Face cache")
    if problems:
        return _fail(name, "; ".join(problems),
                     "uv pip install f5-tts, then download SWivid/F5-TTS and charactr/vocos-mel-24khz once (hf download)")
    return _ok(name, "package, checkpoint and vocoder present")


def ace_paths(root: Optional[Path] = None) -> Dict[str, Path]:
    """The ACE-Step layout src/music/ace_generator.py expects under the workspace."""
    ace_dir = Path(root if root is not None else config.WORKSPACE_ROOT) / "external" / "ACE-Step-1.5"
    return {"dir": ace_dir, "python": ace_dir / ".venv" / "bin" / "python", "turbo": ace_dir / "checkpoints" / "acestep-v15-turbo"}


def check_ace_step() -> CheckResult:
    name = "ACE-Step"
    p = ace_paths()
    if not p["dir"].is_dir():
        return _fail(name, f"{p['dir']} missing", "clone ACE-Step-1.5 into external/ and run its setup (own .venv)")
    if not p["python"].exists():
        return _fail(name, f"{p['python']} missing", f"create its environment: cd {p['dir']} && uv sync")
    if not (p["turbo"].is_dir() and any(p["turbo"].glob("*.safetensors"))):
        return _fail(name, f"no weights in {p['turbo']}", "download the acestep-v15-turbo checkpoint into checkpoints/")
    try:
        r = _run([str(p["python"]), "--version"], timeout=10)
    except Exception as e:  # noqa: BLE001
        return _fail(name, f"its python does not run: {e}", f"rebuild the environment: cd {p['dir']} && uv sync")
    if r.returncode != 0:
        return _fail(name, f"its python exited {r.returncode}", f"rebuild the environment: cd {p['dir']} && uv sync")
    return _ok(name, f"{(r.stdout or r.stderr).strip()}, turbo weights present")


def check_mlx_whisper() -> CheckResult:
    name = "mlx-whisper"
    try:
        r = _run([sys.executable, "-c", "import mlx_whisper"], timeout=60)
    except subprocess.TimeoutExpired:
        return _fail(name, "import timed out after 60 s", "reinstall: uv pip install --reinstall mlx-whisper")
    if r.returncode != 0:
        tail = (r.stderr.strip().splitlines() or ["import failed"])[-1]
        return _fail(name, tail, "uv pip install mlx-whisper")
    try:
        from src.audio.transcribe import DEFAULT_MODEL, _model_ref
        ref = _model_ref(DEFAULT_MODEL)
        if not os.path.isdir(ref):
            return _warn(name, f"imports; model {DEFAULT_MODEL} not cached (first use would download it)",
                         f"hf download {DEFAULT_MODEL}")
    except Exception:  # noqa: BLE001
        pass
    return _ok(name, "imports; model cached")


def check_captioner() -> CheckResult:
    name = "caption model"
    from src.curate import captions as CAP
    try:
        CAP.service()
    except CAP.CaptionerError as e:
        return _warn(name, f"only captioning needs it: {e}", "docs/CLI.md, section 0b")
    return _ok(name, f"{CAP.DEFAULT_MODEL} at {CAP.SERVICE}")


def check_espeak() -> CheckResult:
    name = "espeak-ng"
    exe = shutil.which("espeak-ng")
    if not exe:
        return _warn(name, "not found; the pronunciation engine cannot derive IPA offline", "brew install espeak-ng")
    return _ok(name, exe)


# -------------------------------------------------------------- fonts and data

def check_fonts() -> CheckResult:
    name = "fonts"
    try:
        from src.render import typography as ty
    except Exception as e:  # noqa: BLE001
        return _fail(name, f"typography module did not import: {e}", "run the package imports check first")
    specs = [(k, v) for k, v in vars(ty).items() if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], Path)]
    missing, broken = [], []
    for key, (path, index) in specs:
        if not path.exists():
            missing.append(path.name)
            continue
        try:
            from PIL import ImageFont
            ImageFont.truetype(str(path), 12, index=index)
        except Exception:  # noqa: BLE001
            broken.append(f"{path.name}[{index}]")
    if missing or broken:
        bits = ([f"missing {_short(sorted(set(missing)))}"] if missing else []) + ([f"unreadable {_short(broken)}"] if broken else [])
        return _fail(name, "; ".join(bits), "Didot and Gill Sans ship with macOS in /System/Library/Fonts/Supplemental; repair the system fonts")
    return _ok(name, _short(sorted({p.name for _, (p, _) in specs})))


def check_voice_sample() -> CheckResult:
    name = "voice sample"
    d = Path(config.VOICE_SAMPLE_DIR)
    files = sorted(p for p in d.glob("*") if p.suffix.lower() in config.AUDIO_EXTENSIONS) if d.is_dir() else []
    if not files:
        return _fail(name, f"no audio file in {d}", "put a clean 10 to 30 s recording of the narrator in data/inputs/voice_sample/")
    return _ok(name, f"{len(files)} audio file(s) in {d}")


def check_media_dir() -> CheckResult:
    name = "media folder"
    d = Path(config.MEDIA_DIR)
    if not d.is_dir():
        return _fail(name, f"{d} missing", "put the photos and videos in data/inputs/media/ (or set MEDIA_DIR)")
    exts = config.PHOTO_EXTENSIONS | config.VIDEO_EXTENSIONS
    n = sum(1 for p in d.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    if n == 0:
        return _fail(name, f"{d} has no photos or videos", "put the photos and videos in data/inputs/media/")
    return _ok(name, f"{n} photos and videos in {d}")


# ----------------------------------------------------------------- disk and RAM

def evaluate_disk(free_gib: float) -> Status:
    """FAIL under DISK_FAIL_GIB free, WARN under DISK_WARN_GIB, else PASS."""
    if free_gib < DISK_FAIL_GIB:
        return Status.FAIL
    if free_gib < DISK_WARN_GIB:
        return Status.WARN
    return Status.PASS


def _existing_ancestor(p: Path) -> Path:
    p = Path(p)
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def check_disk_space() -> CheckResult:
    name = "disk space"
    data = config.WORKSPACE_ROOT / "data"
    free = shutil.disk_usage(_existing_ancestor(data)).free / GIB
    status = evaluate_disk(free)
    detail = f"{free:.0f} GiB free on the volume holding {data}"
    if status is Status.PASS:
        return _ok(name, detail)
    hint = f"free space (clear data/cache or old renders in data/outputs); the default 4K render with an HDR master holds about 60 GiB at its peak (lean cache), a 1080p one about 35 GiB; `render` checks before it starts"
    return CheckResult(name, status, f"{detail} (warn under {DISK_WARN_GIB:.0f}, fail under {DISK_FAIL_GIB:.0f})", hint)


def dir_size_kib(path: Path, timeout: float = 120.0) -> Optional[int]:
    """``du -sk`` of ``path`` in KiB, None when it does not exist or du fails."""
    if not Path(path).exists():
        return None
    try:
        r = _run(["du", "-sk", str(path)], timeout=timeout)
        return int(r.stdout.split()[0]) if r.returncode == 0 and r.stdout.split() else None
    except Exception:  # noqa: BLE001
        return None


def _fmt_kib(kib: Optional[int]) -> str:
    return "absent" if kib is None else f"{kib * 1024 / GIB:.1f} GiB"


def check_data_sizes() -> CheckResult:
    return _ok("data sizes", f"cache {_fmt_kib(dir_size_kib(config.CACHE_DIR))} ({config.CACHE_DIR}); outputs {_fmt_kib(dir_size_kib(config.OUTPUT_DIR))} ({config.OUTPUT_DIR})")


def parse_vm_stat(text: str) -> int:
    """Bytes the system can hand out now: free + inactive + speculative pages from ``vm_stat`` output."""
    m = re.search(r"page size of (\d+) bytes", text)
    page = int(m.group(1)) if m else 16384
    pages = 0
    for label in ("Pages free", "Pages inactive", "Pages speculative"):
        mm = re.search(rf"^{label}:\s+(\d+)\.", text, re.M)
        pages += int(mm.group(1)) if mm else 0
    return pages * page


def evaluate_memory(avail_gib: float) -> Status:
    return Status.WARN if avail_gib < MEMORY_WARN_GIB else Status.PASS


def check_memory() -> CheckResult:
    name = "free memory"
    try:
        avail = parse_vm_stat(_run(["vm_stat"]).stdout) / GIB
        total = int(_run(["sysctl", "-n", "hw.memsize"]).stdout.strip()) / GIB
    except Exception as e:  # noqa: BLE001
        return _warn(name, f"could not read memory statistics: {e}", "check Activity Monitor before starting ACE-Step")
    detail = f"{avail:.1f} GiB free + inactive of {total:.0f} GiB"
    if evaluate_memory(avail) is Status.PASS:
        return _ok(name, detail)
    return _warn(name, f"{detail} (warn under {MEMORY_WARN_GIB:.0f})", "quit large apps, and never run two ACE-Step servers (about 23 GB each)")


# --------------------------------------------------------------- python imports

_IMPORT_PROBE = textwrap.dedent("""
    import importlib, json, sys
    bad = {}
    for mod in json.loads(sys.argv[1]):
        try:
            importlib.import_module(mod)
        except Exception as e:
            bad[mod] = f"{type(e).__name__}: {e}"[:160]
    if "pillow_heif" not in bad and "PIL" not in bad:
        try:
            import pillow_heif
            from PIL import Image
            pillow_heif.register_heif_opener()
            if ".heic" not in Image.registered_extensions():
                bad["PIL HEIF plugin"] = "pillow_heif registered no .heic opener"
        except Exception as e:
            bad["PIL HEIF plugin"] = f"{type(e).__name__}: {e}"[:160]
    print(json.dumps(bad))
""")


def check_python_packages() -> CheckResult:
    name = "python packages"
    mods = [m for m, _ in RENDER_PACKAGES]
    try:
        r = _run([sys.executable, "-c", _IMPORT_PROBE, json.dumps(mods)], timeout=90)
        bad = json.loads(r.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return _fail(name, "imports timed out after 90 s", "reinstall the environment: uv sync")
    except Exception as e:  # noqa: BLE001
        return _fail(name, f"import probe failed: {e}", "reinstall the environment: uv sync")
    if bad:
        pip = dict(RENDER_PACKAGES)
        return _fail(name, "; ".join(f"{k}: {v}" for k, v in bad.items()),
                     "uv sync, or uv pip install " + " ".join(sorted({pip[k] for k in bad if k in pip})))
    return _ok(name, f"{len(mods)} imports and the HEIF plugin load")


# The macOS 27 pyobjc rejects {} as the options argument ("key does not exist"); None is the working call. The probe runs
# in a subprocess so a Vision crash cannot take the CLI down.
_VISION_PROBE = textwrap.dedent("""
    import io
    import Vision
    from Foundation import NSData
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (96, 96), (60, 60, 60))
    ImageDraw.Draw(img).ellipse((24, 24, 72, 72), fill=(220, 190, 160))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    data = NSData.dataWithBytes_length_(buf.getvalue(), len(buf.getvalue()))
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
    face = Vision.VNDetectFaceRectanglesRequest.alloc().init()
    sal = Vision.VNGenerateAttentionBasedSaliencyImageRequest.alloc().init()
    ok, err = handler.performRequests_error_([face, sal], None)
    assert ok, f"performRequests failed: {err}"
    assert sal.results() is not None, "no saliency results"
    print("vision-ok")
""")


def check_vision_smoke() -> CheckResult:
    name = "Vision smoke"
    try:
        r = _run([sys.executable, "-c", _VISION_PROBE], timeout=60)
    except subprocess.TimeoutExpired:
        return _fail(name, "Vision request timed out after 60 s", "retry; if it repeats, reboot (Vision service stuck)")
    if r.returncode != 0 or "vision-ok" not in r.stdout:
        tail = (r.stderr.strip().splitlines() or ["no output"])[-1][:200]
        return _fail(name, tail, "VNImageRequestHandler options must be None, not {} (macOS 27 pyobjc); see commit b5d315d, and check pyobjc-framework-vision")
    return _ok(name, "initWithData_options_(data, None) with face and saliency requests works")


# ------------------------------------------------------------------- orchestration

ALL_CHECKS: Tuple[Callable[[], CheckResult], ...] = (
    check_ffmpeg_version, check_ffmpeg_filters, check_ffmpeg_encoders, check_ffprobe,
    check_f5_tts, check_ace_step, check_mlx_whisper, check_captioner, check_espeak,
    check_fonts, check_voice_sample, check_media_dir,
    check_disk_space, check_data_sizes, check_memory,
    check_python_packages, check_vision_smoke,
)


def run_checks(checks: Optional[Iterable[Callable[[], CheckResult]]] = None) -> DoctorReport:
    """Run every check (``ALL_CHECKS`` unless given). A check that raises becomes a FAIL row, never a crash."""
    report = DoctorReport()
    for fn in (ALL_CHECKS if checks is None else checks):
        try:
            res = fn()
        except Exception as e:  # noqa: BLE001
            res = _fail(getattr(fn, "__name__", "check").removeprefix("check_").replace("_", " "), f"check crashed: {type(e).__name__}: {e}", "report this as a doctor bug")
        report.results.append(res)
    return report
