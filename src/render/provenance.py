"""Provenance: what produced a master, recorded in ``<stem>.render.json`` and embedded in the MP4.

``build_provenance`` returns one compact JSON-able dict: the code version, hashes of the project files and
of the human decisions, the identity of every model that shaped the picture or the sound, the colour look
fingerprint, the tool versions and the render options.

It never raises. A field that cannot be determined is ``null`` and ``unavailable`` names the reason, so a
missing checkpoint or a machine without git costs one line in the record and nothing else. The result stays
under a few KB because it is carried inside the file (``to_compact_json``).
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

SCHEMA = 1
HEAD_BYTES = 1 << 20   # a model file is fingerprinted by its size, mtime and the sha256 of its first MiB


class Unavailable(Exception):
    """A field that cannot be determined; the message is the reason recorded beside it."""


def sha256_file(path: Path, head_bytes: Optional[int] = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if head_bytes is not None:
            h.update(f.read(head_bytes))
        else:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()


def file_fingerprint(path: Path) -> dict:
    """Identity of a large file without reading all of it."""
    p = Path(path)
    st = p.stat()
    return {"file": p.name, "size": st.st_size, "mtime": int(st.st_mtime), "sha256_head": sha256_file(p, HEAD_BYTES)[:16]}


def _git(root: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=str(root), capture_output=True, text=True, timeout=20)
    if r.returncode != 0:
        raise Unavailable((r.stderr or "git failed").strip().splitlines()[-1][:100] if (r.stderr or "").strip() else "git failed")
    return r.stdout.strip()


# ------------------------------------------------------------------ collectors

def _code(root: Path) -> dict:
    return {"commit": _git(root, "rev-parse", "HEAD"), "describe": _git(root, "describe", "--always", "--dirty"),
            "dirty": bool(_git(root, "status", "--porcelain", "--untracked-files=no"))}


def _project_files(project_dir: Path, plan_lock: Optional[str]) -> dict:
    """sha256 (first 16 hex) of the files the render reads. A file that is not there is ``null``."""
    names = {"story.yaml": "story.yaml", "lexicon.yaml": "lexicon.yaml", "decisions.json": "review/decisions.json"}
    if plan_lock:
        names["plan_lock"] = plan_lock
    out: Dict[str, Optional[str]] = {}
    for key, rel in names.items():
        p = project_dir / rel
        out[key] = sha256_file(p)[:16] if p.is_file() else None
    if not out["story.yaml"]:
        raise Unavailable(f"no story.yaml in {project_dir}")
    return out


def _decisions_hash(project_dir: Path) -> str:
    """Hash of the merged human decisions (edit database plus decisions.json), the state the planner consumes."""
    from src.editorial.overrides import load_overrides

    ov = load_overrides(project_dir)
    if ov.is_empty() and not ov.lexicon_edits():
        raise Unavailable("no human decisions recorded")
    return ov.fingerprint()


def _f5() -> dict:
    hits = sorted(glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--SWivid--F5-TTS/**/model_1250000.safetensors"), recursive=True))
    if not hits:
        raise Unavailable("F5-TTS checkpoint not in the Hugging Face cache")
    p = Path(hits[-1])
    d = file_fingerprint(p)
    blob = Path(os.path.realpath(p)).name   # the hub names a blob by the sha256 of its content
    if len(blob) == 64:
        d["sha256"] = blob[:16]
    return d


def _ace_config() -> dict:
    from src.music.ace_generator import ACE_CACHE_VERSION, GenConfig

    cfg = GenConfig()
    return {"model": "acestep-v15-turbo", "cache_version": ACE_CACHE_VERSION, "steps": cfg.steps, "shift": cfg.shift,
            "arrange_mode": cfg.arrange_mode}


def _ace_weights() -> dict:
    from src.core.config import WORKSPACE_ROOT

    p = Path(WORKSPACE_ROOT) / "external" / "ACE-Step-1.5" / "checkpoints" / "acestep-v15-turbo" / "model.safetensors"
    if not p.is_file():
        raise Unavailable("ACE-Step turbo weights not installed")
    return file_fingerprint(p)


def _whisper() -> dict:
    from src.audio.transcribe import DEFAULT_MODEL, _model_ref

    ref = _model_ref(DEFAULT_MODEL)
    d: Dict[str, Any] = {"model": DEFAULT_MODEL}
    d["snapshot"] = Path(ref).name if os.path.isdir(ref) else None
    return d


def _voice(project_dir: Path, voice_sample: Optional[Path]) -> dict:
    from src.voice.settings import PRESETS, VoiceSettings

    st = VoiceSettings.for_project(project_dir)
    preset = next((n for n, p in PRESETS.items() if p == st), None)
    d: Dict[str, Any] = {"preset": preset, "signature": st.signature() or "default", "sample_signature": st.sample_signature(),
                         "reference": None}
    ref = voice_sample or (Path(st.ref_file) if st.ref_file else None)
    if ref is not None and Path(ref).is_file():
        d["reference"] = {"file": Path(ref).name, "sha256_head": sha256_file(Path(ref), HEAD_BYTES)[:16]}
    return d


def _icc_fallbacks(storyboard) -> dict:
    """Which stills of the film were not read exactly (``color.still_fallback_kind``), from their headers: {"stills": {kind: count},
    "assets": [asset ids]}. Empty when all were."""
    from src.director.layout import all_clips
    from src.render import color

    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except Exception:  # noqa: BLE001
        pass
    from PIL import Image
    kinds: Dict[str, int] = {}
    assets: List[str] = []
    seen = set()
    for c in all_clips(storyboard):
        if getattr(c.media_type, "value", c.media_type) == "video" or c.source_path in seen:
            continue
        seen.add(c.source_path)
        p = Path(c.source_path)
        if p.suffix.lower() == ".dng" or not p.is_file():     # RAW comes developed in Display P3: always the exact path
            continue
        try:
            with Image.open(p) as img:
                kind = color.still_fallback_kind(img)
        except Exception:  # noqa: BLE001  an unreadable still is the render's own error
            continue
        if kind:
            kinds[kind] = kinds.get(kind, 0) + 1
            assets.append(getattr(c, "asset_id", None) or p.name)
    return {"stills": kinds, "assets": assets} if kinds else {}


def _look(look: str, manifest=None, storyboard=None) -> dict:
    from src.render import color, mood, working

    rec: Dict[str, Any] = {"name": look, "fingerprint": color.look_fingerprint(look),
                           "working_space": {"version": working.VERSION, "fingerprint": working.fingerprint(),
                                             "primaries": working.WORKING_PRIMARIES, "output": color.DEFAULT_OUTPUT}}   # C9
    named = {c.id: c.mood for c in getattr(manifest, "chapters", None) or [] if getattr(c, "mood", None)}
    moods = {cid: {"name": spec.name, "intensity": spec.intensity, "fingerprint": mood.fingerprint(mood.resolve(spec))}
             for cid, spec in named.items() if mood.resolve(spec) is not None}
    if moods:   # only when a chapter has an effective mood, so a project without moods records exactly what it did before
        rec["moods"] = moods
    fb = _icc_fallbacks(storyboard) if storyboard is not None else {}
    if fb:   # the stills of this film that were not read through the exact ICC path, per shot, only when there were some
        rec["icc_fallbacks"] = fb
    hdr_names = manifest.hdr_outputs() if manifest is not None and hasattr(manifest, "hdr_outputs") else []
    if hdr_names:   # the HDR masters (O2) the project asks for, only when there are some: nothing changes for an SDR-only project
        from src.render import hdr
        rec["hdr_outputs"] = {n: {"fingerprint": color.output_fingerprint(look, n), "reference_white_nits": hdr.GRAPHICS_WHITE_NITS,
                                  "diffuse_white_nits": hdr.GRAPHICS_WHITE_NITS, "exposure_lift": hdr.DIFFUSE_LIFT, "peak_nits": hdr.PEAK_NITS, "transfer": working.OUTPUTS[n].tags.trc} for n in hdr_names}
    if manifest is not None:   # likewise for the per-shot correction (C1): recorded only when the automatic part is on
        from src.render import correction, correction_measure
        spec = correction.settings(manifest)
        if spec.enabled and spec.strength > 0.0:
            rec["correction"] = {"strength": spec.strength, "estimator": correction_measure.estimator_signature()}
            if spec.camera_match > 0.0:   # the camera match (C2) on top of it, recorded the same way
                from src.render import camera_match
                rec["correction"]["camera_match"] = {"strength": spec.camera_match, "version": camera_match.MATCH_VERSION}
    return rec


def _ffmpeg_version() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise Unavailable("ffmpeg not on PATH")
    out = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=20).stdout.splitlines()
    first = out[0] if out else ""
    parts = first.split()
    return parts[2] if len(parts) >= 3 and parts[0] == "ffmpeg" else first[:60]


def _score_summary(score: Optional[dict]) -> dict:
    """The score's source and, when the cue-sheet composer ran, the seed it actually used for every cue."""
    if not score:
        raise Unavailable("no score information passed in")
    return score


def build_provenance(manifest, *, repo_root: Optional[Path] = None, project_dir: Optional[Path] = None,
                     options: Optional[dict] = None, score: Optional[dict] = None, voice_sample: Optional[Path] = None,
                     now: Optional[datetime] = None, storyboard=None) -> dict:
    """The provenance record. Never raises; anything undeterminable is ``None`` with a reason under ``unavailable``."""
    from src.core.config import WORKSPACE_ROOT

    unavailable: Dict[str, str] = {}

    def get(key: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Unavailable as e:
            unavailable[key] = str(e) or "unavailable"
        except Exception as e:  # noqa: BLE001  provenance must never fail a render
            unavailable[key] = f"{type(e).__name__}: {e}"[:120]
        return None

    root = Path(repo_root) if repo_root else Path(WORKSPACE_ROOT)
    pdir = Path(project_dir) if project_dir else (Path(manifest.root) if getattr(manifest, "root", None) else None)
    when = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def need_project() -> Path:
        if pdir is None:
            raise Unavailable("project directory unknown")
        return pdir

    score_in = get("score", lambda: _score_summary(score))
    rec: Dict[str, Any] = {
        "schema": SCHEMA,
        "created": when,
        "code": get("code", lambda: _code(root)),
        "files": get("files", lambda: _project_files(need_project(), getattr(manifest, "plan_lock", None))),
        "decisions": get("decisions", lambda: _decisions_hash(need_project())),
        "models": {
            "f5": get("models.f5", _f5),
            "voice": get("models.voice", lambda: _voice(need_project(), voice_sample)),
            "ace": get("models.ace", _ace_config),
            "ace_weights": get("models.ace_weights", _ace_weights),
            "whisper": get("models.whisper", _whisper),
        },
        "score": score_in,
        "look": get("look", lambda: _look(manifest.look, manifest, storyboard)),
        "ffmpeg": get("ffmpeg", _ffmpeg_version),
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.machine()}",
        "options": dict(options or {}),
    }
    rec["unavailable"] = unavailable
    return rec


def to_compact_json(rec: dict) -> str:
    """One line, no spaces, non-ASCII kept: what is embedded in the MP4."""
    return json.dumps(rec, separators=(",", ":"), ensure_ascii=False, default=str, sort_keys=False)
