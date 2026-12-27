"""Originals are read-only: one guard that every writer with a user-derived output path goes through.

The media folder holds the owner's only copies of the photos and videos. Nothing in this repo may write, rename or
delete inside it. The only exception is an opt-in XMP rating sidecar beside an original
(``review ratings --next-to-media``), which goes through :func:`assert_sidecar_beside_media` and may only ever be a
``.xmp`` file.

Media roots are the configured ``MEDIA_DIR`` plus every folder that was handed to the scanner, the pipeline or the
review build (:func:`register_media_root`). ``tests/test_safety.py`` greps ``src/`` so a ``sips`` call without an
output or a write-mode ``open`` on an asset path cannot come back unnoticed.

Use :func:`run` in place of ``subprocess.run`` for ``ffmpeg`` and ``sips`` commands whose output path comes from the
caller, and :func:`guard_command` before a ``Popen``.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

from src.core import config

PathLike = Union[str, "os.PathLike[str]"]

_REGISTERED: List[Path] = []
SIDECAR_SUFFIXES = {".xmp"}
# sips options that only read: a sips command with none of these and no --out edits the source file in place
_SIPS_READ_ONLY = {"-g", "--getProperty", "-1", "--oneLine", "-x", "--extractProfile"}
_SIPS_OUT = {"-o", "--out"}


class MediaWriteError(RuntimeError):
    """A write was aimed at the media folder (or a command that would edit an original in place)."""


def _real(p: PathLike) -> Path:
    return Path(os.path.realpath(os.path.abspath(os.fspath(p))))


def register_media_root(path: Optional[PathLike]) -> None:
    """Remember a folder that holds originals, so no writer may target it. Idempotent."""
    if not path:
        return
    r = _real(path)
    if r not in _REGISTERED:
        _REGISTERED.append(r)


def media_roots(extra: Iterable[PathLike] = ()) -> List[Path]:
    roots = [_real(config.MEDIA_DIR), *_REGISTERED, *(_real(e) for e in extra)]
    env = os.environ.get("MEDIA_DIR")
    if env:
        roots.append(_real(env))
    seen: List[Path] = []
    for r in roots:
        if r not in seen:
            seen.append(r)
    return seen


def _inside(p: Path, root: Path) -> bool:
    return p == root or root in p.parents


def is_in_media(path: PathLike, extra_roots: Iterable[PathLike] = ()) -> bool:
    p = _real(path)
    return any(_inside(p, r) for r in media_roots(extra_roots))


def assert_not_in_media(path: PathLike, extra_roots: Iterable[PathLike] = ()) -> Path:
    """Return ``path`` unchanged unless it is, or lies inside, a media folder (symlinks are resolved)."""
    if is_in_media(path, extra_roots):
        raise MediaWriteError(f"refusing to write into the media folder: {path}")
    return Path(path)


def assert_sidecar_beside_media(path: PathLike) -> Path:
    """The one allowed write beside an original: an ``.xmp`` rating sidecar, never an original itself."""
    p = Path(path)
    if p.suffix.lower() not in SIDECAR_SUFFIXES:
        raise MediaWriteError(f"only .xmp sidecars may be written beside the media: {path}")
    return p


def command_outputs(cmd: Sequence[PathLike]) -> List[str]:
    """The paths a ``ffmpeg`` or ``sips`` command writes. Raises when a ``sips`` command would edit its source in place."""
    argv = [os.fspath(c) for c in cmd]
    if not argv:
        return []
    exe = os.path.basename(argv[0])
    if exe in ("ffmpeg", "ffmpeg.exe"):
        last = argv[-1]
        if last == "-" or last.startswith("-") or "null" in argv[-3:-1]:
            return []
        return [last]
    if exe == "sips":
        outs = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a in _SIPS_OUT]
        if outs:
            return outs
        if any(a in _SIPS_READ_ONLY for a in argv):
            return []
        raise MediaWriteError("sips without --out edits its input in place: " + " ".join(argv[:6]))
    return []


def guard_command(cmd: Sequence[PathLike], extra_roots: Iterable[PathLike] = ()) -> Sequence[PathLike]:
    """Check every output path of an ``ffmpeg`` or ``sips`` command, then return it for the caller to run."""
    for out in command_outputs(cmd):
        assert_not_in_media(out, extra_roots)
    return cmd


def run(cmd: Sequence[PathLike], **kwargs) -> subprocess.CompletedProcess:
    """``subprocess.run`` after :func:`guard_command`."""
    return subprocess.run(list(guard_command(cmd)), **kwargs)
