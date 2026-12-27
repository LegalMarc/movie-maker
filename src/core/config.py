"""
Configuration paths and defaults for Movie Maker.
Supports local execution and containerized Docker environment.
"""

import os
from pathlib import Path

# Base workspace directory
WORKSPACE_ROOT = Path(os.getenv("MOVIE_MAKER_ROOT", Path(__file__).resolve().parent.parent.parent))

# Data directories
INPUTS_DIR = WORKSPACE_ROOT / "data" / "inputs"
MEDIA_DIR = Path(os.getenv("MEDIA_DIR", str(INPUTS_DIR / "media")))
VOICE_SAMPLE_DIR = Path(os.getenv("VOICE_SAMPLE_DIR", str(INPUTS_DIR / "voice_sample")))
MUSIC_DIR = Path(os.getenv("MUSIC_DIR", str(INPUTS_DIR / "music")))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(WORKSPACE_ROOT / "data" / "outputs")))
CACHE_DIR = Path(os.getenv("CACHE_DIR", str(WORKSPACE_ROOT / "data" / "cache")))


def _shared_root(root: Path) -> Path:
    """The main checkout's directory when ``root`` is a git worktree, else ``root`` itself.

    Locks and the run registry describe the whole machine (memory, running processes), so every worktree of a
    repository must see the same files. A worktree's ``.git`` is a file pointing into ``<main>/.git/worktrees/<name>``."""
    git = root / ".git"
    try:
        if git.is_file():
            gitdir = Path(git.read_text().split("gitdir:", 1)[1].strip())
            common = gitdir.parent.parent  # <main>/.git
            if common.name == ".git" and common.parent.is_dir():
                return common.parent
    except (OSError, IndexError):
        pass
    return root


# Machine-wide coordination state (src/core/jobs.py): resource locks, leases and the registry of running commands.
LOCK_DIR = Path(os.getenv("MOVIE_MAKER_LOCK_DIR", str(_shared_root(WORKSPACE_ROOT) / "data" / "locks")))
RUNS_DIR = Path(os.getenv("MOVIE_MAKER_RUNS_DIR", str(_shared_root(WORKSPACE_ROOT) / "data" / "runs")))

# Video defaults
DEFAULT_FPS = 30
DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
DEFAULT_TARGET_DURATION = 420.0  # seconds (7 minutes)

# Audio defaults
DEFAULT_DUCKING_DB = -22.0  # dB reduction on music during speech/voiceover
DEFAULT_ATTACK_MS = 50
DEFAULT_RELEASE_MS = 600

# Supported extensions. PNGs are mostly UI screenshots: they are ingested like any photo and the scorer and the junk filter
# (src/curate) reject them with a stated reason, so they are visible in the media library instead of silently absent.
PHOTO_EXTENSIONS = {".heic", ".jpg", ".jpeg", ".dng", ".tiff", ".png"}
VIDEO_EXTENSIONS = {".mov", ".mp4", ".m4v"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac"}

