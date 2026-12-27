"""Synthetic fixtures shared by the film QA tests: timelines, shots, clean 'music' and detector results."""

import shutil

import numpy as np

from src.qa.timeline import Shot, Timeline
from src.qa.vision import Face

SR = 48000
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"


def mk_shot(i, start, dur, section="chapter", media="photo", src=None, source_in=0.0, speed=1.0, breathing=False, dialogue=False):
    return Shot(clip_id=f"clip_{i}", asset_id=f"a{i}", source_path=src or f"/media/{i}.{'mov' if media == 'video' else 'jpg'}",
                media_type=media, section=section, chapter_id=None if section != "chapter" else "ch1", start=start, end=start + dur,
                mid=start + dur / 2, source_in=source_in, source_out=source_in + dur * speed, speed=speed, motion="static",
                dialogue_feature=dialogue, is_breathing=breathing, index=i)


def mk_tl(shots=(), spans=(), narration=(), dialogue=(), sections=(), total=100.0, chapters=None):
    return Timeline(total, list(shots), list(spans), list(sections), list(narration), list(dialogue), chapters or {})


def music(seconds, seed=0, amp=0.15):
    """Clean tonal 'music': a few slowly modulated partials, stereo, no energy above 1 kHz."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    x = np.zeros_like(t)
    for f in (110.0, 165.0, 220.0, 330.0, 441.0, 660.0, 880.0):
        x += (1 + 0.3 * np.sin(2 * np.pi * rng.uniform(0.1, 0.5) * t + rng.uniform(0, 6))) * np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) / 7
    x *= amp / np.abs(x).max()
    return np.stack([x, 0.9 * x], axis=1).astype(np.float32)


def scaled(x, db):
    return (x * 10 ** (db / 20)).astype(np.float32)


def face(roll, area=0.02, conf=0.9):
    side = area ** 0.5
    return Face((0.4, 0.4, side, side), roll, conf)
