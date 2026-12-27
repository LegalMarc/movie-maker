"""The synthetic project behind ``movie-maker selftest`` (R4): ten generated assets, a manifest, a voice sample, a score.

Everything is made from code in a scratch folder, so the end-to-end test needs no archive, no model and no network:

* photos: four JPEG and three HEIC with EXIF capture time and GPS in two places 17 km apart (two chapters), one
  portrait JPEG stored sideways with EXIF orientation 6;
* videos: a landscape clip with a tone, a portrait clip stored landscape with a -90 degree display matrix (how an
  iPhone writes portrait video) and a landscape clip with a speech-like audio track;
* ``story.yaml`` with two chapters, short scripts that exercise the pronunciation map and number words, a voice
  reference, map settings pointing at a cached basemap fixture (no tile or routing request is ever made) and the
  editorial settings a 60 second film needs;
* a voice sample (macOS ``say``), a score WAV (a synthetic tone pattern, so ACE-Step never runs) and a decisions file
  that pins the portrait assets into the film (a check on them is meaningless if the plan leaves them out).

Scenes are drawn upright: sky above ground, so ``render.orientation.uprightness`` and the film QA can tell a frame
turned a quarter from a correct one.
"""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFilter

PROJECT_ID = "selftest_island"
OUTPUT_NAME = "selftest_island.mp4"
VOICE_FILE = "selftest_voice.wav"
SCORE_FILE = "selftest_score.wav"
SCORE_SEC = 150.0

# two places 17 km apart on one island (real coordinates, so the road and map arithmetic is the one a film uses)
PLACE_A = (32.7412, -16.6756)
PLACE_B = (32.8588, -16.7915)
ORIGIN_A = (32.70, -16.60)
MAP_ZOOM = 10
MAP_BBOX = (32.55, 33.0, -17.0, -16.4)   # min_lat, max_lat, min_lon, max_lon: tiles covering both places and the origin
CAMERA = "iPhone 17 Pro Max"

SCRIPT_A = ("Twenty-one boats waited in the harbour at Azul Bay before the light came. "
            "We drank our coffee on the quay and watched the town wake up.")
SCRIPT_B = ("By afternoon we had climbed to the crater lake, where the water turned from green to blue. "
            "Nobody spoke for a while, and that was the best part of the day.")
PRONUNCIATIONS = {"Azul": "Ah-zool"}
VOICE_REF_TEXT = "this is a short sample of my voice for the self test."


@dataclass
class Asset:
    name: str
    kind: str            # "photo" | "video"
    chapter: str         # "A" | "B"
    when: datetime
    place: Tuple[float, float]
    seed: int
    note: str = ""       # what the asset exists to test
    portrait: bool = False


def _assets() -> List[Asset]:
    d = lambda h, m, s=0: datetime(2025, 5, 24, h, m, s)
    return [
        Asset("IMG_0001.jpg", "photo", "A", d(9, 0), PLACE_A, 1, "landscape JPEG"),
        Asset("IMG_0002.heic", "photo", "A", d(9, 12), PLACE_A, 2, "HEIC with EXIF time and GPS"),
        Asset("IMG_0003.jpg", "photo", "A", d(9, 20), PLACE_A, 3, "portrait photo stored sideways, EXIF orientation 6", portrait=True),
        Asset("VID_0001.mov", "video", "A", d(9, 31), PLACE_A, 4, "landscape video with a tone"),
        Asset("IMG_0004.heic", "photo", "B", d(14, 5), PLACE_B, 5, "HEIC"),
        Asset("IMG_0005.jpg", "photo", "B", d(14, 14), PLACE_B, 6, "landscape JPEG"),
        Asset("IMG_0006.heic", "photo", "B", d(14, 22), PLACE_B, 9, "HEIC"),
        Asset("IMG_0007.jpg", "photo", "B", d(14, 30), PLACE_B, 8, "JPEG"),
        Asset("VID_0002.mov", "video", "B", d(14, 38), PLACE_B, 7, "portrait video stored landscape with a -90 degree display matrix", portrait=True),
        Asset("VID_0003.mov", "video", "B", d(14, 46), PLACE_B, 10, "landscape video with a speech-like audio track"),
    ]


ASSETS = _assets()


# ------------------------------------------------------------------------------------------------ pictures

def scene(w: int, h: int, seed: int) -> Image.Image:
    """An upright drawing, sky above ground, in one of ten compositions (``seed`` picks it and the hues).

    The compositions differ in layout, not just colour, so a feature print puts the scenes far apart (the near-duplicate
    filter would drop look-alikes), and each has texture and grain enough to count as sharp."""
    rng = np.random.default_rng(seed)
    style = STYLES[(seed - 1) % len(STYLES)]
    warm = style in (_sunset,)
    top = np.array([230.0, 120.0, 90.0]) if warm else np.array([40 + 50 * rng.uniform(), 100 + 50 * rng.uniform(), 210 + 30 * rng.uniform()])
    mid = np.array([255.0, 200.0, 120.0]) if warm else np.array([185 + 50 * rng.uniform(), 205 + 30 * rng.uniform(), 240.0])
    horizon = int(h * (0.5 if style in (_sea, _sunset, _boat) else rng.uniform(0.55, 0.66)))
    y = np.linspace(0, 1, horizon)[:, None, None]
    sky = (top * (1 - y) + mid * y) * np.ones((1, w, 1))
    gt = np.array([50 + 90 * rng.uniform(), 80 + 80 * rng.uniform(), 40 + 90 * rng.uniform()])
    if style in (_sea, _boat, _sunset):
        gt = np.array([30 + 20 * rng.uniform(), 90 + 40 * rng.uniform(), 140 + 60 * rng.uniform()])
    gb = gt * rng.uniform(0.3, 0.5)
    gy = np.linspace(0, 1, h - horizon)[:, None, None]
    img = np.concatenate([sky, (gt * (1 - gy) + gb * gy) * np.ones((1, w, 1))], axis=0)
    coarse = rng.normal(0, 1, (max(2, (h - horizon) // 20), max(2, w // 20)))   # ground texture, stronger near the camera
    tex = np.asarray(Image.fromarray(((coarse - coarse.min()) / np.ptp(coarse) * 255).astype(np.uint8)).resize((w, h - horizon), Image.BICUBIC), np.float32)
    img[horizon:] += ((tex - 128) / 128 * 30)[:, :, None] * np.linspace(0.4, 1.4, h - horizon)[:, None, None]
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    style(ImageDraw.Draw(pil), w, h, horizon, rng)
    pil = pil.filter(ImageFilter.GaussianBlur(0.6))
    fine = rng.normal(0, 1, (max(2, h // 6), max(2, w // 6)))   # leaves, ripples and plaster: detail at a few pixels, where focus is measured
    fine = np.asarray(Image.fromarray(((fine - fine.min()) / np.ptp(fine) * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32)
    arr = np.asarray(pil, np.float32) + (fine[:, :, None] - 128) / 128 * 22 + rng.normal(0, 5.0, (h, w, 1))   # plus grain
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _col(rng, lo=60, hi=250):
    return tuple(int(c) for c in rng.uniform(lo, hi, 3))


def _sun(dr, w, h, horizon, rng, size=0.07, low=False):
    r = int(min(w, h) * size)
    cx = int(w * rng.uniform(0.2, 0.8))
    cy = int(horizon - r * 0.3) if low else int(horizon * rng.uniform(0.2, 0.5))
    dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 240, 190))


def _town(dr, w, h, horizon, rng):
    _sun(dr, w, h, horizon, rng)
    for _ in range(int(rng.integers(14, 22))):
        bw, bh = int(w * rng.uniform(0.05, 0.11)), int(h * rng.uniform(0.12, 0.4))
        bx = int(rng.uniform(-0.02, 0.95) * w)
        by = int(horizon + rng.uniform(0.0, 0.1) * h)
        dr.rectangle([bx, by - bh, bx + bw, by], fill=_col(rng, 110, 250))
        for wy in range(by - bh + 8, by - 10, max(14, bh // 6)):
            for wx in range(bx + 6, bx + bw - 10, max(12, bw // 4)):
                dr.rectangle([wx, wy, wx + 7, wy + 9], fill=(50, 70, 100))


def _sea(dr, w, h, horizon, rng):
    _sun(dr, w, h, horizon, rng, 0.09, low=True)
    for _ in range(260):   # wave streaks, longer and brighter near the camera
        yy = int(horizon + (h - horizon) * rng.uniform(0, 1) ** 1.6)
        ln = int(w * (0.01 + 0.07 * (yy - horizon) / (h - horizon + 1)))
        xx = int(rng.uniform(0, w))
        dr.line([xx, yy, xx + ln, yy], fill=(215, 235, 250), width=2)
    dr.polygon([(int(w * 0.7), horizon - 4), (int(w * 0.7) + 40, horizon - 4), (int(w * 0.7) + 20, horizon - 40)], fill=(240, 240, 240))


def _mountains(dr, w, h, horizon, rng):
    for k in range(3):
        cx = int(w * (0.2 + 0.3 * k + rng.uniform(-0.05, 0.05)))
        pk = int(h * rng.uniform(0.15, 0.45))
        half = int(w * rng.uniform(0.2, 0.32))
        shade = int(70 + 40 * k)
        dr.polygon([(cx - half, horizon + 4), (cx, horizon - pk), (cx + half, horizon + 4)], fill=(shade, shade + 15, shade + 30))
        dr.polygon([(cx - half // 5, horizon - pk + int(pk * 0.28)), (cx, horizon - pk), (cx + half // 5, horizon - pk + int(pk * 0.28))], fill=(245, 245, 250))
    _sun(dr, w, h, horizon, rng, 0.05)


def _boat(dr, w, h, horizon, rng):
    hull = _col(rng, 120, 250)
    bx, by, bw = int(w * rng.uniform(0.25, 0.45)), int(h * 0.82), int(w * 0.34)
    dr.polygon([(bx, by - int(h * 0.12)), (bx + bw, by - int(h * 0.12)), (bx + int(bw * 0.85), by), (bx + int(bw * 0.12), by)], fill=hull)
    dr.rectangle([bx + bw // 2 - 5, by - int(h * 0.55), bx + bw // 2 + 5, by - int(h * 0.12)], fill=(90, 70, 50))
    dr.polygon([(bx + bw // 2 + 12, by - int(h * 0.53)), (bx + bw // 2 + 12, by - int(h * 0.15)), (bx + int(bw * 0.9), by - int(h * 0.15))], fill=(250, 250, 245))
    _sun(dr, w, h, horizon, rng, 0.06)


def _road(dr, w, h, horizon, rng):
    vx = int(w * rng.uniform(0.4, 0.6))
    dr.polygon([(vx - 6, horizon), (vx + 6, horizon), (int(w * 0.92), h), (int(w * 0.08), h)], fill=(70, 70, 78))
    for k in range(9):   # dashes in perspective
        a, b = (k / 9) ** 1.7, ((k + 0.5) / 9) ** 1.7
        ya, yb = horizon + a * (h - horizon), horizon + b * (h - horizon)
        wa, wb = 2 + 14 * a, 2 + 14 * b
        dr.polygon([(vx - wa, ya), (vx + wa, ya), (vx + wb, yb), (vx - wb, yb)], fill=(240, 220, 90))
    for k in range(7):   # poles
        t = (k / 7) ** 1.5
        yy = horizon + t * (h - horizon)
        for sgn in (-1, 1):
            xx = vx + sgn * (30 + t * w * 0.5)
            dr.rectangle([xx - 3 - 6 * t, yy - 40 - 220 * t, xx + 3 + 6 * t, yy], fill=(60, 45, 35))
    _sun(dr, w, h, horizon, rng)


def _field(dr, w, h, horizon, rng):
    c1, c2 = _col(rng, 70, 200), _col(rng, 70, 200)
    for k in range(-12, 24):   # crop rows converge on a point above the horizon
        x0 = int(w * k / 12)
        dr.polygon([(int(w / 2 + (x0 - w / 2) * 0.05), horizon), (int(w / 2 + (x0 + w / 24 - w / 2) * 0.05), horizon), (x0 + w // 24, h), (x0, h)], fill=c1 if k % 2 else c2)
    tx = int(w * rng.uniform(0.2, 0.8))
    dr.rectangle([tx - 14, horizon - int(h * 0.12), tx + 14, horizon + int(h * 0.08)], fill=(95, 65, 40))
    dr.ellipse([tx - int(w * 0.09), horizon - int(h * 0.36), tx + int(w * 0.09), horizon - int(h * 0.06)], fill=(40, 120, 50))
    _sun(dr, w, h, horizon, rng)


def _lake(dr, w, h, horizon, rng):
    cx, cy = int(w * 0.5), int(horizon + (h - horizon) * 0.45)
    rx, ry = int(w * 0.34), int((h - horizon) * 0.38)
    dr.ellipse([cx - rx - 60, cy - ry - 30, cx + rx + 60, cy + ry + 30], fill=(60, 120, 55))
    dr.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(30, 110, 170))
    dr.ellipse([cx - rx // 3, cy - ry // 2, cx + rx // 3, cy + ry // 2], fill=(35, 160, 150))
    for _ in range(7):
        px = int(rng.uniform(0.05, 0.95) * w)
        dr.polygon([(px - 80, horizon + 3), (px, horizon - int(h * rng.uniform(0.08, 0.2))), (px + 80, horizon + 3)], fill=(60, 100, 60))
    _sun(dr, w, h, horizon, rng)


def _sunset(dr, w, h, horizon, rng):
    _sun(dr, w, h, horizon, rng, 0.13, low=True)
    for k in range(4):   # palms in silhouette
        px = int(w * (0.1 + 0.25 * k + rng.uniform(-0.04, 0.04)))
        top = horizon - int(h * rng.uniform(0.25, 0.4))
        dr.line([px, horizon + 20, px + 20, top], fill=(25, 20, 30), width=10)
        for ang in range(-3, 4):
            dr.line([px + 20, top, px + 20 + ang * 55, top + 40 - abs(ang) * 8], fill=(25, 20, 30), width=7)


def _harbour(dr, w, h, horizon, rng):
    _sun(dr, w, h, horizon, rng)
    for _ in range(8):   # small boats with masts along the quay
        bx, by = int(rng.uniform(0.05, 0.9) * w), int(horizon + rng.uniform(0.05, 0.4) * (h - horizon))
        dr.polygon([(bx, by), (bx + 90, by), (bx + 70, by + 26), (bx + 14, by + 26)], fill=_col(rng, 100, 250))
        dr.line([bx + 45, by, bx + 45, by - 90], fill=(70, 60, 50), width=4)
    for k in range(10):
        bx = int(w * k / 10)
        dr.rectangle([bx + 6, horizon - int(h * rng.uniform(0.05, 0.14)), bx + int(w / 10) - 6, horizon], fill=_col(rng, 170, 250))


def _ridge(dr, w, h, horizon, rng):
    xs = np.arange(0, w, 8)
    for layer, (shade, amp) in enumerate(((0.6, 0.22), (0.35, 0.12))):
        f1, f2 = rng.uniform(1.0, 3.0), rng.uniform(4.0, 8.0)
        ridge = horizon - h * amp * (0.6 + 0.4 * np.sin(2 * math.pi * f1 * xs / w + rng.uniform(0, 6)) + 0.25 * np.sin(2 * math.pi * f2 * xs / w))
        dr.polygon([(0, horizon + 2)] + [(int(x), int(v)) for x, v in zip(xs, ridge)] + [(w, horizon + 2)], fill=(int(60 * shade + 20), int(110 * shade + 30), int(70 * shade + 20)))
    _sun(dr, w, h, horizon, rng)


STYLES = [_town, _sea, _mountains, _boat, _road, _field, _lake, _sunset, _harbour, _ridge]


def _exif(asset: Asset, orientation: int = 1) -> "Image.Exif":
    exif = Image.Exif()
    exif[271] = "Apple"
    exif[272] = CAMERA
    exif[274] = orientation
    exif[306] = asset.when.strftime("%Y:%m:%d %H:%M:%S")
    lat, lon = asset.place
    gps = exif.get_ifd(0x8825)
    gps[1], gps[3] = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
    for key, v in ((2, abs(lat)), (4, abs(lon))):
        deg = int(v)
        minutes = (v - deg) * 60
        gps[key] = (float(deg), float(int(minutes)), round((minutes - int(minutes)) * 60, 3))
    gps[6] = 22.4
    return exif


def write_photo(asset: Asset, path: Path) -> None:
    """A phone-sized still. The portrait one is stored as landscape pixels with EXIF orientation 6 (rotate 90 degrees
    clockwise to view), as a phone held upright writes it: the stored picture has its sky on the left."""
    if asset.portrait:
        upright = scene(1200, 1800, asset.seed)
        stored = upright.rotate(90, expand=True)           # counter-clockwise quarter turn: EXIF 6 turns it back clockwise
        stored.save(path, "JPEG", quality=90, exif=_exif(asset, orientation=6))
        return
    img = scene(2048, 1536, asset.seed)
    if path.suffix.lower() == ".heic":
        import pillow_heif
        pillow_heif.register_heif_opener()
        img.save(path, format="HEIF", quality=85, exif=_exif(asset))
    else:
        img.save(path, "JPEG", quality=90, exif=_exif(asset))


def _ffmpeg(*args: str) -> None:
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", *args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"ffmpeg {' '.join(args[:6])} failed: {r.stderr[-500:]}")


def write_video(asset: Asset, path: Path, work: Path, seconds: float = 5.0, fps: int = 30) -> None:
    """A panning shot of a generated scene with an audio track, tagged like an iPhone clip (capture time, place, model).

    The portrait clip is panned in portrait, turned a quarter into landscape pixels and given a -90 degree display
    matrix, which is how an iPhone stores portrait video: the stored frame has its sky on the left."""
    work.mkdir(parents=True, exist_ok=True)
    art = work / f"{path.stem}_scene.png"
    if asset.portrait:
        scene(1080, 3000, asset.seed).save(art)
        vf = f"crop=1080:1920:0:'(ih-1920)*t/{seconds}',transpose=2,format=yuv420p"   # transpose=2: counter-clockwise quarter turn
    else:
        scene(2800, 1080, asset.seed).save(art)
        vf = f"crop=1920:1080:'(iw-1920)*t/{seconds}':0,format=yuv420p"
    if asset.name == "VID_0003.mov":   # speech-like: a 140 Hz voice with formant-ish partials, syllables at about 4 Hz
        audio = ("aevalsrc='0.30*(sin(2*PI*140*t)+0.5*sin(2*PI*280*t)+0.35*sin(2*PI*700*t)+0.2*sin(2*PI*1200*t))"
                 "*(0.5+0.5*sin(2*PI*3.9*t))*(0.6+0.4*sin(2*PI*0.7*t))':s=48000:d=%s" % seconds)
    else:
        audio = f"aevalsrc='0.12*sin(2*PI*(330+40*sin(2*PI*0.3*t))*t)':s=48000:d={seconds}"
    coded = work / f"{path.stem}_coded.mp4"
    _ffmpeg("-loop", "1", "-framerate", str(fps), "-t", str(seconds), "-i", str(art), "-f", "lavfi", "-i", audio,
            "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-g", "30", "-c:a", "aac", "-b:a", "128k",
            "-shortest", str(coded))
    lat, lon = asset.place
    iso = f"{lat:+08.4f}{lon:+09.4f}+022.4/"
    rot = ["-display_rotation", "-90"] if asset.portrait else []
    _ffmpeg(*rot, "-i", str(coded), "-c", "copy", "-movflags", "use_metadata_tags",
            "-metadata", f"com.apple.quicktime.creationdate={asset.when.isoformat()}",
            "-metadata", f"com.apple.quicktime.location.ISO6709={iso}",
            "-metadata", f"com.apple.quicktime.model={CAMERA}", str(path))
    coded.unlink(missing_ok=True)
    art.unlink(missing_ok=True)


# ------------------------------------------------------------------------------------------------ sound

def write_voice_sample(path: Path) -> None:
    """A real recorded voice (macOS ``say``), the reference the manifest points at. F5 is never given it in the selftest."""
    tmp = path.with_suffix(".aiff")
    subprocess.run(["say", "-v", "Daniel", "-o", str(tmp), "This is a short sample of my voice for the self test. It is only used as a reference."],
                   check=True, capture_output=True)
    _ffmpeg("-i", str(tmp), "-ar", "24000", "-ac", "1", str(path))
    tmp.unlink(missing_ok=True)


def write_score(path: Path, seconds: float = SCORE_SEC, bpm: float = 96.0, sr: int = 44100) -> None:
    """A music-like bed: slow pad chords, plucked arpeggio notes on the eighths and a soft low thump on each beat.

    Every note has an attack of at least 8 ms and a smooth decay, so the click detector of the film QA has nothing to
    find; the thumps give the beat tracker a pulse."""
    import soundfile as sf

    n = int(seconds * sr)
    t = np.arange(n) / sr
    beat = 60.0 / bpm
    out = np.zeros((n, 2), np.float32)
    chords = [(220.0, 261.63, 329.63), (174.61, 220.0, 261.63), (261.63, 329.63, 392.0), (196.0, 246.94, 293.66)]
    bar = 4 * beat
    for k, start in enumerate(np.arange(0, seconds, bar)):
        i0, i1 = int(start * sr), min(n, int((start + bar + 0.5) * sr))
        tt = t[i0:i1] - start
        env = np.minimum(1.0, tt / 0.35) * np.exp(-np.maximum(0.0, tt - bar) * 6.0)
        chord = chords[k % 4]
        pad = sum(np.sin(2 * math.pi * f * tt) + 0.3 * np.sin(2 * math.pi * 2 * f * tt) for f in chord) / 3.0
        out[i0:i1, 0] += (0.10 * env * pad).astype(np.float32)
        out[i0:i1, 1] += (0.10 * env * pad * 0.95).astype(np.float32)
        for j in range(8):                                   # plucked arpeggio on the eighths
            f = chord[j % 3] * (2 if j % 2 else 1)
            s0 = i0 + int(j * beat / 2 * sr)
            m = min(n, s0 + int(0.7 * sr)) - s0
            if m <= 0:
                continue
            tt2 = np.arange(m) / sr
            pl = np.minimum(1.0, tt2 / 0.008) * np.exp(-tt2 * 5.0) * np.sin(2 * math.pi * f * tt2)
            out[s0:s0 + m, 0] += (0.12 * pl).astype(np.float32)
            out[s0:s0 + m, 1] += (0.12 * pl).astype(np.float32)
        for j in range(4):                                   # soft thump on each beat
            s0 = i0 + int(j * beat * sr)
            m = min(n, s0 + int(0.35 * sr)) - s0
            if m <= 0:
                continue
            tt2 = np.arange(m) / sr
            kick = np.minimum(1.0, tt2 / 0.01) * np.exp(-tt2 * 12.0) * np.sin(2 * math.pi * (50 + 40 * np.exp(-tt2 * 25.0)) * tt2)
            out[s0:s0 + m] += (0.22 * kick).astype(np.float32)[:, None]
    fade = np.minimum(1.0, np.minimum(t / 1.0, (seconds - t) / 3.0))[:, None]
    sf.write(str(path), (out * fade).astype(np.float32), sr, subtype="PCM_16")


# ------------------------------------------------------------------------------------------------ map fixtures

def seed_map_cache(cache_dir: Path) -> List[Path]:
    """Put a drawn basemap and the road routes where ``geo.map_anim`` looks for them, so it fetches nothing.

    The file names come from the animator's own tile arithmetic, so a change to its cache keys shows up as a network
    attempt, which the selftest's network guard turns into a failure."""
    from src.geo.map_anim import MapAnimator

    maps = Path(cache_dir) / "maps"
    maps.mkdir(parents=True, exist_ok=True)
    x0, x1, y0, y1 = MapAnimator.tiles_for_bbox(MAP_ZOOM, MAP_BBOX)
    w, h = (x1 - x0 + 1) * 256, (y1 - y0 + 1) * 256
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:h, 0:w]
    land = 0.5 + 0.25 * np.sin(xx / 90.0) + 0.2 * np.sin(yy / 70.0 + xx / 200.0)
    img = np.zeros((h, w, 3), np.float32)
    sea = land < 0.42
    img[..., 0] = np.where(sea, 20, 60 + 70 * land)
    img[..., 1] = np.where(sea, 70, 90 + 90 * land)
    img[..., 2] = np.where(sea, 120 + 40 * land, 50 + 30 * land)
    img += rng.normal(0, 6, (h, w, 1))
    base = maps / f"basemap_{MAP_ZOOM}_{x0}-{x1}_{y0}-{y1}.png"
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(base)
    written = [base]
    for (a, b) in ((ORIGIN_A, PLACE_A), (PLACE_A, PLACE_B)):   # a gently curving road between the two points, as lon, lat
        coords = [[a[1] + (b[1] - a[1]) * s + 0.01 * math.sin(s * math.pi), a[0] + (b[0] - a[0]) * s] for s in np.linspace(0, 1, 40)]
        f = maps / f"osrm_{a[0]:.4f}_{a[1]:.4f}_{b[0]:.4f}_{b[1]:.4f}.json"
        f.write_text(json.dumps(coords), encoding="utf-8")
        written.append(f)
    return written


# ------------------------------------------------------------------------------------------------ the project

@dataclass
class Project:
    root: Path
    media: Path
    project_dir: Path
    voice_dir: Path
    music_dir: Path
    out_dir: Path
    cache_dir: Path
    runs_dir: Path
    lock_dir: Path
    voice_sample: Path
    score: Path
    assets: List[Asset] = field(default_factory=list)

    @property
    def story(self) -> Path:
        return self.project_dir / "story.yaml"

    def env(self) -> Dict[str, str]:
        """The environment a render of this project runs under: every path in the scratch folder, none in ``data/``."""
        return {"MEDIA_DIR": str(self.media), "VOICE_SAMPLE_DIR": str(self.voice_dir), "MUSIC_DIR": str(self.music_dir),
                "OUTPUT_DIR": str(self.out_dir), "CACHE_DIR": str(self.cache_dir), "MOVIE_MAKER_RUNS_DIR": str(self.runs_dir),
                "MOVIE_MAKER_LOCK_DIR": str(self.lock_dir)}

    @property
    def master(self) -> Path:
        return self.out_dir / OUTPUT_NAME


def manifest_dict(media: Path) -> dict:
    """``story.yaml`` of the synthetic project."""
    def gps(center):
        return {"gps": {"center": [center[0], center[1]], "radius_km": 4.0}}

    return {
        "title": "Selftest Island",
        "project_id": PROJECT_ID,
        "cast": ["Ava"],
        "pronunciations": dict(PRONUNCIATIONS),
        "look": "atlantic",
        "target_duration_sec": 45.0,
        "fps": 30,
        "resolution": [1920, 1080],     # explicit: the default is 4K, which the selftest's time budget does not allow
        "outputs": ["sdr709"],          # and the SDR master only: the 4K and HDR paths have their own tests (tests/test_4k.py, test_hdr*.py)
        "media_dir": str(media),
        "output_filename": OUTPUT_NAME,
        "description": "A generated film that checks the whole render path: two chapters, two cameras' worth of orientations and a score.",
        "opening_card": {"kicker": "A SELF TEST", "title": "Selftest Island", "subtitle": "Generated media only", "duration_sec": 3.0},
        "end_card": {"kicker": "THE END", "title": "Nothing here is real", "subtitle": "Generated by movie-maker selftest", "duration_sec": 3.0},
        "voice": {"reference": VOICE_FILE, "ref_text": VOICE_REF_TEXT},
        "map": {"subtitle_mode": "auto", "ground": {"zoom": MAP_ZOOM, "bbox": list(MAP_BBOX)}},
        "editorial": {"dialogue": False, "sync_captions": False, "reaction_pairs": False, "runtime_range": [20.0, 120.0]},
        "chapters": [
            {"id": "cluster_1", "name": "Azul Bay", "center": {"lat": PLACE_A[0], "lon": PLACE_A[1]}, "min_assets": 3,
             "card": {"kicker": "CHAPTER I", "title": "Azul Bay", "subtitle": "The harbour at first light"},
             "script": SCRIPT_A, "ambience_hint": "coast", "match": gps(PLACE_A),
             "map": {"from": {"lat": ORIGIN_A[0], "lon": ORIGIN_A[1]}, "pin_label": "Azul Bay Harbour", "subtitle": "By road"}},
            {"id": "cluster_2", "name": "Crater Lake", "center": {"lat": PLACE_B[0], "lon": PLACE_B[1]}, "min_assets": 3,
             "card": {"kicker": "CHAPTER II", "title": "Crater Lake", "subtitle": "Green water, blue water"},
             "script": SCRIPT_B, "ambience_hint": "water", "match": gps(PLACE_B), "map": {"pin_label": "Crater Lake"}},
        ],
    }


def build_project(root: Path, say=lambda msg: None) -> Project:
    """Write the whole synthetic project under ``root`` (an empty scratch folder) and return its paths."""
    root = Path(root)
    p = Project(root=root, media=root / "media", project_dir=root / "project", voice_dir=root / "voice", music_dir=root / "music",
                out_dir=root / "out", cache_dir=root / "cache", runs_dir=root / "runs", lock_dir=root / "locks",
                voice_sample=root / "voice" / VOICE_FILE, score=root / "music" / SCORE_FILE, assets=list(ASSETS))
    for d in (p.media, p.project_dir, p.voice_dir, p.music_dir, p.out_dir, p.cache_dir, p.runs_dir, p.lock_dir, p.project_dir / "review"):
        d.mkdir(parents=True, exist_ok=True)
    for a in p.assets:
        if a.kind == "photo":
            write_photo(a, p.media / a.name)
        else:
            write_video(a, p.media / a.name, root / "work")
    say(f"{len(p.assets)} assets written to {p.media}")
    write_voice_sample(p.voice_sample)
    write_score(p.score)
    p.story.write_text(yaml.safe_dump(manifest_dict(p.media), sort_keys=False, allow_unicode=True, width=110), encoding="utf-8")
    # the portrait stills and clips are pinned into the film: a planner that leaves them out would make the orientation checks empty
    pins = {a.name: {"must": True, "ts": {"must": "2026-10-07T00:00:00+00:00"}} for a in p.assets if a.portrait}
    (p.project_dir / "review" / "decisions.json").write_text(json.dumps({
        "schema": "movie-maker.review-decisions", "version": 1, "project": PROJECT_ID, "run_id": "", "snapshot_id": "",
        "saved_at": "2026-10-07T00:00:00+00:00", "author": "selftest", "assets": pins, "order": None, "comments": [], "lexicon": {}, "edits": {},
    }, indent=1), encoding="utf-8")
    seed_map_cache(p.cache_dir)
    return p
