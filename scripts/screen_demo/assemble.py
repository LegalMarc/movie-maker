"""Cut a recorded browser take to its narration.

    .venv/bin/python scripts/screen_demo/assemble.py demo.yaml VOICE_DIR TAKE_DIR STILLS_DIR OUT.mp4 [--from S --to S]

demo.yaml scenes may carry:
  zoom:  [[seconds into the scene, scale, centre x, centre y], ...]   in the page's own 1600x900 pixels
  still: file name in STILLS_DIR shown instead of the take, with an optional `zoom` in the same units
Writes OUT.mp4 (H.264, AAC, -16 LUFS) and OUT.srt.
"""
import argparse
import bisect
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
import yaml

FPS, W, H, PAGE_W = 30, 1920, 1080, 1600
EASE = 0.8  # seconds a zoom move takes


def camera(keys, t):
    """Scale and centre at time t: hold each key, easing into it over EASE seconds."""
    cur = np.array([1.0, PAGE_W / 2, PAGE_W * H / W / 2])
    for k in keys:
        if t < k[0]:
            break
        e = min(1.0, (t - k[0]) / EASE)
        cur = cur + (np.array(k[1:], float) - cur) * (e * e * (3 - 2 * e))
    return cur


def crop(img, cam):
    s, cx, cy = cam
    if s <= 1.001:
        return img if img.shape[:2] == (H, W) else cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    f = W / PAGE_W * (img.shape[1] / W)
    w, h = img.shape[1] / s, img.shape[0] / s
    x = min(max(cx * f - w / 2, 0), img.shape[1] - w)
    y = min(max(cy * f - h / 2, 0), img.shape[0] - h)
    m = np.float32([[W / w, 0, -x * W / w], [0, H / h, -y * H / h]])
    return cv2.warpAffine(img, m, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def stamp(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def main():
    ap = argparse.ArgumentParser()
    for a in ("demo", "voice", "take", "stills", "out"):
        ap.add_argument(a, type=Path)
    ap.add_argument("--from", dest="a", type=float, default=0.0)
    ap.add_argument("--to", dest="b", type=float, default=None)
    o = ap.parse_args()
    timing = json.loads((o.voice / "timing.json").read_text())
    total = timing["total"] + 1.0
    end = min(o.b or total, total)
    cfg = {s["id"]: s for s in yaml.safe_load(o.demo.read_text())["scenes"]}

    rec = json.loads((o.take / "frames" / "frames.json").read_text())
    cuts = json.loads((o.take / "take.json").read_text())["cuts"]
    t0 = next(t for t, n in rec["marks"] if n == "t0")
    clock, names = [], []
    for t, name in rec["frames"]:
        if any(a < t < b for a, b in cuts):
            # inside a wait: keep it at the cut point, so the newest state is what shows after the cut
            t = next(a for a, b in cuts if a < t < b)
        clock.append(t - t0 - sum(b - a for a, b in cuts if b <= t))
        names.append(name)

    audio_sr = 44100
    track = np.zeros((int(total * audio_sr) + audio_sr, 2), np.float32)
    srt, n = [], 0
    for s in timing["scenes"]:
        for ln in s["lines"]:
            y, sr = sf.read(str(o.voice / ln["wav"]), dtype="float32", always_2d=True)
            assert sr == audio_sr
            i = int(ln["start"] * sr)
            track[i:i + len(y)] += y if y.shape[1] == 2 else np.repeat(y, 2, 1)
            words, k = ln["text"].split(), max(1, round(len(ln["text"]) / 75))
            step = -(-len(words) // k)
            parts = [" ".join(words[j:j + step]) for j in range(0, len(words), step)]
            a = ln["start"]
            for p in parts:
                b = a + ln["sec"] * len(p) / sum(map(len, parts))
                n += 1
                srt.append(f"{n}\n{stamp(a)} --> {stamp(b)}\n{p}\n")
                a = b
    o.out.parent.mkdir(parents=True, exist_ok=True)
    o.out.with_suffix(".srt").write_text("\n".join(srt), encoding="utf-8")
    wav = o.out.with_suffix(".wav")
    sf.write(str(wav), track[int(o.a * audio_sr):int(end * audio_sr)], audio_sr)

    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-i", str(wav), "-af", "highpass=f=70,loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "48000", "-c:a", "aac", "-b:a", "192k",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-shortest", str(o.out)],
        stdin=subprocess.PIPE)
    starts = [s["start"] for s in timing["scenes"]]
    last_name, img, last_key, frame, prev_scene, tail = None, None, None, None, None, None
    for i in range(int(o.a * FPS), int(end * FPS)):
        t = i / FPS
        k = max(0, bisect.bisect_right(starts, t) - 1)
        s, c = timing["scenes"][k], cfg[timing["scenes"][k]["id"]]
        name = c.get("still") or names[max(0, bisect.bisect_right(clock, t) - 1)]
        if name != last_name:
            img = cv2.imread(str((o.stills if c.get("still") else o.take / "frames") / name))
            if img is None:
                raise SystemExit(f"cannot read {name}")
            last_name = name
        cam = camera(c.get("zoom", []), t - s["start"])
        key = (name, tuple(np.round(cam, 4)))
        if key != last_key:
            shot, last_key = crop(img, cam), key
        if prev_scene is not None and prev_scene != k and (c.get("still") or cfg[timing["scenes"][prev_scene]["id"]].get("still") or tail_zoomed):
            tail = (frame, t)      # dissolve where the picture jumps
        prev_scene, tail_zoomed = k, cam[0] > 1.001
        frame = shot
        if tail is not None:
            a = (t - tail[1]) / 0.35
            if a >= 1:
                tail = None
            else:
                frame = cv2.addWeighted(shot, a, tail[0], 1 - a, 0)
        enc.stdin.write(frame.tobytes())
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("ffmpeg failed")
    wav.unlink()


if __name__ == "__main__":
    main()
