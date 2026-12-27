"""Delivery presets (O1) and the phone preview (Q7): encodes from a finished master, never a re-render.

``movie-maker deliver --project P --preset NAME`` writes ``<stem>.<preset>.mp4`` beside the master (``archival`` writes a
folder ``<stem>.archival/``). The master is only ever read.

Presets live in one table, ``PRESETS``. Six are implemented and two are named placeholders that fail with the item
they wait for:

    youtube-1080    H.264 high, 1080p, CRF 18 capped at 16 Mbps, AAC 320k, -14 LUFS integrated, true peak <= -1 dBTP
                    (a 2160p master is scaled down with lanczos)
    youtube-4k      H.264 high, 2160p, CRF 16 capped at 45 Mbps (YouTube's 35 to 45 Mbps for 30 fps SDR), AAC 384k, the
                    same loudness as youtube-1080; needs a master whose short side is 2160 (never upscaled)
    family-preview  HEVC (hvc1), at most 30 MB for the whole film, AAC 96k, -16 LUFS; resolution and bitrate come from
                    the duration (``plan_family_preview``) and the output size is verified and re-encoded if over
    archival        the master's picture and audio streams byte for byte, sidecars and checksums in a folder (and the HDR master
                    beside it, when the film has one)
    appletv-hdr     HEVC Main10 (hvc1), 10-bit, BT.2020 / ARIB STD-B67 (HLG) at the HDR master's size, CRF 20 capped at 25 Mbps
                    at 1080p (scaled by the pixel count: 100 Mbps at 2160p), AAC 384k, -16 LUFS, true peak <= -1 dBTP. It reads the HDR
                    master (``<stem>.hdr.mp4``, O2), never the SDR one, and an SDR preset never reads the HDR master
    tv-4k-hdr       the file a 4K HDR TV, an Apple TV 4K or an iPhone plays: HEVC Main10 (hvc1), 3840x2160, HLG, CRF 20 capped at an
                    absolute 40 Mbps (streaming size, typically 25 to 35), x265 medium, AAC 384k, -16 LUFS, true peak <= -1 dBTP. It reads
                    the HDR master, needs it to be 2160p (never upscaled) and is the project's ``delivery.auto`` with ``family-preview``
    social-9x16 and social-4x5 (O4): not built yet

Loudness: the audio is decoded from the master, scaled by one linear gain to the preset's integrated target and passed
through the 4x oversampled true-peak limiter in ``src.audio.master`` (the same code the master used, no compressor and
no loudnorm dynamic mode), encoded to AAC, and measured again with ffmpeg ebur128. If the encoded file's true peak is
over the ceiling the limiter ceiling is lowered and the audio is encoded again.

Chapters, tags and the provenance tag come from the master (``-map_metadata`` and ``-map_chapters`` with
``use_metadata_tags``). A master without them gives an output without them; ``movie-maker metadata`` adds them first.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
import tempfile
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from src.core.jobs import job

logger = logging.getLogger(__name__)

MAX_FAMILY_BYTES = 30_000_000        # decimal megabytes: the smaller reading of "30 MB", so it fits either way
FAMILY_SAFETY = 0.92                 # plan for this share of the cap; rate control and the container take the rest
FAMILY_RETRY_SAFETY = 0.97           # a re-encode after an overshoot aims at this share of the cap
FAMILY_MAX_VIDEO_KBPS = 2500         # a short film does not need more than this on a phone
FAMILY_MIN_VIDEO_KBPS = 60           # below this the picture is not worth sending: ask for a shorter cut instead
FAMILY_MAX_ATTEMPTS = 4
FAMILY_MIN_BPP = 0.025               # bits per pixel per frame: the lowest the HEVC encode was judged watchable at (see the report)
FAMILY_LADDER = (720, 576, 540, 432, 360, 288)   # short-side heights tried from the top
FAMILY_FPS_CAP = 30.0
FAMILY_AUDIO_KBPS = 96
FAMILY_AUDIO_KBPS_LOW = 64           # when the picture would otherwise starve (very long films)
LOUDNESS_TOLERANCE_LU = 0.5
PEAK_TOLERANCE_DB = 0.02


class DeliveryError(RuntimeError):
    """A preset could not be produced; the message says why and what to do."""


class PresetNotImplemented(DeliveryError):
    """A named preset that is waiting on another roadmap item."""


@dataclass(frozen=True)
class Preset:
    name: str
    summary: str
    kind: str                       # "transcode" | "archive" | "planned"
    waits_for: str = ""             # roadmap item a planned preset needs
    video_codec: str = ""           # ffmpeg encoder
    short_side: int = 0             # target short side in pixels, never upscaled (family-preview picks its own)
    min_short_side: int = 0         # the master must be at least this big on its short side (youtube-4k: no upscaling to 2160p)
    crf: Optional[int] = None
    maxrate_kbps: Optional[int] = None
    audio_kbps: int = 0
    loudness_i: float = 0.0
    true_peak: float = -1.0
    tag: str = ""                   # video fourcc to force, if any
    max_bytes: Optional[int] = None
    output: str = "sdr709"          # the master the preset reads (``working.OUTPUTS``): "hlg2020" reads <stem>.hdr.mp4
    x265_preset: str = "slow"       # libx265 speed preset of an HDR preset
    scale_maxrate: bool = True      # an HDR preset's ceiling grows with the pixel count above 1080p; False makes ``maxrate_kbps`` the ceiling at every size


PRESETS: Dict[str, Preset] = {p.name: p for p in (
    Preset("youtube-1080", "H.264 high, 1080p, CRF 18 capped at 16 Mbps, AAC 320k, -14 LUFS, true peak at most -1 dBTP",
           "transcode", video_codec="libx264", short_side=1080, crf=18, maxrate_kbps=16000, audio_kbps=320, loudness_i=-14.0),
    Preset("family-preview", "HEVC (hvc1) under 30 MB for the whole film, AAC 96k, -16 LUFS, for a phone",
           "transcode", video_codec="libx265", audio_kbps=FAMILY_AUDIO_KBPS, loudness_i=-16.0, tag="hvc1", max_bytes=MAX_FAMILY_BYTES),
    Preset("archival", "the master's picture and audio streams untouched, plus sidecars and checksums in <stem>.archival/", "archive"),
    Preset("youtube-4k", "H.264 high, 2160p, CRF 16 capped at 45 Mbps, AAC 384k, -14 LUFS, true peak at most -1 dBTP",
           "transcode", video_codec="libx264", short_side=2160, min_short_side=2160, crf=16, maxrate_kbps=45000, audio_kbps=384,
           loudness_i=-14.0),
    Preset("appletv-hdr", "HEVC Main10 (hvc1), HLG BT.2020, CRF 20 capped at 25 Mbps at 1080p, AAC 384k, -16 LUFS, for Apple TV and the iPhone",
           "transcode", video_codec="libx265", crf=20, maxrate_kbps=25000, audio_kbps=384, loudness_i=-16.0, tag="hvc1", output="hlg2020"),
    Preset("tv-4k-hdr", "HEVC Main10 (hvc1), HLG BT.2020, 3840x2160, CRF 20 capped at 40 Mbps, AAC 384k, -16 LUFS, for a 4K HDR TV, Apple TV and the iPhone",
           "transcode", video_codec="libx265", short_side=2160, min_short_side=2160, crf=20, maxrate_kbps=40000, audio_kbps=384, loudness_i=-16.0,
           tag="hvc1", output="hlg2020", x265_preset="medium", scale_maxrate=False),
    Preset("social-9x16", "vertical 9:16 cut for stories and reels", "planned", waits_for="O4 (reframed cuts)"),
    Preset("social-4x5", "4:5 portrait cut for feeds", "planned", waits_for="O4 (reframed cuts)"),
)}
IMPLEMENTED = tuple(n for n, p in PRESETS.items() if p.kind != "planned")


def get_preset(name: str) -> Preset:
    """The preset, or an error that lists the choices. A placeholder raises ``PresetNotImplemented``."""
    p = PRESETS.get(name)
    if p is None:
        raise DeliveryError(f"unknown preset {name!r}; choose from: {', '.join(PRESETS)}")
    if p.kind == "planned":
        raise PresetNotImplemented(f"preset {name!r} is not built yet: it needs {p.waits_for}. Implemented now: {', '.join(IMPLEMENTED)}")
    return p


def output_path(master: Path, preset: str) -> Path:
    """``<stem>.<preset>.mp4`` beside the master; ``archival`` is the folder ``<stem>.archival/``."""
    master = Path(master)
    return master.with_name(f"{master.stem}.archival") if preset == "archival" else master.with_name(f"{master.stem}.{preset}.mp4")


# ------------------------------------------------------------------ size-targeting math

@dataclass(frozen=True)
class FamilyPlan:
    short_side: int
    video_kbps: int
    audio_kbps: int
    target_bytes: int               # what the plan aims at, under the cap by the safety margin
    max_bytes: int

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def _even(x: float) -> int:
    return max(2, int(round(x / 2.0)) * 2)


def output_size(width: int, height: int, short_side: int):
    """(width, height) after scaling the short side down to ``short_side`` (never up), both even."""
    short = min(width, height)
    if short <= short_side:
        return width - width % 2, height - height % 2
    k = short_side / short
    return _even(width * k), _even(height * k)


def total_kbps_for(duration_sec: float, max_bytes: int = MAX_FAMILY_BYTES, safety: float = FAMILY_SAFETY) -> float:
    """Audio plus video kilobits per second that fill ``safety`` of ``max_bytes`` over ``duration_sec``."""
    if duration_sec <= 0:
        raise ValueError("duration must be positive")
    return max_bytes * safety * 8.0 / duration_sec / 1000.0


def plan_family_preview(duration_sec: float, width: int = 1920, height: int = 1080, fps: float = 30.0,
                        max_bytes: int = MAX_FAMILY_BYTES, safety: float = FAMILY_SAFETY) -> FamilyPlan:
    """Resolution and bitrates that fit the whole film under ``max_bytes``.

    Audio takes 96 kbps (64 when the picture would fall under 250 kbps). The rest, capped at 2.5 Mbps, is video. The
    resolution is the tallest rung of the ladder (720 down to 288 on the short side, never above the source) whose
    bits per pixel stay at or above 0.025: a 450 s film gets about 400 kbps and lands on 540p, a 5 minute film on 576p,
    a 3 minute film on 720p. Raises ``DeliveryError`` when the picture would get under 60 kbps."""
    total = total_kbps_for(duration_sec, max_bytes, safety)
    audio = FAMILY_AUDIO_KBPS
    if total - audio < 250:
        audio = FAMILY_AUDIO_KBPS_LOW
    video = int(min(FAMILY_MAX_VIDEO_KBPS, total - audio))
    if video < FAMILY_MIN_VIDEO_KBPS:
        raise DeliveryError(f"{duration_sec:.0f} s leaves {video} kbps for the picture under {max_bytes / 1e6:.0f} MB; "
                            f"the family preview needs a shorter film or a higher cap")
    rate = min(float(fps), FAMILY_FPS_CAP)
    short = min(width, height)
    rungs = [r for r in FAMILY_LADDER if r <= short] or [short]
    chosen = rungs[-1]
    for rung in rungs:
        w, h = output_size(width, height, rung)
        if video * 1000.0 / (w * h * rate) >= FAMILY_MIN_BPP:
            chosen = rung
            break
    return FamilyPlan(short_side=chosen, video_kbps=video, audio_kbps=audio, target_bytes=int(max_bytes * safety), max_bytes=max_bytes)


def retry_video_kbps(current_kbps: int, final_bytes: int, audio_bytes: int, max_bytes: int,
                     safety: float = FAMILY_RETRY_SAFETY) -> int:
    """Video bitrate for the next attempt after a file of ``final_bytes`` came out over the cap. Proportional to what the
    video part actually weighed, aimed at ``safety`` of the cap, with 2 percent more headroom."""
    video_bytes = max(1, final_bytes - audio_bytes)
    room = max(1.0, max_bytes * safety - audio_bytes)
    return int(current_kbps * room / video_bytes * 0.98)


# ------------------------------------------------------------------ probing and running ffmpeg

@dataclass(frozen=True)
class SourceInfo:
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool
    video_codec: str
    transfer: str = ""              # the master's colour_transfer tag ("bt709", "arib-std-b67", ...)


def probe(path: Path) -> SourceInfo:
    exe = shutil.which("ffprobe") or "ffprobe"
    r = subprocess.run([exe, "-v", "error", "-show_entries", "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,color_transfer",
                        "-of", "json", str(path)], capture_output=True, text=True)
    if r.returncode != 0:
        raise DeliveryError(f"ffprobe could not read {path}: {r.stderr.strip()[-300:]}")
    data = json.loads(r.stdout)
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if v is None:
        raise DeliveryError(f"{path} has no video stream")
    num, _, den = str(v.get("r_frame_rate", "30/1")).partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 30.0
    return SourceInfo(float(data["format"]["duration"]), int(v["width"]), int(v["height"]), fps or 30.0,
                      any(s.get("codec_type") == "audio" for s in data["streams"]), v.get("codec_name", ""), v.get("color_transfer", "") or "")


def _run(cmd: Sequence[str]) -> None:
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        raise DeliveryError(f"ffmpeg failed ({r.returncode}): {r.stderr.strip()[-600:]}")


_FF = ["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error"]


# ------------------------------------------------------------------ audio

def encode_audio(master: Path, preset: Preset, work: Path, audio_kbps: Optional[int] = None) -> dict:
    """Loudness-normalised AAC from the master's audio: ``{"file", "input", "output", "steps"}``.

    One linear gain to ``preset.loudness_i`` and the true-peak limiter (``src.audio.master.master``), then AAC. The encoded
    file is measured, and when its true peak is over ``preset.true_peak`` the limiter ceiling is lowered and the audio
    encoded again (AAC overshoots the WAV by a few tenths of a dB)."""
    from src.audio import master as audio_master   # numpy and scipy load only when audio is processed

    work = Path(work)
    kbps = audio_kbps or preset.audio_kbps
    raw = work / "audio_raw.wav"
    _run([*_FF, "-i", master, "-vn", "-map", "0:a:0", "-ac", "2", "-ar", "48000", "-c:a", "pcm_f32le", raw])
    m4a = work / "audio.m4a"
    extra, report, meas = 0.0, None, None
    for attempt in range(3):
        norm = work / "audio_norm.wav"
        report = audio_master.master(raw, norm, target_i=preset.loudness_i, target_tp=preset.true_peak - extra)
        _run([*_FF, "-i", norm, "-c:a", "aac", "-b:a", f"{kbps}k", "-ar", "48000", "-ac", "2", m4a])
        meas = audio_master.measure(m4a)
        over = meas["TP"] - preset.true_peak
        if over <= PEAK_TOLERANCE_DB and abs(meas["I"] - preset.loudness_i) <= LOUDNESS_TOLERANCE_LU:
            break
        if over > PEAK_TOLERANCE_DB:
            extra += over + 0.1
    raw.unlink(missing_ok=True)
    (work / "audio_norm.wav").unlink(missing_ok=True)
    return {"file": m4a, "input": {"I": report["input_I"], "TP": report["input_TP"], "LRA": report["input_LRA"]},
            "encoded": meas, "steps": report["steps"], "kbps": kbps}


# ------------------------------------------------------------------ video

def _vf(src: SourceInfo, short_side: int) -> List[str]:
    """``-vf`` for a downscale to ``short_side`` on the short side; nothing when the source is already that small."""
    if min(src.width, src.height) <= short_side:
        return []
    return ["-vf", f"scale=-2:{short_side}:flags=lanczos" if src.width >= src.height else f"scale={short_side}:-2:flags=lanczos"]


_BT709 = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"]


def hdr_video_args(preset: Preset, src: SourceInfo) -> List[str]:
    """HEVC Main10 arguments of an HDR preset: 10-bit 4:2:0, CRF with a VBV ceiling (scaled by the pixel count above 1080p unless the preset
    fixes it, ``tv-4k-hdr``), the preset's x265 speed, tagged
    BT.2020 / ARIB STD-B67 / BT.2020nc limited range in the stream and the container (``hvc1``), with the alternative transfer
    characteristics SEI BT.2100 asks of an HLG stream."""
    from src.render import hdr

    scale = max(1.0, src.width * src.height / (1920 * 1080)) if preset.scale_maxrate else 1.0
    return hdr.hevc_args(preset.crf, preset.x265_preset, int(round(preset.maxrate_kbps * scale)), src.fps)


def encode_video(master: Path, src: SourceInfo, preset: Preset, out: Path, short_side: int, video_kbps: Optional[int] = None) -> Path:
    """Picture only, to ``out``. YouTube: CRF 18 with a maxrate. Family preview: ABR at ``video_kbps`` with a VBV ceiling. An HDR preset
    (``preset.output``): HEVC Main10 with the master's HLG tags (``hdr_video_args``)."""
    args: List[str] = [*_FF, "-i", master, "-map", "0:v:0", "-an", *_vf(src, short_side)]
    if preset.output != "sdr709":
        _run([*args, *hdr_video_args(preset, src), out])
        return out
    gop = str(max(1, int(round(min(src.fps, 60.0) * 2))))
    if video_kbps is None:
        args += ["-c:v", preset.video_codec, "-preset", "slow", "-crf", str(preset.crf), "-maxrate", f"{preset.maxrate_kbps}k",
                 "-bufsize", f"{preset.maxrate_kbps * 2}k", "-profile:v", "high", "-g", gop, "-bf", "2"]
    else:
        args += ["-c:v", preset.video_codec, "-preset", "medium", "-b:v", f"{video_kbps}k", "-maxrate", f"{int(video_kbps * 1.6)}k",
                 "-bufsize", f"{video_kbps * 3}k", "-g", gop, "-x265-params", "log-level=error"]
        if src.fps > FAMILY_FPS_CAP + 0.01:
            args += ["-r", f"{FAMILY_FPS_CAP:g}"]
    args += ["-pix_fmt", "yuv420p", *_BT709, out]
    _run(args)
    return out


def mux(video: Path, audio: Path, master: Path, out: Path, tag: str = "") -> Path:
    """Stream-copy picture and sound into ``out`` with chapters and tags from the master."""
    cmd = [*_FF, "-i", video, "-i", audio, "-i", master, "-map", "0:v", "-map", "1:a", "-c", "copy",
           "-map_metadata", "2", "-map_chapters", "2", "-movflags", "+faststart+use_metadata_tags"]
    if tag:
        cmd += ["-tag:v", tag]
    _run([*cmd, out])
    return out


# ------------------------------------------------------------------ presets

def _finish(part: Path, out: Path) -> None:
    part.replace(out)


def check_master_size(master: Path, preset: Preset, src: SourceInfo) -> None:
    """A preset with ``min_short_side`` (youtube-4k) refuses a smaller master instead of upscaling it."""
    if min(src.width, src.height) < preset.min_short_side:
        raise DeliveryError(f"{preset.name} needs a master that is {preset.min_short_side}p on its short side and {Path(master).name} is "
                            f"{src.width}x{src.height}: it is never upscaled. Render the film at 3840x2160 "
                            f"(resolution: [3840, 2160] in story.yaml), or deliver youtube-1080.")


def _transcode(master: Path, preset: Preset, out: Path, work: Path, src: SourceInfo, max_bytes: Optional[int], say) -> dict:
    t0 = time.time()
    if not src.has_audio:
        raise DeliveryError(f"{master} has no audio stream; the {preset.name} preset normalises loudness")
    check_master_size(master, preset, src)
    cap = max_bytes if max_bytes is not None else preset.max_bytes
    part = out.with_name(out.stem + ".part" + out.suffix)
    plan = plan_family_preview(src.duration, src.width, src.height, src.fps, cap) if preset.name == "family-preview" else None
    audio = encode_audio(master, preset, work, plan.audio_kbps if plan else None)
    say(f"{preset.name}: audio {audio['encoded']['I']:.1f} LUFS, true peak {audio['encoded']['TP']:.2f} dBTP")
    short = plan.short_side if plan else preset.short_side
    kbps = plan.video_kbps if plan else None
    audio_bytes = Path(audio["file"]).stat().st_size
    attempts: List[dict] = []
    for attempt in range(FAMILY_MAX_ATTEMPTS if plan else 1):
        video = encode_video(master, src, preset, work / "video.mp4", short, kbps)
        mux(video, audio["file"], master, part, preset.tag)
        size = part.stat().st_size
        attempts.append({"video_kbps": kbps, "bytes": size})
        say(f"{preset.name}: attempt {attempt + 1} {size / 1e6:.2f} MB" + (f" at {kbps} kbps" if kbps else ""))
        if cap is None or size <= cap:
            break
        kbps = retry_video_kbps(kbps, size, audio_bytes, cap)
        if kbps < FAMILY_MIN_VIDEO_KBPS:
            part.unlink(missing_ok=True)
            raise DeliveryError(f"could not fit {src.duration:.0f} s under {cap / 1e6:.1f} MB: next attempt would need {kbps} kbps")
    else:
        part.unlink(missing_ok=True)
        raise DeliveryError(f"still over {cap / 1e6:.1f} MB after {FAMILY_MAX_ATTEMPTS} attempts: {attempts}")
    _finish(part, out)
    from src.audio.master import measure

    after = measure(out)
    info = probe(out)
    return {"preset": preset.name, "output": str(out), "bytes": out.stat().st_size, "width": info.width, "height": info.height,
            "video_codec": info.video_codec, "transfer": info.transfer, "duration_sec": round(info.duration, 3),
            "bitrate_kbps": round(out.stat().st_size * 8 / info.duration / 1000, 1), "loudness_I": after["I"],
            "true_peak": after["TP"], "loudness_target": preset.loudness_i, "audio_input": audio["input"],
            "attempts": attempts, "plan": plan.as_dict() if plan else None, "seconds": round(time.time() - t0, 1)}


ARCHIVE_SIDECARS = (".render.json", ".storyboard.json", ".srt", ".vtt", ".youtube.txt")


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _archive(master: Path, out: Path, src: SourceInfo, say) -> dict:
    """The master's bytes, untouched, plus the sidecars that sit beside it and a checksum list.

    This is a copy of the delivery file, not a true archival master: that would come from the intermediate picture. The picture and sound are not re-encoded, so nothing is lost beyond what the
    master already lost."""
    t0 = time.time()
    tmp = out.with_name(out.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        copied = [master.name]
        shutil.copy2(master, tmp / master.name)
        from src.render import hdr
        hdr_side = hdr.master_path(master)
        if hdr_side.is_file():          # the film's HDR master (O2) travels with the SDR one
            shutil.copy2(hdr_side, tmp / hdr_side.name)
            copied.append(hdr_side.name)
        for suffix in ARCHIVE_SIDECARS:
            side = master.with_suffix(suffix)
            if side.is_file():
                shutil.copy2(side, tmp / side.name)
                copied.append(side.name)
        sums = {name: sha256_file(tmp / name) for name in copied}
        if sums[master.name] != sha256_file(master):
            raise DeliveryError("the archival copy of the master does not match the master (checksum)")
        (tmp / "SHA256SUMS").write_text("".join(f"{s}  {n}\n" for n, s in sums.items()), encoding="utf-8")
        (tmp / "ARCHIVE.json").write_text(json.dumps({
            "master": master.name, "streams": "copied untouched from the master", "duration_sec": round(src.duration, 3),
            "resolution": [src.width, src.height], "video_codec": src.video_codec, "files": sums,
            "note": "delivery-file archive (the SDR master and, when the film has one, the HDR master); a true archival master would come from the intermediate picture (v7 P1)"},
            indent=1), encoding="utf-8")
        shutil.rmtree(out, ignore_errors=True)
        tmp.replace(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    size = sum(p.stat().st_size for p in out.iterdir())
    say(f"archival: {len(copied)} files, {size / 1e6:.1f} MB")
    return {"preset": "archival", "output": str(out), "bytes": size, "files": copied, "master_sha256": sums[master.name],
            "seconds": round(time.time() - t0, 1)}


HDR_TRANSFERS = ("arib-std-b67", "smpte2084")


def source_master(master: Path, preset: Preset, hdr_master: Optional[Path] = None) -> Path:
    """The file a preset reads: ``master`` (the SDR master) for an SDR preset, the HDR master beside it (``<stem>.hdr.mp4``, or
    ``hdr_master``) for one whose ``output`` is HDR. Raises ``DeliveryError`` when it is missing."""
    if preset.output == "sdr709":
        return Path(master)
    from src.render import hdr
    src = Path(hdr_master) if hdr_master else hdr.master_path(master)
    if not src.is_file():
        raise DeliveryError(f"{preset.name} reads the HDR master and {src} does not exist: render the film with `outputs: [sdr709, {preset.output}]` in story.yaml")
    return src


def check_master_output(path: Path, preset: Preset, src: SourceInfo) -> None:
    """An HDR preset needs a master tagged HDR and an SDR preset one that is not: an SDR file cut from an HLG master would carry
    BT.709 tags over HLG pictures (washed out everywhere), an HDR preset cut from an SDR master would be SDR in an HDR box."""
    is_hdr = src.transfer in HDR_TRANSFERS
    if preset.output != "sdr709" and not is_hdr:
        raise DeliveryError(f"{preset.name} needs an HDR master and {Path(path).name} is tagged {src.transfer or 'untagged'} (not HLG or PQ)")
    if preset.output == "sdr709" and is_hdr:
        raise DeliveryError(f"{preset.name} is an SDR preset and {Path(path).name} is tagged {src.transfer}: pass the SDR master")


def deliver(master: Path, presets: Iterable[str], force: bool = False, max_bytes: Optional[int] = None,
            say: Callable[[str], None] = lambda m: logger.info(m), slots: bool = False, hdr_master: Optional[Path] = None) -> List[dict]:
    """Encode each preset from ``master`` (the SDR master; an HDR preset reads the HDR master beside it, ``hdr_master`` to name another).
    Raises before any work if a preset is unknown, planned, or its output exists (without ``force``). ``max_bytes`` overrides the
    family preview's cap (used for short test films). ``slots`` takes a CPU slot from the job scheduler around each encode."""
    master = Path(master)
    names = list(dict.fromkeys(presets))
    if not names:
        raise DeliveryError("no preset given")
    chosen = [get_preset(n) for n in names]
    if not master.is_file():
        raise DeliveryError(f"master not found: {master}")
    outs = {p.name: output_path(master, p.name) for p in chosen}
    for n, o in outs.items():
        if o.resolve() == master.resolve():
            raise DeliveryError("output must differ from the master")
        if o.exists() and not force:
            raise DeliveryError(f"{o} exists (pass --force to replace it)")
    src = probe(master)
    reads = {p.name: source_master(master, p, hdr_master) for p in chosen}
    infos = {p.name: (src if reads[p.name] == master else probe(reads[p.name])) for p in chosen}
    for p in chosen:
        if p.kind != "archive":
            check_master_output(reads[p.name], p, infos[p.name])
        check_master_size(reads[p.name], p, infos[p.name])   # before any work, so a refused preset does not follow finished ones
    results = []
    for p in chosen:
        out = outs[p.name]
        with (job("ffmpeg", description=f"deliver {p.name} {master.name}") if slots else nullcontext()):
            if p.kind == "archive":
                results.append(_archive(master, out, src, say))
                continue
            work = Path(tempfile.mkdtemp(prefix=f".deliver_{p.name}_", dir=out.parent))
            try:
                results.append(_transcode(reads[p.name], p, out, work, infos[p.name], max_bytes if p.name == "family-preview" else None, say))
            finally:
                shutil.rmtree(work, ignore_errors=True)
                out.with_name(out.stem + ".part" + out.suffix).unlink(missing_ok=True)
    return results


# ------------------------------------------------------------------ render hook (Q7)

def notify_render_finished(result: dict) -> None:
    """Point at the phone preview when a render finishes. Decided 2026-10-07 (roadmap question Q1): the preview and the
    finished notice reach the owner's phone through the Claude app, where the agent driving the render sends the file.
    Nothing here uploads or messages anyone: it logs one ``READY FOR PHONE:`` line per family-preview file listed under
    ``"delivery"`` in the result, which the agent looks for (see the movie-maker skill)."""
    for r in result.get("delivery") or []:
        if r.get("preset") == "family-preview" and r.get("output"):
            logger.info("READY FOR PHONE: %s (%.1f MB)", r["output"], (r.get("bytes") or 0) / 1e6)


def deliver_auto(manifest, master: Path, say: Callable[[str], None] = lambda m: None, skip: Iterable[str] = ()) -> List[dict]:
    """The presets named in the manifest's ``delivery: {auto: [...]}``, encoded from the finished master. A failure is
    reported in the returned list and never costs the render. ``skip`` names presets not to make (the HDR ones, when the HDR master
    failed its QA): each is listed with the reason instead."""
    skipped = set(skip)
    names = [n for n in (getattr(getattr(manifest, "delivery", None), "auto", []) or []) if n not in skipped]
    left_out = [{"preset": n, "skipped": "the HDR master failed its film QA"} for n in dict.fromkeys(skipped)
                if n in (getattr(getattr(manifest, "delivery", None), "auto", []) or [])]
    for r in left_out:
        say(f"delivery {r['preset']}: skipped, {r['skipped']}")
    if not names:
        return left_out
    try:
        results = deliver(master, names, force=True, say=say, slots=True)
    except Exception as e:  # noqa: BLE001  the film is already rendered; a preview problem is reported, not raised
        say(f"WARNING: delivery presets {names} failed: {e}")
        return [{"preset": ",".join(names), "error": str(e)}, *left_out]
    for r in results:
        say(f"delivery {r['preset']}: {r['output']} ({r['bytes'] / 1e6:.1f} MB)")
    return [*results, *left_out]
