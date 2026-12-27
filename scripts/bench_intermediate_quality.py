#!/usr/bin/env python
"""Quality of a ProRes profile at 4K through the real chain and the delivery encode.

A few seconds of one source clip go through the three generations a frame has in a render (mezzanine -> shot -> join group with the
finishing look) at each profile, then through the master encode (x264 for the SDR master, x265 Main10 for the HDR one). Every file is
compared on luma (PSNR and SSIM) with the **truth**: the same graded frames written lossless (FFV1, 10-bit 4:2:2), so the numbers say what
each profile costs in the finished master, and the master encode's own loss is the floor they are read against.

    python scripts/bench_intermediate_quality.py --source data/inputs/media/IMG_1172.MOV --start 2 --seconds 3 \
        --scratch /path/to/scratch --profiles hq,standard,lt,proxy --outputs sdr709,hlg2020

Scratch holds a few GB while it runs and is emptied file by file; ``--keep`` leaves it. Never renders a film; writes nothing outside
``--scratch`` (the colour tables come from, and are written to, ``assets/luts`` as in a render).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The reference every profile is measured against: the graded frames written lossless (FFV1, 10-bit 4:2:2). ProRes 4444 XQ was tried and is
# itself 55 dB from the frames on this material, which hides the difference between the profiles. ``-c`` rather than ``-c:v``: FFV1 is a
# measuring tool of this script, not an encoder the render needs, so it is not one of ``doctor.REQUIRED_FFMPEG_ENCODERS``.
TRUTH_ARGS = ["-c", "ffv1", "-level", "3", "-pix_fmt", "yuv422p10le"]
sys.path.insert(0, str(ROOT))

from src.render import assembler, color, intermediate, joins, mezzanine  # noqa: E402
from src.render.transitions import Segment  # noqa: E402


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd[:6]))} ...\n{r.stderr[-1500:]}")
    return r.stderr


def _luma_frames(path: Path, width: int, height: int):
    """The luma plane of every frame of ``path`` as 10-bit integers (an 8-bit master is shifted to 10 bits, nothing else), one array per frame."""
    import numpy as np

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path), "-vf", "format=yuv444p10le", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = width * height * 2
    try:
        while True:
            buf = proc.stdout.read(3 * n)      # three planes; the first is luma, at the master's own levels (a gray format would rescale the range)
            if len(buf) < 3 * n:
                break
            yield np.frombuffer(buf[:n], dtype="<u2").reshape(height, width)
    finally:
        proc.stdout.close()
        proc.wait()


def _ssim(a, b, win: int = 7):
    """Mean structural similarity of two luma frames (uniform window, the usual constants for a 10-bit range)."""
    import numpy as np
    from scipy.ndimage import uniform_filter

    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * 1023) ** 2, (0.03 * 1023) ** 2
    ma, mb = uniform_filter(a, win), uniform_filter(b, win)
    saa, sbb, sab = uniform_filter(a * a, win) - ma * ma, uniform_filter(b * b, win) - mb * mb, uniform_filter(a * b, win) - ma * mb
    return float((((2 * ma * mb + c1) * (2 * sab + c2)) / ((ma * ma + mb * mb + c1) * (saa + sbb + c2))).mean())


def metrics(test: Path, truth: Path, width: int = 3840, height: int = 2160, psnr_every: int = 3, ssim_every: int = 15) -> dict:
    """Luma PSNR (dB, from the mean squared error of every ``psnr_every``-th frame) and SSIM (every ``ssim_every``-th frame) of ``test``
    against ``truth``."""
    import numpy as np

    se, count, ssims = 0.0, 0, []
    for i, (x, y) in enumerate(zip(_luma_frames(test, width, height), _luma_frames(truth, width, height))):
        if i % psnr_every == 0:
            d = x.astype(np.int32) - y.astype(np.int32)
            se += float((d.astype(np.int64) ** 2).sum())
            count += d.size
        if i % ssim_every == 0:
            ssims.append(_ssim(x, y))
    mse = se / max(count, 1)
    return {"psnr_y": round(10 * math.log10(1023 ** 2 / mse), 2) if mse > 0 else float("inf"), "ssim_y": round(float(np.mean(ssims)), 4) if ssims else None}


def graded_source_args(src: Path, start: float, seconds: float, hlg: bool, size, output: str, pix_fmt: str):
    grade = color.video_grade_filter(hlg, size=size, look=color.DEFAULT_LOOK, pix_fmt=pix_fmt, output=output)
    return ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *mezzanine.decode_args(), "-noautorotate", "-ss", f"{start:.3f}", "-t", f"{seconds:.3f}",
            "-i", str(src), "-vf", grade, "-map", "0:v:0", "-an", "-sn", "-dn", "-fps_mode", "passthrough",
            "-enc_time_base:v", "demux", "-video_track_timescale", "600"]      # the mezzanine's own time stamps, so frames pair one to one


def master_encode(group: Path, out: Path, asm, hdr: bool, fps: int) -> Path:
    """The master encode of ``assembler.final_encode`` (same arguments) of one group file."""
    maxrate = assembler.final_maxrate_kbps(asm.width, asm.height)
    if hdr:
        enc = ["-vf", f"format=yuv420p10le,{asm._tags().setparams()}", *assembler.hdr_master_args(asm.width, asm.height, fps)]
    else:
        enc = ["-vf", "format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", str(assembler.FINAL_CRF), "-maxrate", f"{maxrate}k",
               "-bufsize", f"{2 * maxrate}k", "-profile:v", "high", "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709",
               "-colorspace", "bt709", "-color_range", "tv"]
    run(["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(group), *enc, "-r", str(fps), "-an", str(out)])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--start", type=float, default=2.0)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--profiles", default="hq,standard,lt,proxy")
    ap.add_argument("--outputs", default="sdr709,hlg2020")
    ap.add_argument("--size", default="3840x2160")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()

    scratch = Path(a.scratch).expanduser().resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    w, h = (int(x) for x in a.size.split("x"))
    fps = 30
    src = Path(a.source)
    hlg = color.is_hlg(src)
    encoder = intermediate._select("hq").encoder
    report = {"source": src.name, "seconds": a.seconds, "size": [w, h], "encoder": encoder, "results": {}}
    for output in a.outputs.split(","):
        hdr = color.W.OUTPUTS[output].hdr
        asm = assembler.VideoAssembler(scratch / "cache", scratch / "out", width=w, height=h, fps=fps, output=output)
        finishing = asm._finishing()
        truth = scratch / f"truth_{output}.mov"
        pix = intermediate.PIX_FMT
        t0 = time.time()
        run([*graded_source_args(src, a.start, a.seconds, hlg, (w, h), output, pix), *TRUTH_ARGS, str(truth)])
        # The group look (vignette and grain) applied to the truth at HQ: what every profile's group is compared with. The master encode of
        # it is the floor, what the master encode alone costs when the intermediates lose nothing.
        ftruth = scratch / "ftruth.mov"
        n_frames = int(round(a.seconds * fps))
        ref_codec = intermediate.Codec(encoder, "hq", output=output)
        joins.render_group(joins.Group(0, 1, 0, n_frames, (Segment(truth, a.seconds, "shot", None),), (), (), 0.0, 0.0), ftruth, ref_codec, finishing)
        floor = master_encode(ftruth, scratch / f"floor_{output}.mp4", asm, hdr, fps)
        res = {"truth_mb": round(truth.stat().st_size / 1e6, 1),
               "master_encode_alone": {**metrics(floor, ftruth), "mbps": round(floor.stat().st_size * 8 / a.seconds / 1e6, 1)}}
        floor.unlink()
        for prof in a.profiles.split(","):
            profs = prof.split("/") * 3 if "/" not in prof else prof.split("/")       # "standard", or "mezzanine/shot/group" as "standard/standard/lt"
            c1, c2, codec = (intermediate.Codec(encoder, pr, output=output) for pr in profs[:3])
            m1, s2 = scratch / "m.mov", scratch / "s.mov"
            run([*graded_source_args(src, a.start, a.seconds, hlg, (w, h), output, pix), *c1.encode_args(), str(m1)])
            run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-noautorotate", "-i", str(m1), "-vf", f"fps={fps}:start_time=0,{c2.format_filter()}",
                 "-an", "-r", str(fps), *c2.encode_args(), str(s2)])
            seg = Segment(s2, a.seconds, "shot", None)
            grp = joins.Group(0, 1, 0, n_frames, (seg,), (), (), 0.0, 0.0)
            g3 = scratch / "g.mov"
            joins.render_group(grp, g3, codec, finishing)
            r = {"mb_per_s": round(g3.stat().st_size / 1e6 / a.seconds, 1),
                 "gen1": metrics(m1, truth), "gen2": metrics(s2, truth), "gen3": metrics(g3, ftruth)}
            mp4 = master_encode(g3, scratch / "d.mp4", asm, hdr, fps)
            r["master"] = {**metrics(mp4, ftruth), "mbps": round(mp4.stat().st_size * 8 / a.seconds / 1e6, 1)}
            for p in (m1, s2, g3, mp4):
                p.unlink(missing_ok=True)
            res[prof] = r
            print(json.dumps({output: {prof: r}}), flush=True)
        report["results"][output] = {**res, "seconds": round(time.time() - t0)}
        truth.unlink(missing_ok=True)
        ftruth.unlink(missing_ok=True)
    print(json.dumps(report, indent=1))
    if not a.keep:
        shutil.rmtree(scratch, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
