#!/usr/bin/env python3
# Vendored copies (for example movie-maker scripts/validate_master.py) must stay byte-identical. Edit the canonical file, then re-copy.
"""Validate a finished video master against a delivery spec. Generic: stdlib and ffmpeg only.

    validate_master.py VIDEO [--spec spec.json] [--out-dir DIR] [--contact-interval 10]
                       [--frames 12.5,60,301] [--json report.json] [--md report.md]

Checks (each reported pass/fail against the spec):
  streams     codec, size, frame rate, pixel format, colour tags, audio codec, rate, channels
  duration    against a target with a percentage tolerance
  loudness    EBU R128 integrated loudness, loudness range and true peak (ffmpeg ebur128)
  black       black-frame intervals, total black seconds, black at the very start or end
  silence     silent intervals longer than a threshold
  hdr         HDR transfer (PQ or HLG) in a master that should be SDR
  rotation    stored vs displayed orientation (side data and rotate tags) against the spec orientation
Artifacts: a contact sheet (one frame every N seconds) and frame grabs at the given timestamps.

Spec: JSON merged over DEFAULT_SPEC (a web 1080p30 delivery preset). Set any key to null to skip that
check, e.g. {"video": {"width": null, "height": null, "fps": null}, "duration": {"target_sec": 300}}.

Source sanity (portrait clips rendered sideways is a known failure):
    validate_master.py --sources clip1.mov clip2.mp4 ...
prints stored size, rotation, displayed size and orientation for each source and flags non-zero
rotation, so the edit can be compared against the footage. This mode needs no master.

Exit status 0 when every check passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_SPEC = {
    "video": {"codec": "h264", "width": 1920, "height": 1080, "fps": 30.0, "pix_fmt": "yuv420p",
              "color_primaries": "bt709", "color_transfer": "bt709", "color_space": "bt709",
              "orientation": "landscape", "max_rotation": 0},
    "audio": {"codec": "aac", "sample_rate": 48000, "channels": 2, "min_bitrate": 256000},
    "duration": {"target_sec": None, "tolerance_pct": 2.0},
    "loudness": {"integrated": -16.0, "integrated_tol": 0.5, "true_peak_max": -1.0, "lra_max": 12.0},
    "black": {"max_total_sec": 12.0, "pix_th": 0.10, "min_len_sec": 0.4, "allow_start_sec": 6.0, "allow_end_sec": 8.0, "max_mid_sec": 2.0},
    "silence": {"noise_db": -50.0, "min_len_sec": 2.0, "max_total_sec": 3.0},
}


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def probe(path):
    r = run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)])
    if r.returncode:
        raise SystemExit(f"ffprobe failed: {r.stderr}")
    return json.loads(r.stdout)


def frame_rate(s):
    try:
        a, b = s.get("avg_frame_rate", "0/1").split("/")
        return float(a) / float(b)
    except Exception:
        return 0.0


HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}


def rotation_of(stream):
    """Display rotation in degrees (counter-clockwise, as ffprobe reports it) from side data or the legacy tag."""
    for sd in stream.get("side_data_list", []) or []:
        if "rotation" in sd:
            try:
                return int(round(float(sd["rotation"])))
            except (TypeError, ValueError):
                pass
    try:
        return int(round(float((stream.get("tags") or {}).get("rotate", 0))))
    except (TypeError, ValueError):
        return 0


def displayed_size(stream):
    w, h = int(stream.get("width", 0) or 0), int(stream.get("height", 0) or 0)
    return (h, w) if abs(rotation_of(stream)) % 180 == 90 else (w, h)


def orientation(w, h):
    return "square" if w == h else ("landscape" if w > h else "portrait")


def source_report(paths):
    rows = []
    for p in paths:
        info = probe(p)
        vs = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
        if not vs:
            rows.append({"path": str(p), "error": "no video stream"})
            continue
        dw, dh = displayed_size(vs)
        rows.append({"path": str(p), "stored": f"{vs.get('width')}x{vs.get('height')}", "rotation": rotation_of(vs),
                     "displayed": f"{dw}x{dh}", "orientation": orientation(dw, dh),
                     "transfer": vs.get("color_transfer"), "hdr": vs.get("color_transfer") in HDR_TRANSFERS})
    return rows


def loudness(path):
    r = run(["ffmpeg", "-nostats", "-nostdin", "-i", str(path), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"])
    tail = r.stderr[r.stderr.rfind("Summary:"):]
    def grab(pat):
        m = re.search(pat, tail)
        return float(m.group(1)) if m else None
    return {"I": grab(r"I:\s+(-?[\d.]+)\s+LUFS"), "LRA": grab(r"LRA:\s+(-?[\d.]+)\s+LU"), "TP": grab(r"Peak:\s+(-?[\d.]+)\s+dBFS")}


def black_intervals(path, pix_th, min_len):
    r = run(["ffmpeg", "-nostats", "-nostdin", "-i", str(path), "-an", "-vf", f"blackdetect=d={min_len}:pix_th={pix_th}", "-f", "null", "-"])
    return [(float(a), float(b)) for a, b in re.findall(r"black_start:([\d.]+)\s+black_end:([\d.]+)", r.stderr)]


def silence_intervals(path, noise_db, min_len):
    r = run(["ffmpeg", "-nostats", "-nostdin", "-i", str(path), "-vn", "-af", f"silencedetect=n={noise_db}dB:d={min_len}", "-f", "null", "-"])
    starts = [float(x) for x in re.findall(r"silence_start:\s*(-?[\d.]+)", r.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*(-?[\d.]+)", r.stderr)]
    return list(zip(starts, ends + [None] * (len(starts) - len(ends))))


def contact_sheet(path, out, interval, duration, cols=8, cell=240):
    n = max(1, int(duration // interval))
    rows = (n + cols - 1) // cols
    r = run(["ffmpeg", "-y", "-nostdin", "-v", "error", "-i", str(path), "-vf",
             f"fps=1/{interval},scale={cell}:-1,tile={cols}x{rows}", "-frames:v", "1", str(out)])
    return str(out) if r.returncode == 0 else None


def grab(path, t, out):
    r = run(["ffmpeg", "-y", "-nostdin", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1", "-q:v", "2", str(out)])
    return str(out) if r.returncode == 0 else None


def check(name, ok, detail):
    return {"name": name, "pass": bool(ok), "detail": detail}


def validate(video, spec, out_dir, interval, frames):
    video, out_dir = Path(video), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = probe(video)
    vs = next((s for s in info["streams"] if s["codec_type"] == "video"), {})
    as_ = next((s for s in info["streams"] if s["codec_type"] == "audio"), {})
    dur = float(info["format"].get("duration", 0))
    checks = []
    sv, sa = spec["video"], spec["audio"]
    def want(key, label, got, ok=None):
        exp = sv.get(key)
        if exp is None:
            return
        checks.append(check(label, (got == exp) if ok is None else ok(exp), got))
    want("codec", "video codec", vs.get("codec_name"))
    if sv.get("width") is not None and sv.get("height") is not None:
        checks.append(check("video size", (vs.get("width"), vs.get("height")) == (sv["width"], sv["height"]), f"{vs.get('width')}x{vs.get('height')}"))
    if sv.get("fps") is not None:
        checks.append(check("frame rate", abs(frame_rate(vs) - sv["fps"]) < 0.01, f"{frame_rate(vs):.3f}"))
    want("pix_fmt", "pixel format", vs.get("pix_fmt"))
    for k in ("color_primaries", "color_transfer", "color_space"):
        want(k, f"tag {k}", vs.get(k))
    if vs.get("color_transfer") in HDR_TRANSFERS and sv.get("color_transfer") not in HDR_TRANSFERS:
        checks.append(check("hdr leak", False, f"master carries {vs.get('color_transfer')} but the spec expects SDR (tone-map before delivery)"))
    rot = rotation_of(vs)
    dw, dh = displayed_size(vs)
    if sv.get("max_rotation") is not None:
        checks.append(check("rotation", abs(rot) <= sv["max_rotation"], f"rotation {rot} deg, stored {vs.get('width')}x{vs.get('height')}, displayed {dw}x{dh}"))
    if sv.get("orientation"):
        checks.append(check("orientation", orientation(dw, dh) == sv["orientation"], f"displayed {dw}x{dh} is {orientation(dw, dh)}"))
    if sa.get("codec") is not None:
        checks.append(check("audio codec", as_.get("codec_name") == sa["codec"], as_.get("codec_name")))
    if sa.get("sample_rate") is not None:
        checks.append(check("audio rate", int(as_.get("sample_rate", 0)) == sa["sample_rate"], as_.get("sample_rate")))
    if sa.get("channels") is not None:
        checks.append(check("audio channels", int(as_.get("channels", 0)) == sa["channels"], as_.get("channels")))
    br = int(as_.get("bit_rate", 0) or 0)
    if sa.get("min_bitrate") is not None:
        checks.append(check("audio bitrate", br >= sa["min_bitrate"], br))
    sd = spec["duration"]
    if sd.get("target_sec"):
        dev = abs(dur - sd["target_sec"]) / sd["target_sec"] * 100
        checks.append(check("duration", dev <= sd["tolerance_pct"], f"{dur:.2f}s vs {sd['target_sec']}s ({dev:.2f}%)"))
    else:
        checks.append(check("duration", dur > 0, f"{dur:.2f}s"))
    sl = spec["loudness"]
    ld = loudness(video)
    checks.append(check("integrated loudness", ld["I"] is not None and abs(ld["I"] - sl["integrated"]) <= sl["integrated_tol"], f"{ld['I']} LUFS"))
    checks.append(check("true peak", ld["TP"] is not None and ld["TP"] <= sl["true_peak_max"], f"{ld['TP']} dBFS"))
    checks.append(check("loudness range", ld["LRA"] is not None and ld["LRA"] <= sl["lra_max"], f"{ld['LRA']} LU"))
    sb = spec["black"]
    blacks = black_intervals(video, sb["pix_th"], sb["min_len_sec"])
    total_black = sum(b - a for a, b in blacks)
    bad_start = [x for x in blacks if x[0] < 0.01 and x[1] > sb["allow_start_sec"]]
    bad_end = [x for x in blacks if x[1] >= dur - 0.2 and dur - x[0] > sb["allow_end_sec"]]
    mid = [x for x in blacks if x[0] >= sb["allow_start_sec"] and x[1] < dur - 0.2 and x[1] - x[0] > sb["max_mid_sec"]]
    checks.append(check("black frames", total_black <= sb["max_total_sec"] and not bad_start and not bad_end and not mid,
                        f"{len(blacks)} intervals, {total_black:.1f}s total: {[(round(a, 1), round(b, 1)) for a, b in blacks]}"))
    ss = spec["silence"]
    sil = silence_intervals(video, ss["noise_db"], ss["min_len_sec"])
    total_sil = sum(((e if e is not None else dur) - s) for s, e in sil)
    checks.append(check("silence", total_sil <= ss["max_total_sec"], f"{len(sil)} intervals, {total_sil:.1f}s: {[(round(s, 1), None if e is None else round(e, 1)) for s, e in sil]}"))

    artifacts = {"contact_sheet": contact_sheet(video, out_dir / "contact_sheet.jpg", interval, dur), "frames": {}}
    for t in frames:
        artifacts["frames"][f"{t:.2f}"] = grab(video, t, out_dir / f"frame_{t:08.2f}.jpg")
    return {
        "video": str(video), "duration_sec": dur, "streams": {"video": vs, "audio": as_}, "rotation_deg": rot, "displayed_size": [dw, dh], "loudness": ld,
        "black": blacks, "silence": sil, "checks": checks, "artifacts": artifacts,
        "pass": all(c["pass"] for c in checks), "spec": spec,
    }


def to_markdown(rep):
    lines = [f"# Master validation: {Path(rep['video']).name}", "", f"Result: **{'PASS' if rep['pass'] else 'FAIL'}**  duration {rep['duration_sec']:.2f}s", "",
             "| Check | Result | Detail |", "|---|---|---|"]
    for c in rep["checks"]:
        lines.append(f"| {c['name']} | {'pass' if c['pass'] else 'FAIL'} | {c['detail']} |")
    lines += ["", f"Contact sheet: `{rep['artifacts']['contact_sheet']}`", ""]
    for t, p in rep["artifacts"]["frames"].items():
        lines.append(f"- frame at {t}s: `{p}`")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?")
    ap.add_argument("--sources", nargs="+", help="source clips to check for rotation and orientation (no master needed)")
    ap.add_argument("--spec", help="JSON spec merged over the defaults")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--contact-interval", type=float, default=10.0)
    ap.add_argument("--frames", default="", help="comma separated timestamps in seconds")
    ap.add_argument("--json", dest="json_out")
    ap.add_argument("--md", dest="md_out")
    a = ap.parse_args(argv)
    if a.sources:
        rows = source_report(a.sources)
        for r in rows:
            flag = "" if r.get("rotation", 0) == 0 else "  <-- rotated: confirm the edit shows it upright"
            print(json.dumps(r) + flag)
        return 0
    if not a.video:
        ap.error("VIDEO is required unless --sources is used")
    spec = merge(DEFAULT_SPEC, json.loads(Path(a.spec).read_text()) if a.spec else {})
    out_dir = Path(a.out_dir) if a.out_dir else Path(a.video).with_suffix("").parent / (Path(a.video).stem + "_qa")
    frames = [float(x) for x in a.frames.split(",") if x.strip()]
    rep = validate(a.video, spec, out_dir, a.contact_interval, frames)
    (Path(a.json_out) if a.json_out else out_dir / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    md = to_markdown(rep)
    (Path(a.md_out) if a.md_out else out_dir / "report.md").write_text(md)
    print(md)
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
