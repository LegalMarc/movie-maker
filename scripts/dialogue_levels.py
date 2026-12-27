#!/usr/bin/env python3
"""Measure how loud the featured clip dialogue is in the finished master against the narration and the music-only passages.

    .venv/bin/python scripts/dialogue_levels.py data/outputs/<name>.mp4 data/outputs/<name>.storyboard.json [--json out.json]

For every dialogue feature: integrated loudness (ebur128, LUFS) over the shot, the same over the nearest narration window
of its chapter and over the chapter's narration-free breathing shot (music and ambience only), and the differences.
Also reports the music duck the mixer applied (cache/render/<project>/mix.envelope.json) at each dialogue region.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.models import NarrativeStoryboard  # noqa: E402
from src.director import layout as L  # noqa: E402


def lufs(video: str, start: float, dur: float):
    r = subprocess.run(["ffmpeg", "-nostats", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", video, "-vn", "-af", "ebur128=peak=true",
                        "-f", "null", "-"], capture_output=True, text=True)
    m = re.search(r"Integrated loudness:\s*\n\s*I:\s*(-?[\d.]+) LUFS", r.stderr)
    return float(m.group(1)) if m else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("storyboard")
    ap.add_argument("--json")
    a = ap.parse_args()
    sb = NarrativeStoryboard.model_validate_json(Path(a.storyboard).read_text())
    st = L.segment_starts(sb)
    wins = {w[0]: w for w in L.breathing_windows(sb)}
    rows = []
    for chap in sb.chapters:
        vo = chap.voiceover
        for c in chap.clips:
            if not c.dialogue_feature:
                continue
            s = st[f"clip:{c.clip_id}"]
            d = lufs(a.video, s + 0.3, max(1.0, c.duration_sec - 0.6))
            narr = None
            if vo is not None and vo.sentences:
                v0 = vo.timeline_start_sec
                ss = [x for x in vo.sentences if (v0 + x.start_sec) > s + c.duration_sec]
                if ss:
                    x = ss[min(1, len(ss) - 1)]
                    narr = lufs(a.video, v0 + x.start_sec, max(1.0, x.end_sec - x.start_sec))
            b = wins.get(chap.chapter_id)
            music = lufs(a.video, b[1] + 0.3, max(1.0, b[2] - b[1] - 0.6)) if b else None
            rows.append({"chapter": chap.chapter_id, "asset": c.asset_id, "start": round(s, 1), "dur": round(c.duration_sec, 1),
                         "dialogue_lufs": d, "narration_lufs": narr, "music_only_lufs": music,
                         "vs_narration_db": None if d is None or narr is None else round(d - narr, 1),
                         "vs_music_db": None if d is None or music is None else round(d - music, 1), "text": c.dialogue_text})
    for r in rows:
        print(f"{r['start']:7.1f} {r['asset']:<14} dialogue {r['dialogue_lufs']} narration {r['narration_lufs']} music-only {r['music_only_lufs']}"
              f"  d-narr {r['vs_narration_db']} d-music {r['vs_music_db']}")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
