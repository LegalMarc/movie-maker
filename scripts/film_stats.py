#!/usr/bin/env python3
"""Statistics of a rendered storyboard: shots, pacing, video share, screen time by camera, breathing windows
against narration, ambience and native-audio coverage. Usage: film_stats.py STORYBOARD.json RENDER.json [story.yaml]"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.core.models import NarrativeStoryboard  # noqa: E402
from src.director import layout as L  # noqa: E402


def main(sb_path, render_path, manifest_path=None):
    sb = NarrativeStoryboard.model_validate_json(Path(sb_path).read_text())
    rj = json.loads(Path(render_path).read_text())
    clips = list(L.all_clips(sb))
    total = sum(c.duration_sec for c in clips)
    out = {"duration_sec": sb.actual_duration_sec, "shots": len(clips),
           "mean_shot_sec": round(total / len(clips), 2),
           "video_share_of_screen_time": round(sum(c.duration_sec for c in clips if c.media_type.value == "video") / total, 3)}
    cam = Counter()
    for c in clips:
        cam[c.camera_model or "unknown"] += c.duration_sec
    out["screen_time_by_camera"] = {k: round(v / total, 3) for k, v in cam.items()}
    out["shots_by_section"] = {"cold_open": len(sb.cold_open), "chapters": sum(len(c.clips) for c in sb.chapters), "reprise": len(sb.reprise)}
    spans = {c: (a, b) for c, a, b in L.chapter_spans(sb)}
    win = {c: (a, b) for c, a, b in L.breathing_windows(sb)}
    per = []
    for chap in sb.chapters:
        cid = chap.chapter_id
        vo = chap.voiceover
        vo_end = (vo.timeline_start_sec + vo.duration_sec) if vo else None
        b = [x for x in chap.clips if x.is_breathing][0]
        per.append({"chapter": cid, "breathing_window_sec": round(win[cid][1] - win[cid][0], 2), "breathing_shot_sec": b.duration_sec,
                    "vo_ends": None if vo_end is None else round(vo_end, 2), "window_starts": round(win[cid][0], 2),
                    "vo_clear_of_window": vo_end is None or vo_end <= win[cid][0],
                    "ambience": rj["audio"]["ambience"].get(cid, {}).get("borrowed_from", "own") if not rj["audio"]["ambience"].get(cid, {}).get("own") else "own"})
    out["chapters"] = per
    out["native_clip_audio_tracks"] = rj["audio"]["clip_audio"]
    out["master"] = rj["master"]
    if manifest_path:
        from src.core.manifest import ProjectManifest
        m = ProjectManifest.load(manifest_path)
        out["excluded_in_cut"] = [c.asset_id for c in clips if m.is_excluded(c.asset_id)]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
