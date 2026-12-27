"""A tiny fake project (manifest, storyboard, render JSON, media) for tests and demos of the editorial tools."""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path
from typing import Dict, List

import yaml

SCRIPT_1 = "We landed on Ilha Verde in the morning. Alex and I walked to Lago Azul before lunch."
SCRIPT_2 = "The tea grows on a hillside. It tastes of rain."


def _clip(cid: str, path: Path, mtype: str, start: float, dur: float, section: str, camera: str, src_in=0.0, src_out=None, kind=None, breathing=False, motion="static") -> dict:
    return {"clip_id": f"clip_{cid}", "asset_id": cid, "source_path": str(path), "media_type": mtype, "source_in_sec": src_in,
            "source_out_sec": src_out if src_out is not None else src_in + dur, "timeline_start_sec": start, "duration_sec": dur,
            "motion_effect": motion, "duck_music": False, "audio_duck_amount_db": -14.0, "caption": "A caption",
            "lower_third_text": None, "shot_kind": kind or ("video" if mtype == "video" else "pano"), "is_breathing": breathing,
            "transition_in": "cut", "section": section, "camera_model": camera}


def make_project(root: Path, with_media: bool = False) -> Dict[str, Path]:
    """Create ``root/projects/demo`` (story.yaml) and ``root/out`` (storyboard + render JSON). Returns the paths."""
    proj = root / "projects" / "demo"
    out = root / "out"
    media = root / "media"
    for d in (proj, out, media):
        d.mkdir(parents=True, exist_ok=True)
    story = {"title": "Demo", "project_id": "demo", "people": {"Cam A": "Sam", "Cam B": "Alex"}, "pronunciations": {"Alex": "Allex"},
             "forbidden_spellings": ["Mork"], "output_filename": "demo.mp4",
             "chapters": [{"id": "ch1", "name": "One", "center": {"lat": 32.7, "lon": -16.6}, "match": {"anything": True}, "script": SCRIPT_1}]}
    (proj / "story.yaml").write_text(yaml.safe_dump(story, allow_unicode=True), encoding="utf-8")
    paths = {n: media / n for n in ("a.jpg", "b.mov", "c.jpg", "d.mov", "e.jpg")}
    if with_media:
        from PIL import Image
        for n, col in (("a.jpg", "tomato"), ("c.jpg", "steelblue"), ("e.jpg", "seagreen")):
            Image.new("RGB", (640, 480), col).save(paths[n])
        for n in ("b.mov", "d.mov"):
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30", "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
                            "-t", "4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(paths[n])], check=True)
    else:
        for p in paths.values():
            p.write_bytes(b"x")
    vo = out / "vo_ch1_00000000.wav"
    with wave.open(str(vo), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 16000 * 2)
    cold = [_clip("e.jpg", paths["e.jpg"], "photo", 0.0, 2.0, "cold_open", "Cam A")]
    ch = [_clip("a.jpg", paths["a.jpg"], "photo", 6.0, 3.0, "chapter", "Cam A", motion="ken_burns_zoom_in"),
          _clip("b.mov", paths["b.mov"], "video", 9.0, 2.5, "chapter", "Cam B", src_in=0.5, kind="video"),
          _clip("c.jpg", paths["c.jpg"], "photo", 11.5, 5.0, "chapter", "Cam A", breathing=True, kind="pano")]
    rep = [_clip("d.mov", paths["d.mov"], "video", 17.0, 2.0, "reprise", "Cam B", src_in=1.0, kind="video")]
    sb = {"title": "Demo", "theme": "t", "user_prompt": "", "target_duration_sec": 20.0, "actual_duration_sec": 19.0,
          "chapters": [{"chapter_id": "ch1", "title": "One", "location_name": "One", "card_title": "One", "card_kicker": "CHAPTER I", "card_subtitle": "sub",
                        "voiceover": {"segment_id": "vo_ch1", "chapter_id": "ch1", "timeline_start_sec": 6.8, "duration_sec": 6.0, "script_text": SCRIPT_1, "audio_file_path": str(vo)},
                        "clips": ch}],
          "cold_open": cold, "reprise": rep, "opening_card": None, "end_card": None}
    sbp, rjp = out / "demo.storyboard.json", out / "demo.render.json"
    sbp.write_text(json.dumps(sb), encoding="utf-8")
    rjp.write_text(json.dumps({"output": str(out / "demo.mp4"), "duration_sec": 19.0, "shots": 5, "master": {"output_I": -16.0},
                               "audio": {"vo": [{"chapter": "ch1", "start": 6.8, "dur": 6.0}]}}), encoding="utf-8")
    return {"project": proj, "storyboard": sbp, "render": rjp, "media": media, "vo": vo, "root": root}


def fake_transcriber(words_by_name: Dict[str, List[tuple]] = None, language: str = "en"):
    """A ``transcribe(path, language=None)`` stand-in. ``words_by_name`` maps a file name to [(start, end, text), ...]."""
    from src.audio.transcribe import Segment, Transcript, Word

    words_by_name = words_by_name or {}

    def fn(path, start=None, end=None, language=language, **_):
        ws = words_by_name.get(Path(path).name)
        if not ws:
            return Transcript(language=None, audible=False, source=str(path))
        segs = [Segment(ws[0][0], ws[-1][1], " ".join(w[2] for w in ws), -0.1, 0.01, [Word(a, b, t, 0.95) for a, b, t in ws])]
        return Transcript(language=language, segments=segs, source=str(path))

    return fn


def make_plan(paths: Dict[str, Path]) -> Path:
    """An unrendered plan next to the demo cut: no render JSON, stale positions, planner decisions and sentence matches."""
    sb = json.loads(paths["storyboard"].read_text())
    for c in sb["cold_open"] + sb["chapters"][0]["clips"] + sb["reprise"]:
        c["timeline_start_sec"] = 0.0          # a dry-run plan's positions are the layout's job
    ch = sb["chapters"][0]
    ch["map_scene"] = {"scene_id": "m1", "title": "Crossing", "from_lat": 0, "from_lon": 0, "to_lat": 1, "to_lon": 1, "duration_sec": 3.0,
                       "pin_label": "Harbour", "kicker": "CHAPTER I", "subtitle": "Day 1"}
    ch["voiceover"]["sentences"] = [
        {"index": 0, "text": "We landed on Ilha Verde in the morning.", "start_sec": 0.0, "end_sec": 3.0, "timing_source": "plan", "clip_ids": ["clip_a.jpg", "clip_c.jpg"],
         "best_asset_id": "a.jpg", "confidence": 0.9, "needs_review": False, "reason": "harbour: label"},
        {"index": 1, "text": "Alex and I walked to Lago Azul before lunch.", "start_sec": 3.2, "end_sec": 6.0, "timing_source": "plan", "clip_ids": ["clip_b.mov"],
         "best_asset_id": None, "confidence": 0.1, "needs_review": True, "reason": "no shot matched these words"}]
    ch["voiceover"]["audio_file_path"] = None
    clips = ch["clips"]
    clips[0]["decision"] = {"scores": {"star": 4.0, "sync_match": 0.9}, "reasons": ["in focus", "shows the harbour"], "alternatives": ["d.mov", "e.jpg"],
                            "matched_sentence": "We landed on Ilha Verde in the morning.", "match_confidence": 0.9, "needs_review": False, "moment_exempt": False, "pinned": False}
    clips[1].update(speed=0.5, speed_kind="slow_motion", dialogue_feature=True, dialogue_text="Look at that", pair_id="rx_a_b", duration_sec=2.0)
    clips[1]["decision"] = {"scores": {}, "reasons": ["dialogue: Look at that"], "alternatives": [], "matched_sentence": None, "match_confidence": None, "needs_review": True}
    clips[0]["pair_id"] = "rx_a_b"
    sbp = paths["root"] / "out" / "demo_v6.storyboard.json"
    sbp.write_text(json.dumps(sb))
    (paths["root"] / "out" / "demo_v6.notes.json").write_text(json.dumps({"pairs": [["ch1", "a.jpg", "b.mov", 0.8, ["same place"]]], "review": [["ch1", "Alex and I walked", 0.1, "no shot"]]}))
    return sbp
