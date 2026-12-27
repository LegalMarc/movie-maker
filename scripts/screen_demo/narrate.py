"""Speak a screen demo's script in the cloned voice: one cached wav per line plus timing.json.

    .venv/bin/python scripts/screen_demo/narrate.py projects/NAME/demo.yaml OUT_DIR

timing.json gives every scene's length, so the browser recording can be paced to the narration.
"""
import json
import os
import sys
from pathlib import Path

import soundfile as sf
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.core.config import VOICE_SAMPLE_DIR  # noqa: E402
from src.voice.settings import VoiceSettings  # noqa: E402
from src.voice.synthesizer import VoiceSynthesizer  # noqa: E402


def main(demo_path: str, out_dir: str) -> None:
    demo = yaml.safe_load(Path(demo_path).read_text(encoding="utf-8"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    settings = VoiceSettings.from_mapping(demo["voice"])
    sample = Path(VOICE_SAMPLE_DIR) / settings.ref_file
    if not sample.exists():
        sys.exit(f"voice sample not found: {sample}")
    synth = VoiceSynthesizer(out / "cache", settings=settings)
    if os.environ.get("NARRATE_HALF") == "1":  # half precision: half the memory, for a 16 GB Mac
        synth._load_f5_model()
        synth._f5_model.half()
    scenes, t = [], 0.0
    for scene in demo["scenes"]:
        lines, start = [], t
        for i, text in enumerate(scene["say"]):
            data, sr = sf.read(str(synth._sentence_wav(text, sample)), always_2d=True)
            wav = out / f"{scene['id']}_{i}.wav"
            sf.write(str(wav), data, sr, subtype="PCM_16")
            sec = len(data) / sr
            lines.append({"text": text, "wav": wav.name, "start": round(t, 3), "sec": round(sec, 3)})
            t += sec + demo["line_gap"]
            print(f"{scene['id']}_{i} {sec:.2f}s", flush=True)
        t += demo["scene_gap"] - demo["line_gap"]
        scenes.append({"id": scene["id"], "start": round(start, 3), "sec": round(t - start, 3), "lines": lines})
    (out / "timing.json").write_text(json.dumps({"total": round(t, 3), "scenes": scenes}, indent=1))
    print("total", round(t, 1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
