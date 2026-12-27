"""Standalone MOSS-TTS-Nano voice-clone renderer. Runs under ``external/moss-nano/.venv`` (NOT the project venv).

    external/moss-nano/.venv/bin/python src/voice/jobs/moss_job.py job.json

job.json: {"ref_wav": path, "items": [{"id": "...", "text": "...", "ref_wav": optional, "mode": optional,
           "prompt_text": optional, "params": {sampling kwargs of model.inference, optional}}],
           "out_dir": dir, "seed": 11, "device": "mps"}
Writes <out_dir>/<id>.wav (48 kHz native) and <out_dir>/done.json.
"""
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3] / "external" / "moss-nano"
sys.path.insert(0, str(REPO))

job = json.loads(Path(sys.argv[1]).read_text())
out = Path(job["out_dir"])
out.mkdir(parents=True, exist_ok=True)
device = torch.device(job.get("device", "mps" if torch.backends.mps.is_available() else "cpu"))

import infer as moss  # noqa: E402  (the repo's own infer.py)

t0 = time.time()
model = moss.load_model(moss.DEFAULT_CHECKPOINT_PATH if hasattr(moss, "DEFAULT_CHECKPOINT_PATH") else "OpenMOSS-Team/MOSS-TTS-Nano",
                        device=device, dtype=torch.float32)
timings = {"load_sec": round(time.time() - t0, 1), "items": {}}
for it in job["items"]:
    torch.manual_seed(int(job.get("seed", 11)))
    t1 = time.time()
    params = dict(do_sample=True)
    params.update(it.get("params") or {})
    res = model.inference(
        text=it["text"], output_audio_path=str(out / f"{it['id']}.wav"), mode=it.get("mode", "voice_clone"),
        prompt_text=it.get("prompt_text"),
        prompt_audio_path=it.get("ref_wav", job["ref_wav"]), audio_tokenizer_type=moss.MOSS_AUDIO_TOKENIZER_TYPE,
        audio_tokenizer_pretrained_name_or_path=moss.DEFAULT_AUDIO_TOKENIZER_PRETRAINED_NAME_OR_PATH,
        device=device, **{"max_new_frames": 375, "use_kv_cache": True, **params},
    )
    timings["items"][it["id"]] = round(time.time() - t1, 1)
    timings["sr"] = int(res["sample_rate"])
(out / "done.json").write_text(json.dumps(timings))
