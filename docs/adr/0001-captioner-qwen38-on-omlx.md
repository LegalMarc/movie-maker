# ADR 0001: Captions come from Qwen3.8-27B on oMLX

## Status

Superseded by [ADR 0002](0002-captioner-qwen4-on-splash.md) the same day. Replaced the choice of `qwen/qwen3.5-35b-a3b` on LM Studio.

## Context

The captioner (`src/curate/captions.py`) was the last user of Qwen3.5-35B-A3B on the machine. Everything else that needs a local language model runs Qwen3.8-27B (5-bit MLX) on oMLX. The question was whether captions had a reason to stay on the older model.

Both models captioned the same 20 cached 768 px analysis frames (13 stills, 7 video frames, picked at random from the 528 captioned assets) with the same prompt, on a 64 GB M3 Max. Other heavy work ran on the machine during both runs.

| | Qwen3.5-35B-A3B, LM Studio (Q4_K_M) | Qwen3.8-27B, oMLX (5-bit MLX) |
|---|---|---|
| Accepts images | yes | yes |
| Valid caption and keywords JSON | 20 of 20 | 20 of 20 |
| Seconds per image, median (range) | 3.5 (2.8 to 8.5) | 20.6 (10.2 to 59.6) |
| 528 assets | about 0.5 h | 1.5 h at its fastest rate, 3.0 h at the median, 3.7 h at the mean |
| Memory while captioning | about 21 GB | 22 GB, peak 23 GB |
| Preferred in a blind comparison | 8 frames (4 clearly) | 7 frames (2 clearly), 5 ties |
| Serious mistakes | 1 (cooking ground called a construction site) | 1 (thermal pool called a flooded park) |

- Quality is even. Qwen3.8 names specific things more often. Qwen3.5 made fewer clear mistakes. Twenty frames cannot separate them further.
- Qwen3.8 is slower because it is dense: all 27 B weights work on every token, against 3 B active in the mixture. It also suffers more from memory pressure. With the machine deep in swap one image took 120 s.

## Decision

Use Qwen3.8-27B-MLX-5bit on oMLX for captions, concept expansion and dialogue judging. One local model then serves every project on the machine, and LM Studio is no longer a dependency. Captioning runs once per film, resumes where it stopped and can run while the machine is idle, so hours instead of half an hour is acceptable. The v6 run took 7 to 20 s per image with the old model.

`omlx_session` runs a private oMLX server as a child process: a free port on this machine, a random key, its settings and logs in a temporary folder, and the model file every project shares. Ending the process with SIGTERM frees the memory (20.7 GB in 0.7 s when measured), and a guard process ends it even when the run itself is killed with SIGKILL.

oMLX warns that a server killed with SIGKILL can leave its GPU memory taken until the next reboot. So the server is always asked to end first and is killed only when it has not ended after 25 s. It finishes a running model load before it ends, which is why `movie-maker jobs stop` now waits 30 s before SIGKILL (was 10). After one hard kill in the middle of a load, with 9 GB resident, the whole Mac had 6.8 GB wired, so that time the memory came back. A hard kill of a fully loaded server was not tried. When a run is stopped twice in a row, the job slot is free at once while a hung server can live up to 25 s longer.

Rejected: borrowing the machine's oMLX service (`brew services`, port 8000), which another project starts and stops for its own work. oMLX cannot say who loaded a model or who is still using it, it does not cancel a load when the client leaves, and unloading aborts other requests. A captioning run could therefore stop another project's work or leave 23 GB loaded. The private server never starts, stops or changes that service. It only asks it, once, how much memory its models hold.

## Consequences

- Existing captions stay valid and are not regenerated. New assets of an old film get captions from the new model, next to captions from the old one. The format is the same.
- A caption run needs about 23 GB free. The scheduler books 23 GB (was 21), so F5-TTS and Whisper wait while ACE-Step and the captioner both run. `scripts/caption_assets.py --dialogue` therefore transcribes before it takes the captioner's slot.
- When the oMLX service already holds a model, captioning refuses to load a second copy (46 GB together) and says so. Wait until the service is done, or use its model with `--url http://127.0.0.1:8000/v1`. A service that is too busy to answer counts as holding one. The check runs once at the start and does not see a model the service is loading at that moment or loads later: then both stay in memory until the captions are done.
- A faster server or model needs no code change: `scripts/caption_assets.py --url ... --model ...` talks to any OpenAI-compatible server, including LM Studio. To go back, download `lmstudio-community/Qwen3.5-35B-A3B-GGUF` again.

## Date

2026-12-23
