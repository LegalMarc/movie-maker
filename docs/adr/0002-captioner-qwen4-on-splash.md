# ADR 0002: Captions come from Qwen4-35B-A3B in the machine's Splash server

## Status

Accepted. Supersedes [ADR 0001](0001-captioner-qwen38-on-omlx.md).

## Context

The Mac moved its one local language model from Qwen3.8-27B on oMLX to Qwen4-35B-A3B on Splash, a server that runs all day for every program on the machine. ADR 0001 kept a private oMLX server for captions for three reasons. None holds for Splash:

- *Another project starts and stops the service.* It now runs from login on, and the switch between models is one command.
- *Nobody knows who loaded a model or who may unload it.* Splash loads the weights with the first request, refuses to release them while it answers anybody (HTTP 409), and releases them by itself after ten idle minutes.
- *A run could leave 23 GB loaded.* See the last point.

Both models captioned the same 20 frames as in ADR 0001 (13 stills, 7 video frames) with the same prompt on the same busy 64 GB M3 Max. A reviewer that did not know which model wrote which caption compared them with the pictures.

| | Qwen3.8-27B, oMLX (5-bit MLX) | Qwen4-35B-A3B, Splash (UD-Q4_K_M) |
|---|---|---|
| Valid caption and keywords JSON | 20 of 20 | 20 of 20 |
| Seconds per image, mean | 25.2 | 1.6 |
| 528 assets | 3.7 h | 14 min |
| Preferred | 5 frames | 10 frames, 5 ties |
| Serious mistakes | 2 (a flooded park, an open gate) | 2 (a coffee plantation for tea-like rows, a construction site) |

## Decision

Caption, expand concepts and score dialogue through the machine's Splash server at `127.0.0.1:8000`. `service()` asks `/v1/models` first: whether the server is there, takes the key and serves the model. That loads nothing. At the end of a run `model_session` asks for the memory back, because the next heavy job (music, voice) needs it. The private server, its guard process and their tests are gone.

The key comes from `$MOVIE_MAKER_CAPTIONER_API_KEY`, or else from the macOS Keychain item `movie-maker-captioner`. The Keychain's key is sent to `127.0.0.1` only.

Requests ask for no thinking (`reasoning_effort: "none"`). ADR 0001's prefilled empty think block is gone because Splash refuses a request that ends in an assistant message.

Rejected: a private Splash server per run. It would put a second copy of the weights (about 26 GB) beside the service's.

## Consequences

- Existing captions stay valid. New assets of an old film get captions from the new model in the same format.
- Captioning needs a running server. Without one the run stops with the command that starts it. `movie-maker doctor` reports it too.
- While the service serves another model, captioning does not start and says which one. When the model is switched during a run, the run ends after ten refused requests and resumes next time.
- A reply without a caption is not saved, so the asset is asked again next time.
- The scheduler books 27 GB for the captioner (was 23). With ACE-Step's 23 GB that is over the 48 GB budget, so the two no longer run at the same time.
- Releasing the memory at the end costs a coding agent that uses the same server one reload (5 to 30 s) if it was between two requests.
- Another server or model still needs no code change: `scripts/caption_assets.py --url ... --model ...`. It must accept images and honour one of `reasoning_effort: "none"` and `chat_template_kwargs.enable_thinking: false`.

## Date

2026-12-23
