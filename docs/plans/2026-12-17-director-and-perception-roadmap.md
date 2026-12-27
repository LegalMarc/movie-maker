# Director and perception roadmap

Status: proposed, not started. Written 2026-12-17 from two read-only audits of the code. Nothing here is built.

The audits were made by reading code. File and line references come from those reads and were not re-checked one by one, so open the cited lines before you rely on them.

## Where the project stands against the original design spec

The original spec (a research overview: ingest and normalise, perceive, LLM director, deterministic assembly) is built about nine tenths over, mostly with other tools than the spec named:

| Spec stage | Built as |
| :--- | :--- |
| Ingest, Live Photos, HLG to SDR | `src/ingest/`, then a linear BT.2020 working space and a real HLG master. |
| Speech with word timestamps | MLX Whisper large-v3-turbo (`src/audio/transcribe.py`), gated by a speech detector (`src/audio/speech_gate.py`). |
| Scene detection and VLM tagging | No scene detector. Highlight windows and a local Qwen vision captioner, on Splash since 2026-12-23 (`src/curate/highlights.py`, `captions.py`). |
| LLM director with a duration solver | A rule-based planner with an exact-duration fit (`src/director/planner.py`, `pacing.fit_weighted`). No language model runs at plan time. |
| Remotion or FFmpeg assembly, Ken Burns, ducking | FFmpeg with Pillow-drawn titles and maps (`src/render/`, `src/geo/`). Sidechain ducking in `src/audio/mix.py`. |

The one real gap is the director: the spec's "LLM Director" is hand-set weights and rules.

## Findings about how editorial decisions are made today (stage 4)

| Code | Finding |
| :--- | :--- |
| F1 | Selection is greedy. MMR (`planner.py` near line 409) and the context fill in `syncplan.py` choose one shot at a time with no look-ahead. Chapters fill in order, so early chapters take the best shots. |
| F2 | No visual continuity. Order never uses shot size, motion direction, brightness or subject across a cut. `Cand` already carries `luma`, `lstd`, `faces`, `scenic`, `indoor` and `vec`. The only adjacency rules are `separate_same_subject` (stills only) and "never open on a dim shot". |
| F3 | Order is capture time. There is no energy ramp inside a chapter, no climax logic. Closers are chosen by faces through MMR and the reprise by fixed rules. |
| F4 | The best moment of a clip is generic. `video_window` (`planner.py` near line 190) ignores which word of the narration the shot is meant to illustrate. |
| F5 | Captions are used only for word matching (`sync.py` near line 243). Not for ordering, shot size or mood. The fallback is Apple's word embedding, which is weak. |
| F6 | Transitions are hard-coded (`planner.py` near line 1519, `layout.py`). They do not depend on the content on either side. |
| F7 | About twenty hand-set weights in `planner.py` (lines 51 to 91, for example `MMR_LAMBDA`, `VIDEO_BONUS`, `DIM_LUMA`) plus the thresholds `STRONG_MATCH` and `CONTEXT_MIN_MATCH` in `syncplan.py` (lines 30 and 31). Nothing tunes them against the owner's pins and rejections, which `human.py` already loads. |
| F8 | The concept and dialogue caches are keyed by exact text, so a script edit silently returns the planner to heuristics. |

## Options for better editorial decisions

| Code | Option | Fixes | Size | New dependency |
| :--- | :--- | :--- | :--- | :--- |
| O1 | A continuity cost in the ordering step: a small beam search or DP over each unit's context shots, costing `vec` distance, luma jumps, shot-size progression and repeats. Replaces `separate_same_subject`. | F2, F3 | S to M | none |
| O2 | One global anchor pass. `syncplan.py` already runs a Hungarian assignment (`linear_sum_assignment`, lines 162 to 174) per section. Run it across all chapters before any chapter is filled. | F1 | S | none |
| O3 | Anchor-aware best moment: pass the matched narration term and its position into window selection. | F4 | S | none |
| O4 | Embedding-based sync: SigLIP2 or CLIP image-text similarity for narration-to-shot matching, embedding dedupe and diversity for MMR, and an aesthetic head to supplement `scorer.py`. | F5 | M | SigLIP2 or CLIP weights |
| O5 | Content-based transitions (dissolve only on high similarity or a large brightness change) and a scored ending (brightness, a face, a wide scenic shot). | F6, F3 | S | none |
| O6 | Move the planner constants into the manifest's `editorial:` block and tune them against the owner's pins, rejections and star ratings. | F7 | M | none |
| O7 | A language-model director pass. The model reads a chapter's script, shot captions and clip lengths and proposes an arc, ordering hints and pacing notes. The deterministic planner stays in charge of duration and rules. | the missing LLM stage | M to L | a local or API model |

Recommended order: O1 and O2 first (no dependency, testable on a stored plan without a render), then O4 (it feeds O1, O5 and O7), then O3, O5 and O6, and O7 last because its output varies between runs and it is only as good as the captions and embeddings under it.

## Perception tools from the spec, and what each would add

| Code | Tool | Verdict | Why |
| :--- | :--- | :--- | :--- |
| G1 | SigLIP2 or CLIP embeddings plus an aesthetic head | Yes, first | There is no image embedding anywhere today. Biggest gain for sync, dedupe and scoring. This is O4. |
| G2 | PySceneDetect `AdaptiveDetector`, or TransNetV2 for dissolves | Yes, second | There is no cut detection. `best_windows` slides a fixed window at 5 fps (`highlights.py` near lines 615 and 692), so a window can straddle a cut, and it returns at most two moments per clip. Use boundaries to clamp windows and to offer one candidate per shot. |
| G3 | Silero VAD | Yes, small | Speech gating works on 1 s windows (onsets off by up to half a second). Silero gives 30 ms boundaries and fewer Whisper hallucinations on wind. |
| G4 | WhisperX-style forced alignment | Maybe | Whisper word times can be off by 0.1 to 0.3 s. Worth it only if dialogue cuts or captions drift. |
| G5 | YAMNet or PANNs audio tagging | Maybe | A portable second opinion to Apple SoundAnalysis labels, and a "reaction moment" signal for laughter. |
| G6 | mlx-vlm with Qwen2.5-VL or Qwen3-VL | Yes, maintenance | Allows several frames per clip, so captions can describe motion. The manual LM Studio step is gone since 2026-12-23 (`docs/adr/0002-captioner-qwen4-on-splash.md`). |
| G7 | faster-whisper | No | MLX Whisper is already faster on Apple Silicon. `faster-whisper` and `scenedetect` sit in the `ai` extra of `pyproject.toml` and nothing imports them. |
| G8 | Remotion | Not now | It would only improve titles and maps, which are drawn with Pillow and cost a re-rasterise per change. |

## How to start

1. Branch from `main`. Run `doctor`, `pytest` and `selftest` and confirm they are clean.
2. For O1 and O2, work against `movie-maker iterate --project projects/<name> --plan-only` (no render). Compare the plan before and after with `scripts/plan_dry_run.py` and `scripts/sync_report.py`.
3. Add a test for each change. The audit noted there is no end-to-end `plan_storyboard` test.
4. When a step ships, update the guides that describe it and their lines in `docs/INDEX.md`.

## Decisions to make

- Q1. Does an LLM director (O7) run locally (the Qwen model already used for captions) or through an API? The choice decides the cost, the privacy of the footage captions, and whether a render stays reproducible.
- Q2. How much should the planner ask the owner before it reorders a chapter? Today the owner's pins always win. Keep that rule.
