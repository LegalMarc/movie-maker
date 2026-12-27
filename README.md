# Movie Maker

**Drop in a folder of vacation photos and videos. Get back a narrated film, told in your own cloned voice, with its own score.**

Movie Maker is a skill for AI coding agents, and the video engine that the skill drives. An agent (Claude Code or any other that can read files and run commands) acts as the director: it looks at your footage, drafts the chapters and the script with you, and writes the brief for the music. The engine does the rest on your Mac with open-source tools: it sorts the footage, speaks the script in a clone of your voice, generates the score, matches the pictures to the words, cuts on the beat, grades the colour, mixes the sound and checks the finished film.

You stay the editor. A local review page shows every shot, and what you change there goes into the next version.

```mermaid
flowchart TB
    subgraph R1[" "]
        direction LR
        A["Your photos, videos<br/>and a voice recording"] --> B["<b>Sort</b><br/>drop junk and duplicates,<br/>rate, group into chapters"]
        B --> C["<b>Write</b><br/>agent and you: chapters,<br/>script, music brief"] --> D["<b>Plan</b><br/>shots for<br/>every sentence"]
    end
    subgraph R2[" "]
        direction LR
        E["<b>Perform</b><br/>cloned voice,<br/>generated score"] --> F["<b>Edit and finish</b><br/>beat cuts, maps, colour,<br/>sound mix, checks"]
        F --> G["<b>Your film</b>"] --> H["<b>Review page</b><br/>rate, trim, comment,<br/>then plan again"]
    end
    R1 --> R2
    style R1 fill:none,stroke:none
    style R2 fill:none,stroke:none
```

## What it can do

| You want to | Use |
| :--- | :--- |
| **Turn a dump of vacation photos and videos into a narrated story** (the main use) | [Story film](docs/USAGE.md#1-story-film-the-main-mode) |
| Improve a film with ratings, trims and plain-language notes | [Review rounds](docs/USAGE.md#2-review-rounds) |
| Make a shorter or different film from the same footage | [Remix](docs/USAGE.md#3-remix) |
| Carry on in Final Cut Pro or DaVinci Resolve | [Hand-off to an editor](docs/USAGE.md#4-hand-off-to-an-editor) |
| Make a narrated demo video of a web app | [Screen demo](docs/USAGE.md#5-screen-demo) |
| Use one part alone: curation, captions, QA, delivery files | [Single tools](docs/USAGE.md#6-single-tools) |

New here? Read [how it works](docs/HOW_IT_WORKS.md) for the whole process with flowcharts, or go straight to [Install](#install).

## Who does what

| | Part in the film |
| :--- | :--- |
| **You** | Choose the footage, record your voice, name the chapters, approve the script, rate and trim, decide when it is done. |
| **The agent** | Looks at contact sheets, drafts chapters and narration, writes the music brief (mood, instruments, tempo, key and energy for each section), turns your notes into proposed edits, checks the result. |
| **The engine** | Everything measurable and repeatable: sorting, speech, music generation, shot selection, cutting, grading, mixing, mastering and quality checks. |

You can also use it without an agent. The project is one readable file, `projects/<name>/story.yaml`, and every step is a command.

## What happens to your footage

| Stage | What happens | Where |
| :--- | :--- | :--- |
| Ingest | Reads EXIF, GPS and capture time, pairs Live Photos, develops RAW, converts HLG and Dolby Vision video to a common colour space. | `src/ingest/` |
| Curate | Drops junk and near-duplicates, rates sharpness, stability and speech, finds the best moment of each clip, and tags time-lapse and slow motion. | `src/curate/` |
| Perceive | Local speech recognition with word timestamps, optional captions from a local vision model. | `src/audio/`, `src/curate/captions.py` |
| Direct | Clusters media into chapters by time and place, plans shots against each narration sentence, paces cuts to the beat, picks the cold open and the closing reprise. | `src/director/` |
| Voice and music | Narration in your cloned voice (F5-TTS) with a pronunciation engine for foreign names, and a cue-sheet score (ACE-Step) that follows the edit. | `src/voice/`, `src/music/` |
| Render | Animated maps, titles and lower-thirds, Ken Burns on stills, per-shot colour correction, one grade across photos and video, ducking under speech, loudness mastering. All through FFmpeg. | `src/render/`, `src/geo/` |
| QA | Every master is checked for sideways or repeated shots, frozen or black frames, clicks, dialogue over narration, loudness and title-safe text. A failing render says so and exits 1. | `src/qa/` |
| Review | A local web page for the library, the plan, ratings, trims, pronunciation, colour grade and run comparison. | `src/editorial/` |
| Deliver | YouTube, phone-sized, 4K HDR TV and archival files, SRT and WebVTT captions, an FCPXML or OpenTimelineIO hand-off with audio stems. | `src/render/delivery.py`, `src/handoff/` |

## What you need

- A Mac with Apple Silicon. The pipeline uses Core Image, Vision, SoundAnalysis, AVFoundation and MLX, so Intel Macs, Linux and Windows are not supported.
- 64 GB of memory is comfortable. The music model needs about 23 GB, the optional captioner about 27 GB, and the job scheduler keeps all models together under 48 GB (`src/core/jobs.py`).
- Free disk: about 35 GiB at its peak for a 1080p film and about 60 GiB for the 4K HDR default. The render checks first and tells you what to clear.
- [Homebrew](https://brew.sh), `ffmpeg` (Homebrew's full build: `libx264`, `libx265`, `prores_ks`, `tonemap`, `xfade`; `doctor` lists what is missing), `espeak-ng`, and [uv](https://docs.astral.sh/uv/).
- Python 3.13 (`.python-version`; uv fetches it). The ACE-Step setup script makes its own 3.11 environment.
- Optional, for the full pipeline: F5-TTS for voice cloning, ACE-Step 1.5 for the score, and [Splash](https://github.com/incoai/splash) with a vision model for captions ([how to install both](docs/CLI.md#0b-pre-index-the-library)). Without them the render stops and tells you, or uses an explicit fallback you must ask for (`--allow-fallback`).

Models have their own licences. The one to know about: the pre-trained F5-TTS voice weights are published as CC-BY-NC, so **a film narrated with them is for non-commercial use**. See [tools and licences](docs/HOW_IT_WORKS.md#tools-and-licences).

Clone only your own voice, or the voice of someone who has agreed to it.

## Install

```bash
brew install ffmpeg espeak-ng uv
git clone https://github.com/LegalMarc/movie-maker.git
cd movie-maker
uv sync
```

Voice and music models (skip them for a first look; the self test does not need them):

```bash
uv pip install f5-tts
hf download SWivid/F5-TTS
hf download charactr/vocos-mel-24khz
bash scripts/setup_ace_step.sh        # clones ACE-Step 1.5 into external/ with its own environment and downloads the weights
```

## Check the install

```bash
uv run movie-maker doctor     # PASS, WARN or FAIL per check, with a fix hint for each
uv run movie-maker selftest   # a few minutes: generates ten assets, renders them for real, checks the result
uv run pytest                 # the unit tests
```

On a new machine `doctor` reports FAIL for the voice sample, the media folder and any model you have not installed yet. That is expected. `doctor` reads only the machine (nothing is loaded). `selftest` needs no model and no network: it builds a tiny project from generated JPEG, HEIC and iPhone-style clips, renders it through the real `render` command and runs the film QA, captions and resume on it. If `selftest` passes on your Mac, the render engine works.

## Make your first film

### With an agent

Open this folder in Claude Code (or another agent that reads `AGENTS.md`), put a clean 10 to 30 second recording of your voice in `data/inputs/voice_sample/`, and ask for the film in your own words:

> Use the movie-maker skill. My trip photos and videos are in ~/Pictures/my-trip. Make a seven minute film, narrated in my voice, with music that starts quiet and builds to the last evening.

The agent follows the skill in [`.agents/skills/movie-maker/SKILL.md`](.agents/skills/movie-maker/SKILL.md). It opens a setup page for you, drafts the chapters and script, and stops for your answer before it renders.

### By hand

1. Put photos and videos in a folder, and your voice recording in `data/inputs/voice_sample/`.
2. Start a project. This scans the folder, drops junk, groups the rest into chapters and opens a setup page in your browser:
   ```bash
   uv run movie-maker init --media-dir ~/Pictures/my-trip --out projects/my-trip/story.yaml --title "My Trip"
   ```
   On the page, name and reorder the chapters, say who held which camera, check the voice sample, set the runtime and write the film's title, description and date. Press Finish, then:
   ```bash
   uv run movie-maker init --apply-setup --out projects/my-trip/story.yaml
   uv run movie-maker iterate --project projects/my-trip --plan-only
   ```
3. Write each chapter's `script` and `card` in `story.yaml`, and the music palette ([how to](docs/HOW_IT_WORKS.md#5-score)). Keep scripts to what the footage shows.
4. Render, then review:
   ```bash
   uv run movie-maker render --project projects/my-trip --cue-sheet
   uv run movie-maker review build --project projects/my-trip
   uv run movie-maker review export --project projects/my-trip
   uv run movie-maker review open --project projects/my-trip
   ```
5. Rate, trim and comment in the page and save. Then run the next round. It reads your decisions, plans again, renders only what changed, runs the checks and rebuilds the page:
   ```bash
   uv run movie-maker iterate --project projects/my-trip --cue-sheet
   ```

Every command, option and output file is in [docs/CLI.md](docs/CLI.md). The director's workflow in full (written for an AI agent but readable by a person) is [`.agents/skills/movie-maker/SKILL.md`](.agents/skills/movie-maker/SKILL.md).

## The sample project

`projects/sample_trip` is an invented example: two made-up people on a week in Madeira, nine chapters. It shows a complete `story.yaml` (chapters, matching rules, scripts, cards, pronunciation lexicon, music palette, 4K HDR settings and delivery presets). There are no photos or videos for it, so it cannot be rendered. See [projects/sample_trip/README.md](projects/sample_trip/README.md). To see a film rendered, run `movie-maker selftest`.

## Documentation

Everything is indexed in [docs/INDEX.md](docs/INDEX.md), one line per document with section anchors.

| Read | For |
| :--- | :--- |
| [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) | Each step from footage to film, with flowcharts, the tools used, and what leaves your Mac. |
| [docs/USAGE.md](docs/USAGE.md) | The usage modes, with the steps and commands for each. |
| [docs/CLI.md](docs/CLI.md) | Every command and option. |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Setting up a second machine, the code layout, tests, branches, how work continues here. |
| [docs/CONTEXT.md](docs/CONTEXT.md) | The vocabulary: manifest, chapter, section, montage, cue sheet and the rest. |
| [docs/plans/](docs/plans/) | The roadmap. |
| [docs/adr/](docs/adr/) | Decisions and the measurements behind them. |

## Status and limits

- The pipeline is complete end to end and has produced a 9 chapter, 4K film. It is one person's tool in active development, not a packaged product.
- The story, the script and the music brief come from you and your agent. The shot planner itself is rule-based: it uses a local vision model for captions, not to reason about the story, and shot order ignores visual continuity. The next steps, including the tools that would replace today's heuristics, are in [docs/plans/2026-12-17-director-and-perception-roadmap.md](docs/plans/2026-12-17-director-and-perception-roadmap.md).
- Colour output is verified by measurement on this author's two iPhones. The HDR master should be looked at on a real HDR display before you rely on it.
- Docker files in the repository belong to the first design and do not run the current pipeline.

## Licence

MIT, see [LICENSE](LICENSE). This covers the code here. Models, fonts and map services keep their own terms ([list](docs/HOW_IT_WORKS.md#tools-and-licences)).
