# Movie Maker command reference

Every command of the pipeline, in the order you use them. The overview, install steps and a first run are in the [README](../README.md). `projects/sample_trip` is the bundled sample project, used in the examples below; replace it with your own `projects/<name>`.

---

## Where to put your media

Place your files into the local `data/inputs/` directory (git ignores it):

| Input Type | Target Folder | Description |
| :--- | :--- | :--- |
| **Photos & Videos** | `data/inputs/media/` | Drop raw iPhone media here (`.HEIC`, `.JPG`, `.MOV`, `.MP4`). Live Photos are automatically detected and decoupled. |
| **Voice Sample** | `data/inputs/voice_sample/` | Drop a 10–30s clean `.wav` audio recording of your voice for local voice cloning. |
| **Soundtrack** | `data/inputs/music/` | Drop an optional background instrumental track (`.mp3` or `.wav`). |
| **Rendered Movies** | `data/outputs/` | Your finished YouTube-ready `.mp4` and timestamped chapter descriptions will appear here. |

---

## Commands

You can run the pipeline step-by-step to inspect each stage or let the orchestrator run everything in one shot:

### 0. Check the Machine
```bash
python3 -m src.cli doctor          # table of PASS / WARN / FAIL with a fix hint per row
python3 -m src.cli doctor --json   # the same, for scripts
```
Static checks only (no model is loaded): the ffmpeg build and every filter and encoder the code uses, ffprobe, the F5-TTS, ACE-Step and mlx-whisper installs, the captioning model's server and espeak-ng, the title fonts, the voice sample and media folder, free disk (warns under 100 GiB, fails under 30 GiB), free memory (warns under 25 GiB), the Python imports the render needs and a Vision smoke test. Exits 1 when any check fails. The checks live in `src/core/doctor.py`.

### 0a. Self Test
```bash
python3 -m src.cli selftest        # a few minutes: generate ten assets, render them for real, QA, resume
```
Renders a generated two-chapter project (JPEG and HEIC stills, a portrait photo stored sideways, a landscape and a portrait iPhone-style clip, a voice sample, a given score) through the real `render` command and checks the master, the film QA, narration, chapters, captions, duration and `render --resume`. No model and no network: the narration is the `say_voice` fallback. Prints PASS or FAIL per check and exits 1 on any FAIL. The same run is `tests/test_e2e.py` (`pytest --slow`).

### 0b. Pre-index the Library
```bash
python3 -m src.cli index --dry-run           # cached and missing analysis entries per stage, computes nothing
python3 -m src.cli index --idle --max-minutes 120   # fill the caches only while the machine is idle
```
Fills the caches the planner reads (frames, faces, pose, text, focus, highlights, speech windows and their transcripts) so planning and rendering skip the analysis. Resumable, and Whisper only hears the speech windows a cheap detector finds. `--stages captions` adds captions from a local vision model (in this machine's Splash server, which holds 27 GB while it works). A LaunchAgent template for an hourly idle run is in `scripts/launchd/`, not installed.

Captions need a running [Splash](https://github.com/incoai/splash) server with the model (the first start downloads 36 GB):

```bash
brew install incoai/tap/splash
splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M
```

Count on about 2 s per photo or clip (15 minutes for 500). `scripts/caption_assets.py` runs the captions by hand, and with `--concepts` or `--dialogue` the two text passes that help the planner. The model is loaded only when something is missing. The run ends by asking the server to give the memory back. If the server wants a key, put it in `MOVIE_MAKER_CAPTIONER_API_KEY` (or in the macOS Keychain as `movie-maker-captioner`). `--url` and `--model` use another OpenAI-compatible server, which you start yourself. Why this model and this setup: `docs/adr/0002-captioner-qwen4-on-splash.md`.

### 1. Scan Media & Live Photos
```bash
python3 -m src.cli scan --project projects/sample_trip
```
Inspects all files, decouples Live Photo pairs, extracts GPS coordinates, and flags Apple Dolby Vision Profile 8.4 (HLG) HDR clips.

### 2. Curate & Star-Rate Assets
```bash
python3 -m src.cli curate --project projects/sample_trip
```
Evaluates sharpness, stability, and dialogue soundbites. Assigns **1.0 to 5.0 Star Ratings** and identifies the clean middle sub-clips for videos (avoiding start/stop camera shake).

### 3. Plan Narrative Storyboard & Animated Maps
```bash
python3 -m src.cli plan --project projects/sample_trip
```
Assigns media to the manifest chapters, plans shots against each narration sentence and the animated map scenes, and prints the storyboard. A new project starts with `python3 -m src.cli init --media-dir DIR --out projects/NAME/story.yaml`, which drafts the manifest and a contact sheet per chapter and opens the setup page: name the chapters (rename, merge, split, reorder, drop), say who held each camera, check the voice sample, set the runtime, write the title, description and date. Finish there, then `python3 -m src.cli init --apply-setup --out projects/NAME/story.yaml` writes the choices into story.yaml (the old file is kept in `review/backups/`), and `iterate --plan-only` builds the first plan.

### 4. Assemble & Render Final Video
```bash
python3 -m src.cli render --project projects/sample_trip --cue-sheet
```
Renders animated map transitions, synthesizes voiceover in your cloned voice, applies Ken Burns pan/zoom to photos, ducks the music under narration and dialogue, and outputs your final MP4.

If F5-TTS fails or there is no voice sample, the render stops instead of quietly using the robot `say` voice. Pass `--allow-fallback say_voice` (or `osm_tiles` for street tiles in place of missing satellite tiles) to accept a fallback. Used fallbacks are listed under `"fallbacks"` in the `.render.json` next to the video.

A film QA runs on every finished master (sideways and repeated shots, frozen and black frames, clicks, dialogue over narration, loudness by section, title-safe text, plus the delivery validator). On a FAIL the master is still written, the result is recorded under `"qa"` in the `.render.json`, and the command exits 1 with the failing checks listed. `--allow-qa-fail` exits 0 and records the failure. To check a master on its own: `python3 -m src.cli qa --project sample_trip [--master FILE] [--json report.json]` (exit 1 on any FAIL). The checks and thresholds are in `src/qa/`.

A new project renders for a modern 4K HDR TV: the default is `resolution: [3840, 2160]` and `outputs: [sdr709, hlg2020]`, an SDR master `<stem>.mp4` and an HLG master `<stem>.hdr.mp4` beside it, graded for HDR (diffuse white at 203 nits, highlights to 1000). Write `resolution: [1920, 1080]` and `outputs: [sdr709]` in `story.yaml` for the 1080p SDR film. A 4K render keeps only the join groups on disk (`cache: lean`, the default above 1440p; `cache: full` keeps every intermediate). Before it renders anything it checks the free space against what each output still has to write and stops with the numbers and `movie-maker clean` if the picture will not fit; `--allow-low-disk` renders anyway.

When a re-plan moves a score cue by up to 3 percent, `render --cue-sheet` reuses the cached cue time-stretched (pitch kept, bpm scaled) instead of running ACE-Step again. Those cues are listed under `"music_stretched"` in the `.render.json`. Pass `--regen-music` to generate them instead.

### 4a. Resume an interrupted render
Each render keeps a checkpoint per stage (plan, score, beat snap, picture, audio, encode) in `data/runs/<project_id>/<run_id>/`. After a crash, a Ctrl-C, `movie-maker jobs stop` or a usage limit:
```bash
python3 -m src.cli render --project projects/sample_trip --cue-sheet --resume            # newest unfinished run
python3 -m src.cli render --project projects/sample_trip --cue-sheet --resume RUN_ID     # a specific run
```
Stages whose inputs (project files, decisions, media folder, code, voice sample, options) and output files are unchanged are reused; the first stage that has to run again says why. Repeat the options of the original run. `--resume-ignore-code` leaves a code change out of the comparison. The run id is in `<stem>.render.json`.

### 4b. Captions
```bash
python3 -m src.cli captions --project projects/sample_trip --master data/outputs/sample_trip_directors_cut_v1.mp4 [--embed]
```
Writes `<stem>.srt` and `<stem>.vtt` beside the master from the render's storyboard and render JSON (narration in the original script spelling, clip dialogue from the cached transcripts). `--embed` adds `<stem>.subs.mp4` with a soft `mov_text` track.

### 4c. Chapters, Metadata and Provenance
A render also embeds one chapter marker per film chapter, the title, date, place and a `provenance` tag (code version, file hashes, model identities, seeds), writes the same record to `<stem>.render.json` and a YouTube description with timestamps to `<stem>.youtube.txt`. To add all of that to a master that is already rendered, without re-rendering:
```bash
python3 -m src.cli metadata --project projects/sample_trip --master data/outputs/sample_trip_directors_cut_v1.mp4
```
It stream-copies into a new `<stem>.meta.mp4` and never touches the master.

### 4d. One command per review round
```bash
python3 -m src.cli iterate --project projects/sample_trip --plan-only    # ingest decisions, re-plan, rebuild the page from the plan (no render)
python3 -m src.cli iterate --project projects/sample_trip --cue-sheet    # a full round: also render and QA, then rebuild the page
python3 -m src.cli iterate --project projects/sample_trip --cue-sheet --resume   # continue an interrupted round
```
Steps (each a checkpoint of one run): `ingest` (skipped when `decisions.json` is unchanged since the last ingest), `replan`, the render stages, `qa` (the master validator with the project's `validation_spec.json`), `page_build`, `page_export`. A skipped step says why. Agents run `--plan-only`; a full iterate renders and is the owner's call. While a run lives it writes `projects/<name>/review/status.json`, and the review page (folder connected) shows the step, progress, ETA, last error and latest preview.

### 4d2. Preview one chapter or one shot
```bash
python3 -m src.cli preview --project projects/sample_trip --chapter cluster_3                 # a chapter at 540p in about a minute
python3 -m src.cli preview --project projects/sample_trip --chapter cluster_3 --shot 7        # shot 7 with the shot before and after it
python3 -m src.cli review watch --project projects/sample_trip                                # serves the review page's Preview buttons (and the Pronunciation tab)
```
The real plan with the review page's decisions applied in memory (saved or not yet ingested; nothing in the project is written), the film's own picture and sound engine at 960x540, the cached narration, and the last render's score cut to the chapter. No model runs. The file is `projects/<name>/review/media/previews/<chapter>.mp4`, and the page plays it inline.

### 4e. Delivery Files
```bash
python3 -m src.cli deliver --project projects/sample_trip --master data/outputs/sample_trip_directors_cut_v1.mp4 --preset youtube-1080 --preset family-preview --preset archival
```
Encodes from the finished master (never a re-render) into `<stem>.<preset>.mp4` beside it, or the folder `<stem>.archival/`. `youtube-1080` is H.264 1080p at -14 LUFS, `family-preview` is an HEVC file under 30 MB at -16 LUFS for a phone, `archival` keeps the master's streams untouched with its sidecars and checksums, `appletv-hdr` is HEVC Main10 HLG from the HDR master, `tv-4k-hdr` is the 4K HLG HEVC Main10 file a TV plays (CRF 20, at most 40 Mbps), and `youtube-4k` is the 4K SDR file for YouTube. The HDR master `<stem>.hdr.mp4` is an HLG BT.2020 master graded from the same working space and made by default. Add `delivery: {auto: [family-preview, tv-4k-hdr]}` to `story.yaml` and `render` makes those files itself at the end.

### 4f. Hand-off to an editor (Final Cut Pro, DaVinci Resolve)
```bash
python3 -m src.cli handoff --project projects/sample_trip --master data/outputs/sample_trip_directors_cut_v1.mp4 [--out DIR] [--format fcpxml|otio|both] [--no-stems]
```
Writes `<stem>.handoff/` beside the master: the cut as FCPXML 1.10 and OpenTimelineIO (`.otio`) timelines that point at your original media files (nothing is copied), audio stems (narration, dialogue, music with and without ducking, ambience; 48 kHz 24-bit, full length, time aligned) and a README listing what an editor has to redo (grade, Ken Burns, dips to black). It reads what the render wrote and renders no picture.

### 5. Review Page
```bash
python3 -m src.cli review build --project projects/sample_trip
python3 -m src.cli review export --project projects/sample_trip
python3 -m src.cli review open --project projects/sample_trip
python3 -m src.cli review ingest --project projects/sample_trip
python3 -m src.cli review notes --project projects/sample_trip
python3 -m src.cli review proposals draft --project projects/sample_trip
python3 -m src.cli review proposals validate --project projects/sample_trip
```
Builds the edit database from a render or plan, writes the local review page (shots, ratings, trims, pronunciation, notes, proposals), opens it, and reads the saved decisions back. `review notes` gathers your notes with their context, `proposals draft` turns the obvious ones ("too long", "use the other shot", "blurry") into proposed edits that you accept or reject in the page's Proposals tab, and `proposals validate` checks a proposals file.

### 6. Tests
```bash
.venv/bin/python -m pytest
```
Runs in parallel (8 workers; a few minutes on a 16 GB Mac). Tests that read the real media archive or real caches, or load a model, are marked `slow` and skipped by default. `--slow` runs them too, and `-n 0` runs serially.

### 7. See and Stop Running Jobs
```bash
python3 -m src.cli jobs list
python3 -m src.cli jobs stop <run_id>
```
Lists active renders and the heavy-model slots in use (one ACE-Step at a time, 48 GB total budget), and stops one run by signalling its process group only. Never use `pkill` or `killall`.

---

## Docker (legacy, not the supported path)

The container setup dates from the first pipeline (v1 to v4) and does not run the current render, which needs macOS frameworks and Apple Silicon. Kept for reference only:

```bash
# Build and start services
docker-compose up --build
```
