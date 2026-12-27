---
name: movie-maker
description: Direct and render a cinematic memoir film from any photo and video archive (trip, family year, event) with local voice-cloned narration, animated maps, a cue-sheet score and a mastered MP4. Use when asked to make a movie, film, memoir, recap or remix from phone media, to start a new project from a folder of photos and videos, to remix or re-cut an existing project with another length or structure, or to review, QA and iterate on a rendered cut.
---

# movie-maker: director's workflow

You are the director. The engine in `src/` is asset-agnostic . Everything about a particular
archive lives in a project manifest, `projects/<name>/story.yaml`. Never put place names, dates or people into
`src/`. Run commands from the repo root with `.venv/bin/python -m src.cli` (or the `movie-maker` entry point).

Companion skills (separate, not in this repository; do their steps by hand without them): `memoir-narration` for the script, `video-master-qa` for the QA, `film-score-cue-sheet` for the score (cue sheet from the edit, ACE-Step cover tiers, critic; this repo's `src/music/` is its reference implementation).

## The loop

1. Init. `movie-maker init --media-dir DIR --out projects/NAME/story.yaml --title "Title"`.
   Scans, drops junk and near-duplicates, clusters by time and GPS, writes a draft manifest and one
   contact sheet per chapter under `projects/NAME/contact_sheets/`, then opens the setup page
   (`projects/NAME/review/index.html`). The owner names and cuts the chapters, maps cameras to people, checks the
   voice sample, sets the runtime and writes the film's title, description and date there. Do not write those
   into story.yaml yourself. After they press Finish: `movie-maker init --apply-setup --out projects/NAME/story.yaml`
   (backup in `review/backups/`), then `movie-maker iterate --plan-only --project projects/NAME`.
2. Review. Run `movie-maker curate --project projects/NAME` and read the curation report (kept, dropped,
   duplicate groups). LOOK at every chapter contact sheet with the Read tool. Decide what each chapter is about,
   which shots are junk or private, which chapters should merge or split (edit `match` rules), which assets are
   the heroes. Check `movie-maker plan --project projects/NAME` for shot counts and narration length.
3. Write. For each chapter fill `card` (kicker, title, subtitle) and `script`. Follow the `memoir-narration`
   skill: first person, claims only from footage or timestamps, a fact-check log, no digits or dashes.
   Lint with its `check_script.py`. Budget about 2.4 words per second, at most 60 % of chapter time.
4. Direct the details, all in the manifest:
   - `people` (camera model to photographer), `cast`, `pronunciations` (respelling for TTS). Audition names:
     `python scripts/pronunciation_audition.py --word NAME --variants A B C --out data/outputs/audition.wav`,
     send the file to the person, record the winner.
   - `exclude` (asset id globs: receipts, private frames), `region` (drop far-away GPS), `editorial` (camera band, sync, dialogue, pacing, focus).
   - `cold_open` and `reprise` (`duration_sec`, `max_per_chapter`, `min_principals`, `picks` to pin assets).
   - `ambience_hint` per chapter, `map` per chapter and `map` settings for tiles.
   - `music.palette`: the cue sheet, per section (`cold_open`, `title`, each chapter id, `reprise`, `end`):
     `caption`, `bpm`, `key`, `energy`, `peak`, `group`, `layers` (sparse, mid, full), `ending`, `lift`.
     Describe timbre in the caption, not exotic instrument names. Music generation is ACE-Step: run exactly
     one ACE process at a time (about 23 GB each) and never in parallel with another heavy job.
5. Render. `movie-maker render --project projects/NAME --cue-sheet` (composes the score, cached per cue).
   Reuse an existing score with `--score-wav FILE`, or `--skip-music` for a dry mix. Output goes to `data/outputs/`.
   A cue whose length moved by up to 3 percent after a re-plan reuses its cached render time-stretched (listed under
   `music_stretched` in render.json); `--regen-music` generates those cues instead.
6. QA. Run the `video-master-qa` skill: `validate_master.py` (copy in `scripts/`, vendored), then LOOK at the
   contact sheet and frame grabs. Also run `scripts/film_stats.py STORYBOARD.json RENDER.json story.yaml` for
   pacing, camera share and breathing windows. Visual pass: contact sheets, lower-thirds legible, rotation,
   repeated moments, junk, strangers in hero shots, flat establishing shots.
7. Iterate (`movie-maker iterate`, below). Turn each defect into a manifest change (exclude, pick, prefer, script, palette), not an engine
   hack. Re-render. Cache keys are content hashes, so only what changed is recomputed.

## One command per review round: iterate

`movie-maker iterate --project projects/NAME [--plan-only] [--resume [RUN_ID]] [render options]` runs a whole round as stages of one checkpointed run:
`ingest` (the page's `decisions.json` into the database, lexicon and `story.yaml`; skipped when unchanged since the last ingest), `replan` (dry run, no models),
the render stages, `qa` (the film QA report the render's own `film_qa` stage wrote, `page_build`, `page_export`.
Each step says `ran` or `skipped, <reason>`. `--resume` continues an interrupted round and skips every step whose inputs are unchanged.

- **Agents run `iterate --plan-only`.** It ingests, re-plans and rebuilds the review page from the plan. It never renders, so it is safe to run before the owner has seen the plan.
- **A full `iterate` renders** (long, and ACE-Step when `--cue-sheet` is on). Run it only when the owner asks for a render.
- While a run lives it writes `projects/NAME/review/status.json` (step, progress, ETA, last error, latest preview). The review page shows it when the folder is connected. To see where a run is without the page, read that file.
- A failed QA check does not stop the round: the page is still built, then a full `iterate` (and `render`) exits 1 listing the failed checks, for either master (SDR or HDR). Exit 1 after "page built" means QA failed, not that iterate broke; `--allow-qa-fail` exits 0. Read the QA lines and `data/runs/<project>/<run>/qa/`. LOOK at the contact sheet either way.
- `movie-maker jobs stop RUN_ID` stops an iterate safely; `--resume` picks it up.
- **Phone delivery goes through the Claude app.** After a render, look for `READY FOR PHONE: <file>` in its log (the `family-preview` preset; turn it on with `delivery: {auto: [family-preview]}` in story.yaml) and send that file to the owner with the app's file-send tool, with a one-line caption saying what changed.
- **Film details are the owner's to write.** Title, `description` and `date` are edited by the owner in the review page per project; never draft them into story.yaml.

## The owner's notes become proposed edits

The owner writes free-text notes in the review page ("too long", "use the other cow shot", "this is blurry", "more of Elin here"). You turn them into proposals they accept or reject in the page's Proposals tab. Nothing changes the cut until they accept, and you never write their `decisions.json` yourself.

1. `movie-maker review notes --project projects/NAME` reads their saved notes (an unsaved page has none) and writes `review/notes_bundle.json`. Read it: each note with what it is attached to, and for shot notes the `candidates` (same moment, near duplicates, the planner's alternatives, unused footage of the chapter, each with `usable`, ratings and library status) and `other_ranges` of the same clip.
2. `movie-maker review proposals draft --project projects/NAME` writes `review/proposals.json` for the obvious phrasings (too long, use the other shot, blurry, keep, stars, a chapter that drags). Notes it cannot read are listed as `needs_agent`.
3. For every `needs_agent` note, add a proposal to the same file (keep `source` as anything but `rule:...`, so a re-draft keeps it). Look at the thumbnails and the footage before proposing; a swap or a "more of Elin" proposal is only as good as the picture. Schema: `kind` is `trim`, `swap`, `must`, `never`, `stars`, `move`, `chapter_length`, `script_edit` or `other`; `payload` is a decisions.json fragment without timestamps (`assets`, `order`, `edits`); one short `rationale`; an honest `confidence` from 0 to 1; a stable `id` of your own; `notes` lists the note id(s) answered. A change of mind needs a new id, because a decided id is never offered again. Use `other` with an empty payload for advice you will carry out yourself.
4. `movie-maker review proposals validate --project projects/NAME` and fix every error before you hand the file over. It checks that assets exist, trims fall inside the source, swaps go to usable library assets and story edits are editable paths. Read the warnings.
5. Tell the owner to open the Proposals tab (reload, or connect the folder). When they have accepted and saved, run `movie-maker iterate --plan-only` (it ingests their decisions). A proposal they accepted with kind `other` is yours to carry out.

Don't propose a swap to a candidate with `usable: false` or `in_cut: true` without saying why. Trim by taking the better part of the clip, not only the tail, when you can see which part is better.

## Structure of a film

Sections in order: cold open (music-driven montage, no narration), title, chapters, finale reprise, end card.
A chapter is a map scene (about 3 s), then a montage section carrying the narration, one breathing panorama
(4 to 6 s, no voice), and a closing beat. The score is a cue sheet derived from this edit. Montage cuts snap
to the score's beat grid. Mastering targets I = -16 LUFS, TP <= -1 dBTP.

## Editorial intelligence (v6)

Optional local helpers make the picture follow the words; all are cached and skipped when absent.
- `scripts/caption_assets.py --project P` (captions and keywords per asset, about 2 s each, from Qwen4-35B-A3B),
  `--concepts` (what each narration line could show), `--dialogue` (editor's 0 to 10 judgement of each spoken line).
  It needs the machine's Splash server and has it give the memory back at the end.
- `scripts/plan_dry_run.py --project P --out FILE` plans without rendering and writes the storyboard and notes;
  `scripts/sync_report.py --project P --after FILE --before OLD --out-dir DIR` prints each sentence with the shots under it
  and writes a contact sheet per chapter. LOOK at them. Flagged sentences (REVIEW) are the human's to fix.
- Each `TimelineClip.decision` carries scores, reasons, alternatives, the matched sentence and its confidence.
- Human decisions (`src/editorial/overrides.py`) are honoured: must, never, rating, shot order, pinned slices. In the review page there are no separate Must and Never buttons: one row of stars, 1 star = never use (writes `never`), 5 stars = always use (writes `must`), 2 to 4 = a rating. Keys 1 to 5 set, 0 clears, M is 5 stars, X or N is 1 star. The agent's own rating shows as outlined stars and never implies must or never.

## Manifest schema (brief)

Source of truth: `src/core/manifest.py` (pydantic, `extra` checked). Top level: `title`, `project_id`, `people`,
`cast`, `pronunciations`, `look` (colour preset), `target_duration_sec`, `fps`, `resolution`, `media_dir`,
`output_filename`, `opening_card`, `end_card`, `region`, `editorial` (camera band, sync, dialogue, pacing, focus), `exclude`, `camera_offsets`,
`map`, `cold_open`, `reprise`, `chapters`, `music`. A chapter has `id`, `name`, `center {lat, lon}`, `card`,
`script`, `match`, `min_assets`, `fallback_match`, `ambience_hint`, `prefer`, `map`. Chapters are evaluated in
order and the first matching chapter claims an asset. `match` takes exactly one key per node: `all`, `any`,
`not`, `date {days, start, end, hour_lt, hour_gte}`, `gps {center, radius_km, bbox, lat_gt ...}`, `no_gps`,
`anything`. Use time windows for cameras without GPS. Validate by loading:
`python -c "from src.core.manifest import ProjectManifest as M; M.load('projects/NAME')"`.

## Recipe: remix an existing project

1. `cp -r projects/sample_trip projects/sample_short` (or any project), set a new `project_id` and `output_filename`.
2. Change `target_duration_sec`. Narration scripts must shrink with it (budget words, rerun the lint). Drop or
   merge chapters, reorder them, shorten `cold_open` and `reprise`.
3. Re-pick: `prefer` and `picks` for a different cast of shots, `exclude` for anything the new audience should not see.
4. New palette: edit `music.palette` (bpm, key, energy, captions) for another mood. Movements follow chapters.
5. Render with `--cue-sheet`. Same media, so curation and highlights are cached and it is fast.

## Recipe: a new trip or archive

1. Put the media in a folder (HEIC, JPG, DNG, MOV, MP4; Live Photo pairs are linked). Check it with `movie-maker scan`.
2. `movie-maker init` as above. Look at the sheets. Rename chapters, set cards.
3. Write scripts, set people and pronunciations, add a voice sample under `data/inputs/voice_sample/`
   (10 to 45 s of clean speech) for the cloned narrator.
4. Set `map` tiles (zoom and bbox) if the trip needs maps. A trip without GPS can drop maps by omitting them.
5. Add `music.palette` and render. Then QA and iterate as above.

## Rules of thumb

- Look at pictures. A report of numbers is not a review. Every claim in narration must be visible or sourced.
- Hero and cold-open shots should show the principal people, not strangers.
- At most two shots per real moment per chapter. Different cameras filming the same moment still repeat.
- Fix defects in the manifest first. Touch `src/` only for engine bugs, and keep it free of project strings
  (`tests/test_agnostic.py`).
- Never run `pkill` or `killall` (it can kill another stream's ffmpeg or ACE job). List runs with `movie-maker jobs list` and
  stop one with `movie-maker jobs stop <run_id>`, which signals only that run's process group.
- Heavy models go through `src/core/jobs.py`: wrap new ACE, captioner, F5, whisper or long ffmpeg work in
  `with job("<type>", description=...)` and register long commands with `register_run`. Only one ACE-Step process runs at a
  time and the total memory budget is 48 GB; the lock enforces it, so a blocked job waits instead of starting a second model.
- Docs live in `docs/` with `docs/INDEX.md` as the entry point. Decision records are in `docs/adr/`.
