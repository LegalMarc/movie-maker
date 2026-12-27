# Usage modes

Six ways to use Movie Maker. The first is what it was built for. The commands assume you have done the [install](../README.md#install) and that `uv run movie-maker selftest` passes.

```mermaid
flowchart TD
    Q{"What do you have?"}
    Q -->|"A folder of trip footage"| M1["1. Story film"]
    Q -->|"A film that needs changes"| M2["2. Review rounds"]
    Q -->|"A finished project,<br/>a new audience"| M3["3. Remix"]
    Q -->|"A film to finish<br/>in an editing program"| M4["4. Hand-off"]
    Q -->|"A web app to show"| M5["5. Screen demo"]
    Q -->|"One job to do"| M6["6. Single tools"]
```

| Mode | You bring | You get |
| :--- | :--- | :--- |
| [Story film](#1-story-film-the-main-mode) | Photos, videos, a voice recording | A narrated, scored film with maps and titles |
| [Review rounds](#2-review-rounds) | Ratings, trims, notes | The next version, rendering only what changed |
| [Remix](#3-remix) | An existing project | A shorter or different film from the same footage |
| [Hand-off](#4-hand-off-to-an-editor) | A rendered film | A timeline and separate sound files for an editor |
| [Screen demo](#5-screen-demo) | A running web app and a script | A narrated demo video |
| [Single tools](#6-single-tools) | Footage or a finished film | One result, such as captions or a quality report |

## 1. Story film (the main mode)

You came home with hundreds of photos and clips. This mode turns them into a film of several minutes that tells what happened, in your voice, with music written for it.

```mermaid
flowchart TD
    A["Copy the footage into a folder"] --> B["Record 10 to 30 seconds of your voice"]
    B --> C["init<br/>sorts the footage, drafts chapters"]
    C --> D["Setup page<br/>name chapters, cameras, runtime"]
    D --> E["Agent studies the contact sheets<br/>and drafts script and music brief"]
    E --> F{"Do you like the script?"}
    F -->|"not yet"| E
    F -->|yes| G["iterate --plan-only<br/>see the plan before rendering"]
    G --> H{"Right shots under<br/>the right words?"}
    H -->|"change it"| G
    H -->|yes| I["render --cue-sheet<br/>voice, music, picture, checks"]
    I --> J["Watch it, then go to<br/>review rounds"]
```

**Ask an agent.** Open the repository in Claude Code or another coding agent, and say what you want:

> Use the movie-maker skill. The photos and videos from our week in Madeira are in ~/Pictures/madeira. My voice sample is in data/inputs/voice_sample. Draft a film of about seven minutes. Keep it dry and a little funny, and let the music build towards the last evening. Show me the script before you render.

Good things to tell it: who the people are and which phone is whose, what the trip was about, the moments that must be in, anything that must stay out, and the tone.

**Or do it by hand:**

```bash
uv run movie-maker init --media-dir ~/Pictures/madeira --out projects/madeira/story.yaml --title "Madeira"
# finish the setup page that opens, then:
uv run movie-maker init --apply-setup --out projects/madeira/story.yaml
# write script, card and music.palette in projects/madeira/story.yaml, then:
uv run movie-maker iterate --project projects/madeira --plan-only
uv run movie-maker render --project projects/madeira --cue-sheet
```

**Your voice recording** matters more than any setting. Use 10 to 30 seconds of one person speaking naturally in a quiet room, with no music and no echo. `movie-maker voice pick-reference` finds the cleanest stretch of a longer recording. Clone only your own voice, or the voice of someone who has agreed to it.

**No voice or music model installed?** The render stops and says so. `--allow-fallback say_voice` uses the built-in macOS voice, `--score-wav FILE` uses a track you supply, and `--skip-music` leaves music out.

## 2. Review rounds

The first version is a draft. Most of the quality comes from two or three rounds of review.

```mermaid
flowchart TB
    subgraph R1[" "]
        direction LR
        A["Open the<br/>review page"] --> B["Rate, trim,<br/>reorder, comment"] --> C["Save"]
    end
    subgraph R2[" "]
        direction LR
        D["Agent turns notes<br/>into proposals"] --> E["You accept<br/>or reject"] --> F["iterate,<br/>then review again"]
    end
    R1 --> R2
    style R1 fill:none,stroke:none
    style R2 fill:none,stroke:none
```

```bash
uv run movie-maker review open --project projects/madeira            # rate, trim, comment, save
uv run movie-maker review proposals draft --project projects/madeira # simple notes become proposed edits
uv run movie-maker iterate --project projects/madeira --plan-only    # see the new plan
uv run movie-maker iterate --project projects/madeira --cue-sheet    # render the next version
```

One star means never use this shot and five stars means always use it. Run `movie-maker review watch` in a second terminal to get working Preview buttons: a chapter at 540p in about a minute, without starting any model.

Use Chrome, Edge or Arc, since the page saves straight into the project folder and other browsers do not allow that.

## 3. Remix

Make a two minute version for friends, or a film about one person, from footage you have already sorted.

```bash
cp -r projects/madeira projects/madeira-short
```

In the new `story.yaml`, change `project_id` and `output_filename`, lower `target_duration_sec`, shorten the scripts to match, and drop or merge chapters. A new `music.palette` gives it another mood. Delete the copied `review/` folder if you want to start with no earlier decisions. The footage analysis is already saved, so this is quicker than the first film.

Or ask an agent: "Make a two minute version of projects/madeira for my parents, with more of the food and none of the hiking."

## 4. Hand-off to an editor

```bash
uv run movie-maker handoff --project projects/madeira --master data/outputs/madeira.mp4
```

This writes the cut as FCPXML (Final Cut Pro, DaVinci Resolve) and OpenTimelineIO, separate narration, dialogue, music and ambience files, and a note of what has to be redone in the editor, such as the colour grade and the zooms. The timeline points at your original files.

## 5. Screen demo

A second skill, [`screen-demo`](../.agents/skills/screen-demo/SKILL.md), uses the same cloned voice to narrate a real web app being used in Chrome.

```mermaid
flowchart TB
    subgraph R1[" "]
        direction LR
        A["Look through<br/>the app"] --> B["Write the script<br/>demo.yaml"] --> C["Speak it<br/>narrate.py"]
    end
    subgraph R2[" "]
        direction LR
        D["Film the browser<br/>take.mjs, paced<br/>to the voice"] --> E["Assemble<br/>zooms, pointer,<br/>captions"] --> F["Compare the<br/>finished speech<br/>with the script"]
    end
    R1 --> R2
    style R1 fill:none,stroke:none
    style R2 fill:none,stroke:none
```

Start from [`example/`](../.agents/skills/screen-demo/example). It needs less than a film does: no music model and no footage. On a Mac with 16 GB, set `NARRATE_HALF=1` for the voice.

> Use the screen-demo skill to make a two minute demo of the app on localhost:3000. Show signing up and creating a first project.

## 6. Single tools

Each step also works alone. `--help` on any command lists its options.

| Job | Command |
| :--- | :--- |
| See what is in a folder: dates, places, Live Photos | `movie-maker scan` |
| Rate footage and find duplicates | `movie-maker curate` |
| See the storyboard without rendering | `movie-maker plan` |
| Preview one chapter in about a minute | `movie-maker preview` |
| Check a finished film | `movie-maker qa` |
| Make SRT and WebVTT captions | `movie-maker captions` |
| Make files for YouTube, phones, TV or an archive | `movie-maker deliver` |
| Add chapters, title, date and place to a film | `movie-maker metadata` |
| Try voice settings side by side | `movie-maker voice audition` |
| Free disk space (lists first, deletes only with `--apply`) | `movie-maker clean` |
| Find out why something does not run | `movie-maker doctor` |

## If something goes wrong

| What you see | What to do |
| :--- | :--- |
| Anything on a new machine | `movie-maker doctor`: each problem comes with a fix |
| The render was interrupted | Run the same command again with `--resume` |
| The film was made but the command failed | A quality check failed. The report names it. Fix it, or accept it with `--allow-qa-fail` |
| Not enough disk space | `movie-maker clean` shows what can go |
| A name is mispronounced | Fix it in the review page's Pronunciation tab |
| A sentence has the wrong picture | Swap the shot in the review page, or leave a note |
| Something is still running | `movie-maker jobs list`, then `movie-maker jobs stop RUN_ID` |
