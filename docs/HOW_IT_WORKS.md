# How it works

This page follows one film from a folder of phone footage to a finished file. It says what happens at each step, which tool does it, and which source folder to read for the details. For what to type, see [USAGE.md](USAGE.md) and [CLI.md](CLI.md).

## The whole process

```mermaid
flowchart TD
    IN1["Photos and videos<br/>HEIC, JPEG, RAW, Live Photos, HDR video"] --> S1
    IN2["Voice recording<br/>10 to 30 seconds"] --> S4

    S1["1. Ingest<br/>dates, places, orientation, colour format"] --> S2
    S2["2. Curate<br/>drop junk and duplicates, rate, find the best moments"] --> S3
    S3["3. Write the story<br/>chapters, cards, narration, music brief"] --> S4
    S4["4. Narrate and plan<br/>speak the script, give each sentence its shots"] --> S5
    S5["5. Score<br/>generate music to fit the plan, move cuts to the beat"] --> S6
    S6["6. Render<br/>maps, titles, colour, motion, transitions"] --> S7
    S7["7. Mix and master<br/>narration, clip sound, music, ambience"] --> S8
    S8["8. Check<br/>automatic quality checks on the finished file"] --> OUT["Film, HDR version, captions,<br/>delivery files"]

    OUT --> R["9. Review page<br/>ratings, trims, notes"]
    R -->|"your decisions"| S4

    classDef people fill:#fde8c8,stroke:#b7791f,color:#1a1a1a
    class S3,R people
```

The two orange steps are where people and the agent decide. Everything else is done by the engine, and gives the same plan for the same inputs.

## Three roles

```mermaid
sequenceDiagram
    actor You
    participant Agent as Agent (director)
    participant Engine as Engine (movie-maker)

    You->>Agent: Footage folder, voice sample, what the film is about
    Agent->>Engine: init
    Engine-->>Agent: Draft chapters and a contact sheet for each
    Engine-->>You: Setup page
    You->>Engine: Chapter names, cameras, runtime, title
    Agent->>Agent: Looks at the contact sheets
    Agent-->>You: Draft script, cards and music brief
    You->>Agent: Corrections and approval
    Agent->>Engine: iterate --plan-only
    Engine-->>You: Review page with the plan
    You->>Agent: Go ahead and render
    Agent->>Engine: render --cue-sheet
    Engine-->>You: Film and quality report
    You->>Engine: Ratings, trims and notes in the review page
    Agent->>Engine: Turns notes into proposals, starts the next round
```

The agent never needs to touch the code for a film. Everything about one film is in `projects/<name>/story.yaml`, which either of you can read and change.

## 1. Ingest

`src/ingest/`

The engine reads every file's capture time, camera and GPS position. It pairs the still and the video of a Live Photo, develops RAW files, works out which way up each clip is, and brings phone HDR video (HLG, Dolby Vision 8.4) and ordinary footage into one colour space. Your originals are never changed. The one thing that can be written beside them is a rating file (`.xmp`), and only if you ask for it.

## 2. Curate

`src/curate/`

```mermaid
flowchart TD
    A["Every photo and clip"] --> B{"Screenshot, document,<br/>map, shop shelf?"}
    B -->|yes| X["Left out, with the reason"]
    B -->|no| C["Measure sharpness, shake, exposure,<br/>faces, movement and sound"]
    C --> D["Rate from 1 to 5 stars"]
    D --> E{"Nearly the same as another<br/>shot taken close in time?"}
    E -->|yes| F["Keep the best of the group"]
    E -->|no| G["Keep"]
    F --> H["Find the best few seconds of each clip"]
    G --> H
    H --> I["Group by time and place<br/>into chapters"]
```

Apple's Vision framework finds faces, reads text and measures how alike two pictures are. SoundAnalysis listens for laughter, surf or speech. For each clip the engine samples five frames a second to find the moment worth showing: movement of the subject rather than of the camera, in focus, without the wobble at the start and end.

Optional extra: a vision model running on your own Mac writes a caption for each shot. That helps the planner match pictures to words.

## 3. Write the story

`projects/<name>/story.yaml`, read by `src/core/manifest.py`

This is the creative step. The agent looks at each chapter's contact sheet and drafts, with you:

- **Chapters:** which photos belong to each, by date, time and place.
- **Cards:** the titles on screen.
- **Narration:** first person, in your words, about 2.4 words for each second. It may claim only what the footage or its timestamps support.
- **The music brief:** see [Score](#5-score).

```yaml
chapters:
- id: cluster_1
  name: Arrival in Funchal
  card: {kicker: CHAPTER I, title: Funchal, subtitle: Arrival · Harbour at Dusk}
  script: We came to Madeira with two phones, one suitcase each, and no plan beyond breakfast.
  match:
    date: {days: ['2025-05-12']}
```

The full example is [`projects/sample_trip/story.yaml`](../projects/sample_trip/story.yaml), an invented trip with nine chapters.

## 4. Narrate and plan

`src/voice/`, `src/director/`

The voice comes first, because its real length decides how long each shot lasts.

```mermaid
flowchart TB
    subgraph R1[" "]
        direction LR
        S["Script"] --> L["Pronunciation list<br/>foreign names respelled"] --> F["F5-TTS<br/>one take per sentence"]
        V["Your voice recording"] --> F
        F --> T["Timed sentences"]
    end
    subgraph R2[" "]
        direction LR
        K["Rated shots"] --> M["Match words with pictures<br/>labels, captions,<br/>time of day, people"]
        M --> P["Storyboard<br/>which shot, how long, why"] --> Q["Weak matches<br/>flagged for you"]
    end
    R1 --> R2
    style R1 fill:none,stroke:none
    style R2 fill:none,stroke:none
```

**Voice.** [F5-TTS](https://github.com/SWivid/F5-TTS) copies the sound of a short recording of you. Foreign words get a phonetic respelling from espeak-ng or Wiktionary, which you can hear and correct in the review page. Sentences are kept on disk, so changing one line re-records only that line.

**Pictures under words.** For each sentence the planner looks for shots that show what it says. A line about a harbour at dusk looks for a harbour, taken in the evening. Every choice is stored with its score, the reasons and the alternatives. When nothing fits well, the sentence is flagged instead of being passed off as a match.

**Shape.** A film opens with a fast montage, then a title. Each chapter has an animated map, a narrated montage, a quiet wide shot with no voice, and a closing beat. A short reprise and an end card finish it. The planner also uses good spoken moments from your clips, and pairs a photo with the shot of the person taking it.

## 5. Score

`src/music/`

The music is written for this edit, not picked from a library. The agent writes the brief and the engine turns it into timed cues.

```mermaid
flowchart TD
    A["Agent writes the music brief<br/>instruments, mood, tempo, key,<br/>energy for each section"] --> B["Cue sheet<br/>one cue per part of the film,<br/>timed to the plan"]
    P["Storyboard with exact times"] --> B
    B --> C["ACE-Step 1.5 generates<br/>three versions of each cue"]
    C --> D{"Critic<br/>follows the energy curve?<br/>no singing, no clipping, no gaps?"}
    D -->|"none good enough"| C
    D -->|"best version"| E["Assemble<br/>crossfades on the bar, hits on the title,<br/>ending timed to the last card"]
    E --> F["Find the beats"]
    F --> G["Move picture cuts<br/>to the nearest beat"]
```

A section of the brief (the `palette`) looks like this:

```yaml
music:
  palette:
    sections:
      cold_open:
        caption: driving cinematic strings ostinato, rhythmic nylon guitar, taiko toms, instrumental
        bpm: 120
        key: A minor
        energy: 7
        peak: 10
        ending: stop
```

[ACE-Step](https://github.com/ace-step/ACE-Step-1.5) generates the audio on your Mac. The critic is code that measures the result, not a language model. If a later edit changes a cue's length by 3 percent or less, the music is stretched without changing its pitch, so you keep the score you liked.

You can also supply your own track with `--score-wav`, or render without music.

## 6. Render

`src/render/`, `src/geo/`

- **Colour:** each shot's white balance and exposure are corrected first. One look is then applied to photos and video alike, with an optional mood per chapter.
- **Motion:** slow pans and zooms on stills, placed so that faces stay in frame.
- **Maps:** satellite maps with an animated route between chapters.
- **Titles and captions:** drawn with the fonts on your Mac.
- **Output:** 4K in both SDR and HDR (HLG) by default, or 1080p SDR.

FFmpeg does the encoding.

## 7. Mix and master

`src/audio/`

Four layers are mixed: narration, the clips' own sound, music, and background sound taken from your footage. Because the engine knows exactly when each sentence starts, it lowers the music just before the voice and brings it back after. The master is set to -16 LUFS with peaks under -1 dBTP, and a limiter catches the few peaks above that.

## 8. Check

`src/qa/`

Each finished film is examined before it is called done:

| Check | Looks for |
| :--- | :--- |
| Orientation | Sideways shots |
| Repeats | The same moment shown twice |
| Picture | Frozen or black frames where none belong |
| Sound | Clicks, clip speech under narration, loudness of each section |
| Text | Titles outside the safe area |
| Colour | Clipped highlights, odd skin tones, jumps between shots (warnings only) |
| File | Streams, duration, HDR tags, rotation |

If a check fails, the film is still written but the command says so and exits with an error.

## 9. Review and render again

`src/editorial/`

The review page is a local file that opens in your browser. It shows each shot with its sentence, rating, reasons and alternatives. You can rate, trim, reorder, edit the script, fix a pronunciation, or leave a note such as "too long".

```mermaid
flowchart TD
    A["You leave a note<br/>'use the other shot'"] --> B{"Simple wording?"}
    B -->|yes| C["Built-in rule<br/>drafts an edit"]
    B -->|no| D["Agent looks at the footage<br/>and drafts an edit"]
    C --> E["Proposals tab"]
    D --> E
    E --> F{"You decide"}
    F -->|accept| G["Goes into the next plan"]
    F -->|reject| H["Nothing changes"]
```

## Starting, stopping and re-using work

```mermaid
flowchart TB
    subgraph R1[" "]
        direction LR
        prepare --> plan --> score --> snap["snap<br/>(cuts to beats)"] --> picture
    end
    subgraph R2[" "]
        direction LR
        audio --> encode --> qa["film_qa"] --> delivery
    end
    R1 --> R2
    style R1 fill:none,stroke:none
    style R2 fill:none,stroke:none
```

A render is a series of stages, each saved when it finishes. After a crash or a stop, `--resume` checks that the inputs and outputs of each stage are unchanged and starts at the first one that has to run again. An HDR film adds its own picture, encode and check stages.

The large models take turns. A scheduler (`src/core/jobs.py`) keeps their combined memory under a budget of 48 GB, which you can change with `MOVIE_MAKER_MEM_BUDGET_GB`.

## What leaves your Mac

Your photos, videos, voice recording, script and finished film are processed on your Mac. The engine uploads none of them. It does use the network for:

| Service | What it is sent | When |
| :--- | :--- | :--- |
| Esri World Imagery | Which map tiles to fetch, which shows the area of your trip | Animated maps |
| OpenStreetMap tiles | The same | Only if you allow it as a fallback |
| OSRM route server | The start and end coordinates of a drive | Map routes by road |
| Wiktionary | The single word being looked up | Pronunciation |
| GitHub, Hugging Face, Homebrew | Ordinary download requests | Installing tools and models |

Two things to know:

- **Your agent may be a cloud service.** If you direct the film with one, whatever it reads, including contact sheets and your script, goes to that provider under its terms. Working by hand avoids this.
- **Finished films carry metadata.** The film can hold its title, date and place, and a record of how it was made. Check it before you share a film publicly.

## Tools and licences

| Tool | Used for | Terms |
| :--- | :--- | :--- |
| [FFmpeg](https://ffmpeg.org) | Decoding, effects, encoding | GPL or LGPL, depending on the build |
| [F5-TTS](https://github.com/SWivid/F5-TTS) | Cloned narration | Code MIT. **Pre-trained weights CC-BY-NC: non-commercial** |
| [ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) | Generated score | MIT |
| [MLX Whisper](https://github.com/ml-explore/mlx-examples) | Speech recognition with word times | MIT |
| [espeak-ng](https://github.com/espeak-ng/espeak-ng) | Phonetics of foreign words | GPL v3 |
| [librosa](https://librosa.org), NumPy, SciPy, Pillow | Beats, signal processing, drawing | Permissive open-source licences |
| Apple Vision, SoundAnalysis, Core Image | Faces, text, similarity, sounds, RAW | Part of macOS, not open source |
| [Splash](https://github.com/incoai/splash) and a vision model | Optional captions | See each project |
| Esri World Imagery | Satellite map pictures | A web service with its own terms, which include attribution |
| [OpenStreetMap](https://www.openstreetmap.org/copyright), [OSRM](https://project-osrm.org) | Fallback map tiles, road routes | ODbL data, attribution required |

**Before you publish a film that has maps,** credit the map source, for example on the end card or in the description. The engine does not draw that credit for you.

Licences change, so check each project's own page before you rely on this table.
