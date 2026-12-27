# CONTEXT: movie-maker domain vocabulary

Glossary only: the terms the code, plans and skills share. Implementation detail lives in the code and the guides (see `INDEX.md`).

**Manifest**: the per-project file `projects/<name>/story.yaml` holding everything specific to one archive (people, chapters, scripts, cards, picks, excludes, music palette, look, target runtime). The engine reads it into `ProjectManifest` (`src/core/manifest.py`) and stays asset-agnostic. A remix is a copied manifest.

**Chapter**: one geographic and temporal block of the story, claimed from the asset pool by declarative `match` rules (first matching chapter wins). It has a card, a narration script, a map scene and a montage.

**Section**: a top-level span of the film timeline. In order: cold open, title, chapters, reprise, end.
- **Cold open**: a 20 to 25 s music-driven montage of the best moments, no narration, ending on a downbeat into the title.
- **Title**: the opening card ("Nine Harbours"), cut on the score's entry hit.
- **Reprise**: the finale montage of the principal people together under the score's climax, before the end card.
- **End**: the dedication card with credits, under the resolving cadence.

**Map scene**: the roughly 3 s animated route map that opens a chapter. It hard-cuts in and dips through black into the chapter's first shot.

**Montage**: the run of short shots (about 1.6 to 3.2 s, panoramas longer) that carries a chapter's narration. Cuts snap to the beat grid.

**Breathing window**: a planned 4 to 6 s stretch per chapter with no narration, on the chapter's best panorama, where the music lifts. Narration must end before it starts.

**Mood**: an optional creative grade of one chapter's shots (`mood:` in the manifest, `src/render/mood.py`), applied after the film look. Default none.

**Camera match**: the step after the per-shot correction that compares a shot of the second phone with trusted shots of the first phone taken at the same place a few minutes earlier or later, and applies a small, bounded white-balance gain where the shot's own correction was unsure (`src/render/camera_match.py`). The chapter's **reference** is the camera with more shots in it and its most trusted shot, or a shot a person names.

**Closing beat**: the last one or two people-forward shots of a chapter, ending it on a human note.

**Moment**: shots within about 3 minutes and about 150 m of each other regardless of camera. A chapter shows at most two shots per moment.

**Hero shot**: a shot chosen for the cold open, reprise or breathing window. Scored from principal presence, scenic score, motion highlight and sharpness, with a penalty for strangers.

**Principal people**: the two most frequent recurring identities found by clustering face crops. Used to keep strangers out of hero shots.

**Highlight window**: the best sub-interval of a video clip for the requested length, chosen by motion, sharpness, faces, stability, exposure and audio interest (`src/curate/highlights.py`).

**Beat grid and snap**: the tempo and onset times detected on the composed score. Montage cut points move to the nearest beat within about 150 ms, never across chapter boundaries.

**Cue sheet**: the score as a list of cues derived from the edit, one per section (or paired chapters), each with start, duration, BPM, key, energy plan and arrangement. The manifest's `music.palette` supplies the musical intent.

**Tier (sparse, mid, full)**: the arrangement density of a cue region. A cue is generated sparse, then denser cover layers are spliced in by tier along the energy plan.

**Density**: measured textural fullness of the score (onset flux, percussive ratio, bandwidth, low end), compared with the target arc by the critic. Distinct from loudness.

**Look and LUT fingerprint**: a named colour preset (for example `atlantic`) realised as a generated 3D LUT. Its fingerprint is part of every cache key, so a grade change re-renders exactly what it touches.

**Ambience bed**: a per-chapter bed of real location sound extracted from that chapter's own clips and looped under the narration (about -30 LUFS short-term). A chapter without usable audio borrows a neighbour's.

**Master**: a finished, delivered MP4 of the film at the project's frame size (3840x2160 by default, 1920x1080 when the project says so), 30 fps, AAC 48 kHz mastered to -16 LUFS and a true peak of -1 dBTP, checked by `scripts/validate_master.py`. A film has the SDR master `<stem>.mp4` (H.264, BT.709) and, by default, the HDR master `<stem>.hdr.mp4` (HEVC Main10, HLG BT.2020) beside it (`outputs:` in the manifest).

**Diffuse white and graphics white**: the level of a white shirt or a white title in the HDR master, 203 nits (BT.2408 reference white, HLG signal 0.75). The HDR grade puts the camera's own diffuse white and every card and lower-third there, so video and graphics agree; highlights above it roll off toward 1000 nits. The SDR master keeps video 0.66 stop lower to leave room for its highlights, so the film QA expects that offset between the two masters.

**Cache mode (lean, full)**: which render intermediates stay on disk after the picture is made (`cache:` in the manifest, `src/render/diskbudget.py`). Full keeps mezzanines, shots and join groups; lean keeps only the join groups and is the default for a 4K film.

**Narration unit**: one narrated sentence, or one clause of a long sentence, with its start and end on the chapter timeline (from per-sentence synthesis, ASR of the voiceover, or a syllable estimate). The planner places shots under units (`src/director/syncplan.py`).

**Anchor and context shot**: an anchor is a shot whose content matches the words of a unit (a boat under the sentence about boats). Context shots fill the rest of the unit from the same time and place. A unit with concrete words and no match is flagged for the human; an abstract line ("It was the right thing to say.") is not.

**Match confidence**: an evidence score from 0 to 1 that a shot shows what the words say (label, OCR, caption, expected-visual and time-of-day hits, several hits agreeing). It is not a probability. Recorded on the shot's `decision`.

**Dialogue feature**: a shot whose point is the clip's own speech, trimmed to complete sentences on word boundaries (`dialogue_feature=True`, transcript in `dialogue_text`). Narration never overlaps it; it plays before or after the chapter's narration.

**Reaction pair**: two shots from different cameras seconds apart, one of a scene and one of the person photographing it, cut back to back. An explicit exception to the moment rule (E10).

**Focus gate**: every still must be sharp where its subject is (face crops when faces are judgeable) relative to the median of its camera, no exceptions except a human must-use, which is flagged.

**Camera band**: the secondary cameras together are held to a soft 15 to 35 % band of screen time on merit, with no quota (`editorial.camera_share_band`).

**Earned hold**: a shot allowed to run up to about 8 s because it earned it (long calm take, hero still, slow motion, five-star pick). Other shots keep the section's rhythm.

**Slow motion and time lapse**: a clip captured at 100 fps or more is slow-motion material and is retimed (`TimelineClip.speed`); a silent clip with a still camera and frames that jump is a time lapse. Detected from metadata and a measured signature (`src/curate/motion_kind.py`).
