# Sample project: sample_trip

An invented project kept as a worked example: Jon and Elin, two made-up people, spend a week in Madeira. Nine chapters, two phones, one narrator. The places are real. The people, dates, script and file names are not, and there is no footage, so it does not render.

## What is here

| File | What it shows |
| :--- | :--- |
| `story.yaml` | The whole film: people and camera models, chapter `match` rules, narration scripts, cards, pronunciations, cold open and reprise, the music palette (the cue sheet), 4K HDR output settings and delivery presets. |
| `lexicon.yaml` | The foreign-word pronunciation lexicon the review page edits. The respellings come from espeak and nobody has listened to them. |
| `validation_spec.json` | The expectations the master validator checks a render against. |
| `plan.lock.json` | Chapter lengths in seconds (`plan_lock` in the manifest). It keeps lengths, and so the cached score, fixed while shots are swapped. The numbers are examples. |

To see the pipeline run without any media, use `uv run movie-maker selftest`, which builds a small project from generated media and renders it.

## Using it as a template

```bash
mkdir -p projects/my-trip
cp projects/sample_trip/story.yaml projects/my-trip/story.yaml
```

Then change `project_id`, `title`, `people`, `cast`, the chapters and the scripts. Or let `movie-maker init` draft a manifest from your own folder, which is the normal route (see the [README](../../README.md#make-your-first-film)).
