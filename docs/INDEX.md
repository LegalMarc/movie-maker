# Docs index

<!-- docs-sync
roots: docs/ README.md AGENTS.md projects/sample_trip/README.md
exclude: vendor/ node_modules/ .venv*/ .claude/ .git/ .next/ coverage/ .terraform/ .pytest_cache/ docs/adr/0000-template.md
code: scripts/ src/ tests/
-->

Read this file first. Each line: `path` — one-sentence scope. anchors: heading-slugs. covers: code globs.

## (root)
- `AGENTS.md` — Harness-neutral instructions for coding agents: where to start, the rules (no archive details in src, one heavy model at a time, update docs with code) and the commands. anchors: what-this-repository-is, start-here, rules, commands covers: src/**, scripts/dev/**
- `README.md` — Public entry point: what the tool does, what it needs (Apple Silicon Mac, ffmpeg, models), install, doctor and selftest, a first film step by step, the bundled sample project, the documentation map, status and limits. anchors: what-it-can-do, who-does-what, what-happens-to-your-footage, what-you-need, install, check-the-install, make-your-first-film, the-sample-project, documentation, status-and-limits covers: src/cli.py, src/core/doctor.py, pyproject.toml

## docs/
- `docs/CLI.md` — Command reference. Media folder layout and CLI quick start: `doctor` (machine checks, src/core/doctor.py), captions, the metadata command that adds chapters and provenance to a master, resuming a render (`--resume`), the `selftest` end-to-end check, delivery files (`deliver`), jobs, `iterate` (one command review round), `preview` (one chapter or shot at 540p) and how to run the tests. anchors: where-to-put-your-media, commands, docker-legacy-not-the-supported-path covers: scripts/**, src/cli.py, src/core/doctor.py
- `docs/HOW_IT_WORKS.md` — The process from footage to film with flowcharts: roles of owner, agent and engine, each step and its tool, scoring, checks, resume, what leaves the Mac, tools and licences. anchors: the-whole-process, three-roles, 5-score, what-leaves-your-mac, tools-and-licences covers: src/**
- `docs/USAGE.md` — The six usage modes (story film, review rounds, remix, hand-off, screen demo, single tools) with flowcharts, example requests to an agent, commands and a troubleshooting table. anchors: 1-story-film-the-main-mode, 2-review-rounds, 3-remix, 4-hand-off-to-an-editor, 5-screen-demo, 6-single-tools, if-something-goes-wrong covers: src/cli.py, scripts/screen_demo/**
- `docs/CONTEXT.md` — Domain vocabulary: manifest, chapter, section, montage, breathing window, cue sheet, tier and the other terms the code and docs share.
- `docs/DEVELOPMENT.md` — Setting up a second machine, what is not in git, code layout, tests, branches, documentation rules and how to continue the work with a person or any coding agent, including the screen-demo tools. anchors: set-up-a-second-machine, what-is-not-in-git, code-layout, tests-and-checks, branches, documentation-rules, continuing-the-work, working-with-a-coding-agent covers: src/**, scripts/dev/**, tests/**, scripts/screen_demo/**

## docs/adr/
- `docs/adr/0002-captioner-qwen4-on-splash.md` — Why captions, concept expansion and dialogue scores run on Qwen4-35B-A3B in the machine's shared Splash server: the measured comparison with Qwen3.8 on oMLX, why there is no private server any more, where the key comes from. anchors: status, context, decision, consequences, date covers: src/curate/captions.py, scripts/caption_assets.py
- `docs/adr/0001-captioner-qwen38-on-omlx.md` — Superseded by 0002. Why captions, concept expansion and dialogue judging run on Qwen3.8-27B through oMLX instead of Qwen3.5 on LM Studio: the measured comparison (speed, memory, blind quality), why the captioner ran a private server instead of the machine's oMLX service, and how to go back. anchors: status, context, decision, consequences, date

## docs/plans/
- `docs/plans/2026-12-17-director-and-perception-roadmap.md` — Proposed (not started): where the project stands against the original design spec, findings F1 to F8 on how editorial decisions are made, options O1 to O7 for better ones, the perception tools G1 to G8 worth adding or skipping, and how to start. anchors: where-the-project-stands-against-the-original-design-spec, findings-about-how-editorial-decisions-are-made-today-stage-4, options-for-better-editorial-decisions, perception-tools-from-the-spec-and-what-each-would-add, how-to-start, decisions-to-make covers: src/director/**, src/curate/**, src/audio/**

## projects/sample_trip/
- `projects/sample_trip/README.md` — The bundled sample project: an invented trip, what each tracked file shows and how to use it as a template. anchors: what-is-here, using-it-as-a-template covers: projects/sample_trip/**
