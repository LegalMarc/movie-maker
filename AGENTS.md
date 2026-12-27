# Instructions for coding agents

This file is for any agent or harness (Claude Code, Codex, or another). Read it, then [docs/INDEX.md](docs/INDEX.md).

## What this repository is

A local pipeline that turns phone photos and video into a finished memoir film on an Apple Silicon Mac. One film is one manifest, `projects/<name>/story.yaml`. The engine in `src/` is asset-agnostic.

## Start here

1. `docs/INDEX.md` lists every document with a one-sentence scope, section anchors and the code it covers. Jump to the section you need. Do not scan the tree.
2. `docs/DEVELOPMENT.md` for setup, layout, branches and how to continue.
3. `docs/CONTEXT.md` for the vocabulary.
4. `.agents/skills/movie-maker/SKILL.md` to make or iterate on a film, `.agents/skills/screen-demo/SKILL.md` to make a narrated demo of a web app.

## Rules

- Nothing about one archive (place names, dates, people) goes into `src/`. It belongs in the project's `story.yaml`.
- Run `uv run pytest` and `uv run movie-maker selftest` before you commit. Do not commit with a failing test.
- Do not run a full render, ACE-Step, the captioner or any heavy-model job unless you were asked to. `movie-maker iterate --plan-only` is safe: it renders nothing.
- Run one heavy model at a time. The job scheduler enforces a memory budget (`src/core/jobs.py`). Stop a run with `movie-maker jobs stop <run_id>`, never `pkill`.
- Do not write a film's title, description or date for the owner. They write those in the review page.
- When a render defect shows up, fix it in the manifest (exclude, pick, script, palette) or in the engine with a test. Do not special-case one film in `src/`.
- Update the documents that describe changed behaviour, and their INDEX line, in the same commit.
- Commit early on a branch.
- Never commit media, caches, model weights or secrets. `.gitignore` covers the usual folders. Check `git status` before a commit.

## Commands

```bash
uv sync
uv run movie-maker doctor
uv run pytest
uv run movie-maker selftest
uv run movie-maker iterate --project projects/<name> --plan-only
```

All commands are documented in `docs/CLI.md`.
