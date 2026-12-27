#!/usr/bin/env python3
"""Plan a project's film without rendering anything and write the storyboard (the v6 editorial review artifact).

    .venv/bin/python scripts/plan_dry_run.py --project projects/<name> --out data/outputs/<name>_v6.storyboard.json

Uses cached voiceovers for narration lengths and sentence timing when they exist (no synthesis), the cached analyses
and transcripts, and ignores the manifest's plan lock so chapter lengths follow what the material earns.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.manifest import ProjectManifest  # noqa: E402
from src.director.dry_run import plan_dry_run  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lineage", nargs="*", default=[], help="extra run ids whose human shot order still applies to this plan")
    ap.add_argument("--keep-lock", action="store_true", help="honour the manifest's plan lock")
    ap.add_argument("--allow-fallback", action="append", default=[], metavar="KIND",
                    help="with --synthesize: accept a fallback instead of failing, e.g. say_voice (robot voice timings)")
    ap.add_argument("--synthesize", action="store_true", help="synthesize the narration per sentence (lexicon applied, cached) like the render does, then plan with real timings")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    m = ProjectManifest.load(a.project)
    voice_sample = None
    if a.synthesize:
        from src.cli import _voice_sample
        voice_sample = _voice_sample(m)
    res = plan_dry_run(m, Path(a.out), lineage=a.lineage, keep_lock=a.keep_lock, synthesize=a.synthesize,
                       allow_fallbacks=a.allow_fallback, voice_sample=voice_sample)
    print(res.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
