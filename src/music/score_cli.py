"""Command line for the music director: build, render and plot a cue-sheet score.

    python -m src.music.score_cli --plan PLAN.yaml \
        --palette CUES.yaml --out <dir>/score.wav --candidates 3 --workers 1 --plots <dir>/plots
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def main(argv=None) -> int:
    import yaml

    from .cue_sheet import build_cue_sheet, validate_cue_sheet
    from . import ace_generator as ag

    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, required=True, help="YAML with a `sections:` list")
    ap.add_argument("--palette", type=Path, required=True, help="YAML with music.palette (or a palette mapping)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--candidates", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--plots", type=Path, default=None)
    ap.add_argument("--v4", type=Path, default=None, help="older score WAV to overlay in the whole-film plot")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--no-stretch", action="store_true", help="never reuse a time-stretched cached render: generate every cue whose exact length is not cached")
    ap.add_argument("--regen", nargs="+", default=[], metavar="CUE_ID", help="generate these cues even when a cached render could be stretched")
    ap.add_argument("--max-stretch", type=float, default=None, help="largest length change that reuses a cached render (default 0.03 = 3 percent)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    plan = yaml.safe_load(args.plan.read_text())
    pal = yaml.safe_load(args.palette.read_text())
    pal = pal.get("music", pal).get("palette", pal.get("music", pal)) if isinstance(pal, dict) else pal
    cues = build_cue_sheet(plan["sections"], pal)
    for c in cues:
        print(f"{c.id:14s} {c.start_sec:7.1f}s {c.duration_sec:5.1f}s {c.bpm:3d}bpm {c.keyscale:9s} {c.transition_in:14s} "
              + " ".join(f"{p.rel_time_sec:g}:{p.tag}" for p in c.arc))
    probs = validate_cue_sheet(cues)
    print("plan problems:", probs or "none")
    if args.plan_only:
        return 0
    kw = {"allow_stretch": not args.no_stretch, "force_regen": args.regen}
    if args.max_stretch is not None:
        kw["max_stretch"] = args.max_stretch
    res = ag.compose_score_from_cue_sheet(cues, args.out, n_candidates=args.candidates, workers=args.workers, cache_dir=args.cache, **kw)
    print(json.dumps({"total_sec": res.total_sec, "wall_sec": res.wall_sec, "generation_wall_sec": res.generation_wall_sec,
                      "end_shift_sec": res.end_shift_sec}, indent=1))
    for r in res.cues:
        print(f"{r.id:14s} seed {r.seed:5d} score {r.score:.3f} repaint={r.repainted} bpm {r.bpm_requested}/{r.bpm_measured} gain {r.gain_db:+.1f}"
              + (f" STRETCHED x{r.stretch_ratio:.4f} from {r.stretch_source_duration_sec:.1f}s ({r.bpm_base} bpm)" if r.stretch_ratio != 1.0 else ""))
    if args.plots:
        from . import score_plots as sp

        cache = Path(args.cache or args.out.parent / "ace_cues")
        print(f"{'cue':14s} {'RMS corr raw/final':>20s} {'density corr raw/final':>24s}")
        good = 0
        for c, r in zip(cues, res.cues):
            rep = ag._analyze_cached(c, Path(r.wav), cache, c.duration_sec)
            sp.plot_cue(c, rep, args.plots / f"raw_{ag._safe(c.id)}.png", title_extra=f"seed {r.seed}{' repaint' if r.repainted else ''}")
            _, corr, dcorr, draw = sp.plot_cue_final(c, res.path, rep, args.plots / f"cue_{ag._safe(c.id)}.png", title_extra=f"seed {r.seed}")
            good += draw >= 0.6
            print(f"{c.id:14s} {rep.metrics.get('arc_corr', 0):9.2f} /{corr:6.2f}      {draw:10.2f} /{dcorr:6.2f}")
        print(f"raw density corr >= 0.6 on {good}/{len(cues)} cues")
        sp.plot_score(res.path, cues, args.plots / "score_energy.png", v4_wav=args.v4)
        sp.plot_score_density(res.path, cues, args.plots / "score_density.png", v4_wav=args.v4)
    return 0


if __name__ == "__main__":
    sys.exit(main())
