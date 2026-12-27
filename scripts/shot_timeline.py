#!/usr/bin/env python3
"""List every shot of a rendered storyboard with its start time on the final timeline.

    .venv/bin/python scripts/shot_timeline.py data/outputs/<name>.storyboard.json [--json out.json]

Columns: start, end, section, asset, type, camera, speed, flags (dialogue, pair, breathing), motion, matched sentence.
Used by the visual QA to turn a contact-sheet time into an asset id.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.models import NarrativeStoryboard  # noqa: E402
from src.director import layout as L  # noqa: E402
from src.render.transitions import compute_layout  # noqa: E402


def timeline(sb: NarrativeStoryboard) -> list:
    segs, ins = L.build(sb)
    starts, total = compute_layout(segs, ins)
    clips = {f"clip:{c.clip_id}": c for c in L.all_clips(sb)}
    rows = []
    for seg, st in zip(segs, starts):
        c = clips.get(seg.path)
        row = {"start": round(st, 2), "end": round(st + seg.duration_sec, 2),
               "path": seg.path, "kind": getattr(seg, "kind", "")}
        if c is not None:
            row.update(asset=c.asset_id, type=c.media_type, camera=c.camera_model, section=c.section, speed=c.speed,
                       dialogue=bool(c.dialogue_feature), pair=c.pair_id, breathing=c.is_breathing, motion=c.motion_effect,
                       sentence=getattr(c.decision, "matched_sentence", None), dur=round(c.duration_sec, 2))
        rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("storyboard")
    ap.add_argument("--json")
    a = ap.parse_args()
    sb = NarrativeStoryboard.model_validate_json(Path(a.storyboard).read_text())
    rows = timeline(sb)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1, default=str))
    for r in rows:
        fl = ",".join(x for x in ("D" if r.get("dialogue") else "", f"pair:{r['pair']}" if r.get("pair") else "", "B" if r.get("breathing") else "", f"x{r['speed']}" if r.get("speed", 1) not in (1, 1.0, None) else "") if x)
        print(f"{r['start']:7.1f} {r.get('end') or 0:7.1f} {r.get('section') or r['kind']:<10} {r.get('asset') or r['path']:<22} {r.get('type') or '':<5} {(r.get('camera') or '')[-10:]:<10} {r.get('motion') or '':<14} {fl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
