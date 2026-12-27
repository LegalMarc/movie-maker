#!/usr/bin/env python3
"""List every video shot of a storyboard with a display rotation and the orientation decision for it.
Usage: scan_orientation.py STORYBOARD.json"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.core.models import NarrativeStoryboard  # noqa: E402
from src.director.layout import all_clips  # noqa: E402
from src.render import orientation  # noqa: E402

sb = NarrativeStoryboard.model_validate_json(Path(sys.argv[1]).read_text())
seen = {}
for c in all_clips(sb):
    if c.media_type.value != "video" or c.source_path in seen:
        continue
    cw, ch, rot = orientation.probe(c.source_path)
    g = orientation.resolve(c.source_path)
    seen[c.source_path] = g
    if rot % 360:
        print(f"{Path(c.source_path).name}: coded {cw}x{ch} rotation {rot} -> display {g.display_size[0]}x{g.display_size[1]}"
              f" {'matrix honoured' if g.use_matrix else 'MATRIX IGNORED (picture contradicts it)'}"
              f" scores matrix={g.score_matrix} coded={g.score_coded}")
print(f"{len(seen)} distinct videos checked")
