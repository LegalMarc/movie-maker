"""Timeline lanes for the review page's film player: breathing windows and music cues of a rendered run.

The film's other two lanes (narration sentences, clip dialogue) come straight from the snapshot's chapters and
shots, so the page builds them itself. These two are not in the database, so export works them out here:

* breathing windows (narration deliberately absent): the ``audio.breathing`` list of the render JSON, which is
  what the mix used; else the spans of the shots the planner marked ``breathing``;
* music cues: the cue sheet the cue-sheet composer is given, rebuilt from the saved storyboard and the manifest
  palette (``film_sections`` then ``build_cue_sheet``, no model involved). The render does not record the cue
  boundaries, so these are the plan's, within the beat snap's small shifts of what is in the score file.

Everything here is best effort: a missing or unreadable input drops that lane and says why in ``warnings``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def resolve_path(p: Optional[str], project_root: Path) -> Optional[Path]:
    """A path as stored in the run row: absolute, or relative to the repository (cwd) or to the project's repository root."""
    if not p:
        return None
    cand = Path(p)
    options = [cand] if cand.is_absolute() else [Path.cwd() / cand, project_root.parent.parent / cand, project_root / cand]
    return next((c for c in options if c.is_file()), None)


def _load_json(p: Optional[Path]) -> Optional[dict]:
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p else None
    except (OSError, ValueError):
        return None


def breathing_lane(render_doc: Optional[dict], shots: List[dict]) -> List[dict]:
    """[{s, e, chapter}] sorted by start."""
    out: List[dict] = []
    for b in ((render_doc or {}).get("audio") or {}).get("breathing") or []:
        try:
            out.append({"s": round(float(b["start"]), 3), "e": round(float(b["end"]), 3), "chapter": b.get("chapter")})
        except (KeyError, TypeError, ValueError):
            continue
    if out:
        return sorted(out, key=lambda x: x["s"])
    for sh in sorted(shots, key=lambda s: s["tl_in"]):  # no render JSON: the breathing shots themselves (contiguous ones merge)
        if not sh.get("breathing"):
            continue
        if out and out[-1]["chapter"] == sh["group"] and abs(out[-1]["e"] - sh["tl_in"]) < 0.05:
            out[-1]["e"] = round(sh["tl_out"], 3)
        else:
            out.append({"s": round(sh["tl_in"], 3), "e": round(sh["tl_out"], 3), "chapter": sh["group"]})
    return out


def music_lane(storyboard_doc: Optional[dict], palette: Optional[dict]) -> List[dict]:
    """[{s, e, id, bpm, key, energy, caption, sections}] for the cue sheet of the saved storyboard."""
    if not storyboard_doc or not palette:
        return []
    from src.core.models import NarrativeStoryboard
    from src.director.sections import film_sections
    from src.music.cue_sheet import build_cue_sheet

    cues = build_cue_sheet(film_sections(NarrativeStoryboard.model_validate(storyboard_doc)), palette)
    return [{"s": round(c.start_sec, 3), "e": round(c.end_sec, 3), "id": c.id, "bpm": c.bpm, "key": c.keyscale, "energy": round(c.energy, 1),
             "caption": c.caption, "sections": list(c.section_ids)} for c in cues]


def run_lanes(run: dict, project_root: Path, palette: Optional[dict], shots: List[dict]) -> dict:
    """``{"breathing": [...], "music": [...], "warnings": [...]}`` for one rendered run (``run`` is its row of the runs table)."""
    warnings: List[str] = []
    render_doc = _load_json(resolve_path(run.get("render_path"), project_root))
    breathing = breathing_lane(render_doc, shots)
    music: List[dict] = []
    sb_path = resolve_path(run.get("storyboard_path"), project_root)
    if palette:
        try:
            music = music_lane(_load_json(sb_path), palette)
            if not music:
                warnings.append("music lane: the storyboard is missing, so no cues were drawn")
        except Exception as e:  # noqa: BLE001 - a lane must never stop the export
            logger.warning("music lane skipped for %s: %s", run.get("run_id"), e)
            warnings.append(f"music lane: {type(e).__name__} {e}")
    return {"breathing": breathing, "music": music, "warnings": warnings}
