"""Plan a project's film without rendering anything and write the storyboard (the review artifact before a render).

Used by ``scripts/plan_dry_run.py`` and by ``movie-maker iterate`` (its ``replan`` step). Uses cached voiceovers for
narration lengths and sentence timing when they exist (no synthesis unless asked), the cached analyses and transcripts,
and ignores the manifest's plan lock unless told to keep it, so chapter lengths follow what the material earns.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from src.core import safety
from src.core.manifest import ProjectManifest
from src.core.models import MediaAsset, NarrativeStoryboard
from src.director.layout import all_clips
from src.director.pipeline import prepare_assets, resolve_media_dir
from src.director.planner import StoryPlanner
from src.geo.clusterer import GeoClusterer


@dataclass
class DryRun:
    storyboard: Path
    notes: Path
    duration_sec: float
    target_sec: float
    shots: int

    def summary(self) -> str:
        return f"planned {self.duration_sec:.1f}s (target {self.target_sec:.0f}s), {self.shots} shots -> {self.storyboard}"


def notes_path(out: Path) -> Path:
    return Path(str(out).replace(".storyboard.json", "") + ".notes.json")


@dataclass
class PlanResult:
    storyboard: NarrativeStoryboard
    notes: dict
    assets: List[MediaAsset]      # the curated assets the plan was made from (their source durations feed the beat snap)


def plan_in_memory(manifest: ProjectManifest, lineage: Sequence[str] = (), keep_lock: bool = False, synthesizer=None,
                   media_dir: Optional[Path] = None, voice_sample: Optional[Path] = None) -> PlanResult:
    """Plan ``manifest`` and return the storyboard without writing anything (the manifest is not changed: the lock is dropped
    on a copy unless ``keep_lock``). The human decisions are read from the project the way the render reads them
    (``edit.sqlite`` overlaid with an unsaved ``review/decisions.json``), in memory."""
    m = manifest if keep_lock else manifest.model_copy(deep=True)
    if not keep_lock:
        m.plan_lock = None
    kept, _rep = prepare_assets(resolve_media_dir(m, media_dir), m)
    clusters = GeoClusterer().cluster(kept, m)
    planner = StoryPlanner(m.target_duration_sec)
    sb = planner.plan_storyboard(m.title, clusters, kept, manifest=m, synthesizer=synthesizer,
                                 voice_sample_path=str(voice_sample) if voice_sample else None, lineage=list(lineage))
    return PlanResult(sb, {k: v for k, v in planner.notes.items()}, kept)


def plan_dry_run(manifest: ProjectManifest, out: Path, lineage: Sequence[str] = (), keep_lock: bool = False,
                 synthesize: bool = False, allow_fallbacks: Iterable[str] = (), media_dir: Optional[Path] = None,
                 voice_sample: Optional[Path] = None) -> DryRun:
    """Plan ``manifest`` and write ``out`` (a ``*.storyboard.json``) and the planner's notes beside it. The manifest
    is not changed (the lock is dropped on a copy). With ``synthesize`` the narration is synthesized per sentence
    (lexicon applied, cached) like the render does, so the plan uses real timings."""
    out = Path(out)
    safety.assert_not_in_media(out)
    lineage = [out.name.replace(".storyboard.json", "")] + list(lineage)
    synth = None
    if synthesize:
        from src.core.config import CACHE_DIR
        from src.voice.synthesizer import VoiceSynthesizer
        synth = VoiceSynthesizer(CACHE_DIR, pronunciations=manifest.pronunciations, project_dir=Path(manifest.root) if manifest.root else None,
                                 allow_fallbacks=list(allow_fallbacks))
    res = plan_in_memory(manifest, lineage, keep_lock, synth, media_dir, voice_sample)
    sb = res.storyboard
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(sb.model_dump_json(indent=1))
    notes = notes_path(out)
    notes.write_text(json.dumps(res.notes, indent=1, default=str))
    return DryRun(out, notes, float(sb.actual_duration_sec), float(sb.target_duration_sec), len(list(all_clips(sb))))
