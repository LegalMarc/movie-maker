"""Sound track for a planned storyboard: narration, ambience, native clip audio, score, mix, master.

All placement uses the segment start times of the picture timeline (``director.layout``), so sound
and picture cannot drift apart.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from src.audio import ambience as amb
from src.audio.master import master
from src.audio.mix import MixParams, render_mix
from src.core.manifest import ProjectManifest
from src.core.models import MediaType, NarrativeStoryboard
from src.director import layout as L

logger = logging.getLogger(__name__)

COLD_OPEN_POP_DB = 5.0
# D35: music sits only about 10 dB under narration and is at full level elsewhere
DEFAULT_MIX = dict(music_duck_db=-10.0)


def movement_durations(sb: NarrativeStoryboard, manifest: ProjectManifest, total: float,
                       policy: L.LayoutPolicy = L.DEFAULT_POLICY) -> List[float]:
    """Movement lengths from the timeline: boundaries at the maps of each movement's first chapter,
    the first movement starting at 0 and the last ending at the film end."""
    starts = {cid: a for cid, a, _ in L.chapter_spans(sb, policy)}
    bounds = [0.0]
    for mv in manifest.music.movements[1:]:
        bounds.append(starts[mv.chapters[0]])
    bounds.append(total)
    return [round(b - a, 3) for a, b in zip(bounds, bounds[1:])]


def compose_score(sb: NarrativeStoryboard, manifest: ProjectManifest, total: float, music_dir: Path,
                  generator, policy: L.LayoutPolicy = L.DEFAULT_POLICY) -> Optional[Path]:
    if not manifest.music.movements:
        return None
    durs = movement_durations(sb, manifest, total, policy)
    key = hashlib.sha256((repr(durs) + repr([(m.key, m.prompt, m.seed) for m in manifest.music.movements])).encode()).hexdigest()[:10]
    out = Path(music_dir) / f"score_{key}.wav"
    if out.exists():
        return out
    movements = [(m.key, m.prompt, m.seed) for m in manifest.music.movements]
    return generator.compose_score_for_timeline(durs, out, manifest.music.crossfade_sec, movements=movements)


def build_audio(
    sb: NarrativeStoryboard,
    starts: Dict[str, float],
    total: float,
    synthesizer,
    voice_sample: Optional[Path],
    work_dir: Path,
    score_path: Optional[Path],
    cache_dir: Path,
    policy: L.LayoutPolicy = L.DEFAULT_POLICY,
    mix_params: Optional[MixParams] = None,
    stems_dir: Optional[Path] = None,
    with_master: bool = True,
) -> Tuple[Path, dict]:
    """Mix and master. Returns (mastered wav, report).

    ``stems_dir``: also write the mix as 24-bit stems there (``audio.stems``) from the same mixer run; the report gets a
    ``stems`` entry. ``with_master=False`` stops after the pre-master mix: the return is then ``work_dir/mix.wav`` and
    ``report["master"]`` is None (a hand-off needs the stems, not a second master)."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"ambience": {}, "clip_audio": 0, "vo": []}

    # narration (absolute times)
    vo: List[Tuple[float, Path]] = []
    for chap in sb.chapters:
        if chap.voiceover and chap.clips:
            wav = synthesizer.synthesize(chap.voiceover, voice_sample_path=voice_sample)
            start = L.vo_start(chap, starts)
            vo.append((start, Path(wav)))
            entry = {"chapter": chap.chapter_id, "start": round(start, 2), "dur": round(chap.voiceover.duration_sec, 2)}
            if chap.voiceover.sentences:   # absolute sentence times (display text), so captions need no re-timing
                entry["sentences"] = [{"text": s.text, "start": round(start + s.start_sec, 3), "end": round(start + s.end_sec, 3),
                                       "source": s.timing_source} for s in chap.voiceover.sentences]
            report["vo"].append(entry)

    # ambience beds, one per chapter span; a chapter with no usable audio borrows a neighbour's bed
    spans = L.chapter_spans(sb, policy)
    beds: List[Optional[Path]] = []
    for (cid, a, b), chap in zip(spans, sb.chapters):
        path, rep = amb.build_ambience_bed_with_report(
            [Path(p) for p in chap.ambience_sources], b - a, work_dir / f"bed_{cid}.wav", chap.ambience_hint,
            cache_dir=Path(cache_dir) / "ambience")
        beds.append(path)
        report["ambience"][cid] = {"own": path is not None, "hint": chap.ambience_hint, "sources": len(chap.ambience_sources),
                                   "summary": {k: rep.get(k) for k in ("usable", "labels", "top_labels", "cache_hit") if k in rep}}
    ambience: List[Tuple[float, float, Path]] = []
    for i, ((cid, a, b), chap) in enumerate(zip(spans, sb.chapters)):
        bed = beds[i]
        donor = None
        if bed is None:
            near = [j for j in (i - 1, i + 1, i - 2, i + 2) if 0 <= j < len(beds) and beds[j] is not None]
            if near:
                donor = near[0]
                bed = beds[donor]
                report["ambience"][cid]["borrowed_from"] = spans[donor][0]
        if bed is not None:
            ambience.append((a, b - a, bed))

    # native audio of video shots
    clip_audio: List[tuple] = []
    dialogue: List[Tuple[float, float]] = []
    for clip in L.all_clips(sb):
        if clip.media_type != MediaType.VIDEO or abs(clip.speed - 1.0) > 1e-6:   # slow motion plays without its (unretimed) sound
            continue
        out = work_dir / "clips" / f"{clip.clip_id}_{clip.source_in_sec:.2f}_{clip.duration_sec:.2f}.wav"
        info = amb.extract_clip_audio_info(Path(clip.source_path), clip.source_in_sec, clip.duration_sec, out)
        if info is not None:
            extra = COLD_OPEN_POP_DB if clip.section == "cold_open" else 0.0
            t0 = starts[f"clip:{clip.clip_id}"]
            clip_audio.append((t0, info.path, info.has_speech and not clip.dialogue_feature, extra, bool(clip.dialogue_feature)))
            if clip.dialogue_feature:
                dialogue.append((t0, t0 + clip.duration_sec))
    report["clip_audio"] = len(clip_audio)
    report["dialogue_features"] = len(dialogue)

    breathing = [(a, b) for _, a, b in L.breathing_windows(sb, policy)]
    params = mix_params or MixParams(**DEFAULT_MIX)
    mix_wav = render_mix(total, vo, score_path, ambience, clip_audio, breathing, work_dir / "mix.wav", params, dialogue=dialogue,
                         stems_dir=stems_dir)
    if stems_dir is not None:
        from src.audio.stems import read_stems
        report["stems"] = read_stems(Path(stems_dir))
    report["breathing"] = [{"chapter": c, "start": round(a, 2), "end": round(b, 2)} for c, a, b in L.breathing_windows(sb, policy)]
    if not with_master:
        report["master"] = None
        return mix_wav, report
    mastered = master(mix_wav, work_dir / "master.wav")
    report["master"] = mastered
    return work_dir / "master.wav", report
