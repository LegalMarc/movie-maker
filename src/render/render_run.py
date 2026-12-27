"""End-to-end render of a manifest project: plan, score, picture, sound, master, mux."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Iterable, Optional

from src.audio.build import build_audio, compose_score
from src.core import safety
from src.core.config import CACHE_DIR, MUSIC_DIR, OUTPUT_DIR, WORKSPACE_ROOT
from src.core.fallbacks import FallbackPolicy
from src.core.jobs import job
from src.core.manifest import ProjectManifest
from src.core.models import NarrativeStoryboard
from src.director import layout as L
from src.director.pipeline import prepare_assets
from src.director.planner import StoryPlanner
from src.geo.clusterer import GeoClusterer
from src.render.assembler import VideoAssembler
from src.render.checkpoint import current_checkpoint, file_identity, media_listing_fingerprint, project_inputs
from src.voice.synthesizer import VoiceSynthesizer

logger = logging.getLogger(__name__)

# Stages in order. Each is a checkpoint (src/render/checkpoint.py): to add one, name it here and wrap its block in
# ``with ckpt.stage(name, fingerprint) as st:`` (reuse when ``st.reused``, else run the block and ``st.complete(...)``).
RENDER_STAGES = ["prepare", "plan", "score", "snap", "picture", "audio", "encode", "film_qa", "delivery"]
# A project with an HDR output (``outputs: [sdr709, hlg2020]``, O2) adds three stages: the HDR picture and master right after the SDR
# master, and the QA of the HDR master after the SDR QA. A project without one declares exactly the stages above.
HDR_RENDER_STAGES = ["prepare", "plan", "score", "snap", "picture", "audio", "encode", "picture_hdr", "encode_hdr", "film_qa", "film_qa_hdr",
                     "delivery"]


def render_stages(manifest=None) -> list:
    """The stages of a render of ``manifest``, in order: ``RENDER_STAGES``, or with the HDR ones when it has an HDR output."""
    return list(HDR_RENDER_STAGES if _hdr_outputs(manifest) else RENDER_STAGES)


def _hdr_outputs(manifest) -> list:
    """The HDR outputs a manifest asks for ([] for none, for no manifest, and for a stand-in without the field)."""
    fn = getattr(manifest, "hdr_outputs", None)
    return list(fn()) if callable(fn) else []


def _fallback_events(fallbacks, start: int) -> list:
    """Quality fallbacks used since ``start``, stored with a stage so a resume that reuses it still reports them."""
    return [dict(e) for e in fallbacks.events[start:]]


def _storyboard_files(sb) -> list:
    """Files the plan produced that the later stages read (narration audio, map clips): checked on resume."""
    out = []
    for c in sb.chapters:
        if c.voiceover and c.voiceover.audio_file_path:
            out.append(c.voiceover.audio_file_path)
        if c.map_scene and c.map_scene.output_path:
            out.append(c.map_scene.output_path)
    return out


def _score_inputs(sb, manifest, planner, score_wav, skip_music, cue_sheet):
    """Fingerprint components of the score stage, and the cue sheet when it composes one (built once, used by the stage)."""
    from dataclasses import asdict
    comp: dict = {"skip_music": skip_music, "cue_sheet": cue_sheet, "palette": manifest.music.palette}
    cues = None
    if score_wav is not None:
        comp["given"] = {"file": Path(score_wav).name, **(file_identity(score_wav) if Path(score_wav).is_file() else {"missing": True})}
    elif not skip_music and cue_sheet and manifest.music.palette:
        from src.director.sections import film_sections
        from src.music.cue_sheet import build_cue_sheet
        cues = build_cue_sheet(film_sections(sb, planner.policy), manifest.music.palette)
        comp["cues"] = [asdict(c) for c in cues]
        try:
            from src.render.provenance import _ace_config
            comp["ace"] = _ace_config()
        except Exception:  # noqa: BLE001  the generator config is a refinement, not a requirement
            pass
    elif not skip_music and manifest.music.movements:
        comp["movements"] = [m.model_dump(mode="json") for m in manifest.music.movements]
        comp["duration"] = round(sb.actual_duration_sec, 3)
        comp["crossfade"] = manifest.music.crossfade_sec
    return comp, cues


def _provenance_and_metadata(manifest, sb, kept, voice_sample, score_info, starts, total, work, stem, options, say):
    """Provenance record plus the FFMETADATA file for the final mux. A failure here costs the metadata, never the render."""
    provenance = meta_file = marks = None
    try:
        from src.render.provenance import build_provenance
        provenance = build_provenance(manifest, options=options, score=score_info, voice_sample=voice_sample, storyboard=sb)
    except Exception as e:  # noqa: BLE001  build_provenance does not raise; this is the last guard
        say(f"provenance not recorded: {e}")
    try:
        from src.render.metadata import prepare_metadata, used_asset_ids
        ids = set(used_asset_ids(sb))
        Path(work).mkdir(parents=True, exist_ok=True)
        meta_file, marks = prepare_metadata(manifest, sb, [a for a in kept if a.id in ids], provenance, work, stem, total, starts)
    except Exception as e:  # noqa: BLE001
        say(f"chapters and metadata not prepared: {e}")
    return provenance, meta_file, marks


def _master_exists(output_filename: str, output: str) -> bool:
    from src.render import hdr
    name = output_filename if output == "sdr709" else hdr.master_name(output_filename, output)
    return (Path(OUTPUT_DIR) / name).is_file()


def _master_states(manifest, output_filename, ckpt=None) -> dict:
    """``diskbudget.MasterState`` of every output: whether its master exists, whether the encode stage will probably run again (always, unless
    this is a resume whose earlier run finished that stage), and which of the delivery presets have no file yet (they are written beside the SDR
    master, ``delivery.output_path``)."""
    from src.render import delivery, diskbudget
    sdr = Path(OUTPUT_DIR) / output_filename
    missing = [p for p in (manifest.delivery.auto or []) if p in delivery.PRESETS and not delivery.output_path(sdr, p).exists()]
    out = {}
    for o in manifest.outputs:
        stage = "encode" if o == "sdr709" else "encode_hdr"
        reused = bool(ckpt is not None and ckpt.prior_done(stage))
        out[o] = diskbudget.MasterState(exists=_master_exists(output_filename, o), reencode=not reused, missing=tuple(missing))
    return out


def _disk_guard(manifest, sb, later, say, allow_low_disk, output_filename, ckpt=None):
    """What ``render_picture`` checks the disk with: the film's length, the outputs after this one, the delivery presets, the masters and delivery
    files that exist already (``_master_states``) and the output folder (its volume is checked on its own when it is another one)."""
    from src.render import diskbudget
    return diskbudget.Guard(seconds=sb.actual_duration_sec, later=list(later), presets=list(manifest.delivery.auto or []), allow_low_disk=allow_low_disk,
                            say=say, masters=_master_states(manifest, output_filename, ckpt), output_dir=Path(OUTPUT_DIR))


def coarse_disk_check(manifest, sb, ckpt, say, output_filename: str, allow_low_disk: bool = False) -> None:
    """Right after the plan, before the score, the beat snap, the colour measurements and the maps: the whole film, every output, against the
    free space, counting only what is missing. Missing means the master files that do not exist yet and the join groups an earlier render left
    (``diskbudget.existing_group_gib``: same frame size and group profile, from the newest picture list of each output). It is a coarse
    check, the cache of an older plan may be counted, so on a resume whose earlier run already holds picture data it only warns; the precise
    check in ``render_picture`` still refuses before any shot is rendered."""
    from src.render import diskbudget

    outputs = list(manifest.outputs)
    mode = diskbudget.resolve_mode(manifest.cache, sb.height)
    segs, _trans = L.build(sb)
    clip_keys = {f"clip:{c.clip_id}" for c in L.all_clips(sb)}
    fixed = sum(s.duration_sec for s in segs if s.path not in clip_keys)           # maps and cards: kept, once per output
    existing = {o: diskbudget.existing_group_gib(CACHE_DIR, o, sb.width, sb.height) for o in outputs}
    b = diskbudget.budget(outputs, seconds=sb.actual_duration_sec, width=sb.width, height=sb.height, mode=mode, presets=list(manifest.delivery.auto or []),
                          fixed_seconds={o: fixed for o in outputs}, existing_groups_gib=existing, masters=_master_states(manifest, output_filename, ckpt))
    holds_data = ckpt.has_prior("picture") or ckpt.has_prior("picture_hdr")
    diskbudget.check(b, CACHE_DIR, allow_low_disk=allow_low_disk, say=say, output_dir=OUTPUT_DIR, warn_only=holds_data,
                     what="render (checked right after the plan)")


def _render_hdr(manifest, sb, ckpt, say, fallbacks, output, *, inputs, mood_id, corr_id, outputs_id, hit_times, starts, total, wav, work, kept,
                voice_sample, score_info, output_filename, media_dir, cue_sheet, skip_music, score_wav, hdr_names=(), allow_low_disk=False) -> dict:
    """The HDR master (O2): the picture of ``output`` (its own shots, cards, maps, lower-thirds and join groups, same plan and timeline)
    and the master encode with the same sound. Two checkpointed stages. Returns the master's path and size for render.json."""
    from src.render import hdr
    from src.render.assembler import VideoAssembler

    from src.render import diskbudget
    later = hdr_names[hdr_names.index(output) + 1:] if output in hdr_names else []
    guard = _disk_guard(manifest, sb, later, say, allow_low_disk, output_filename, ckpt)
    asm = VideoAssembler(CACHE_DIR, OUTPUT_DIR, manifest=manifest, width=sb.width, height=sb.height, fps=sb.fps, fallbacks=fallbacks, output=output,
                         cache_mode=manifest.cache, disk_guard=guard)
    with ckpt.stage("picture_hdr", {**inputs, **({"mood": mood_id} if mood_id else {}), **({"correction": corr_id} if corr_id else {}),
                                    "snap": ckpt.digest("snap"), "size": [sb.width, sb.height, sb.fps], "output": output, "outputs": outputs_id,
                                    "hdr": hdr.fingerprint()}) as st:
        if st.reused:
            picture, h_starts, h_total = Path(st.data["picture"]), st.data["starts"], st.data["total"]
            fallbacks.events.extend(st.data.get("fallback_events", []))
        else:
            n_fb = len(fallbacks.events)
            with job("ffmpeg", description=f"render {output} picture {manifest.project_id}", cpu_slots=asm.jobs):
                picture, h_starts, h_total = asm.render_picture(sb, hit_times=hit_times)
            st.complete(data={"picture": str(picture), "starts": h_starts, "total": h_total,
                              "fallback_events": _fallback_events(fallbacks, n_fb)}, files=[picture, *asm.picture_members(picture)])
    if abs(h_total - total) > 1e-6:
        raise RuntimeError(f"the {output} picture is {h_total:.3f} s and the SDR picture {total:.3f} s: the two masters must share one timeline")
    say(f"{output} picture {picture} ({h_total:.2f}s)")
    name = hdr.master_name(output_filename, output)
    with ckpt.stage("encode_hdr", {**inputs, "output_filename": name, "snap": ckpt.digest("snap"), "picture_hdr": ckpt.digest("picture_hdr"),
                                   "audio": ckpt.digest("audio"), "score": ckpt.digest("score"), "output": output}) as st:
        if st.reused:
            out = Path(st.data["output"])
            asm.metadata_mux_error = st.data.get("metadata_mux_error")
        else:
            _prov, meta_file, _marks = _provenance_and_metadata(
                manifest, sb, kept, voice_sample, score_info, starts, total, work, Path(name).stem,
                options={"output_filename": name, "output": output, "cue_sheet": cue_sheet, "skip_music": skip_music,
                         "score_wav": Path(score_wav).name if score_wav else None, "media_dir": str(media_dir),
                         "allow_fallbacks": sorted(fallbacks.allowed)}, say=say)
            with job("ffmpeg", description=f"final encode {name}"):
                out = asm.final_encode(picture, wav, sb, starts, total, Path(OUTPUT_DIR) / name, hit_times=hit_times, metadata=meta_file)
            st.complete(data={"output": str(out), "metadata_mux_error": asm.metadata_mux_error}, files=[out])
    return {"output": str(out), "output_name": output, "bytes": Path(out).stat().st_size, "metadata_mux_error": asm.metadata_mux_error}


def run_render(manifest: ProjectManifest, media_dir: Path, output_filename: str, voice_sample: Optional[Path] = None,
               skip_music: bool = False, console=None, cue_sheet: bool = False,
               score_wav: Optional[Path] = None, allow_fallbacks: Iterable[str] = (), regen_music: bool = False,
               allow_qa_fail: bool = False, allow_low_disk: bool = False) -> dict:
    """Render the film. A quality fallback (see ``src.core.fallbacks``) raises unless named in ``allow_fallbacks``;
    each one used is listed under ``"fallbacks"`` in the result and render.json. A score cue whose length moved by up
    to 3 percent reuses its cached render time-stretched (``"music_stretched"`` lists them); ``regen_music`` generates
    every changed cue instead. The film QA (``src.qa.film_qa``) runs on the finished master as the last stage and is
    recorded under ``"qa"``: ``qa["blocked"]`` is true when it failed and ``allow_qa_fail`` is not set (the master is
    still written; the CLI exits non-zero). Before a picture stage renders anything it checks the free space against what that output and
    the ones after it still have to write (``render.diskbudget``) and raises ``DiskBudgetError`` with the numbers and the way out;
    ``allow_low_disk`` only warns instead."""
    def say(msg: str) -> None:
        logger.info(msg)
        if console is not None:
            console.print(msg)

    t0 = time.time()
    fallbacks = FallbackPolicy(allow_fallbacks)
    safety.register_media_root(media_dir)
    safety.assert_not_in_media(Path(OUTPUT_DIR) / output_filename)
    ckpt = current_checkpoint()
    ckpt.attach_say(say)
    hdr_names = _hdr_outputs(manifest)
    ckpt.declare(render_stages(manifest), options={"output_filename": output_filename, "media_dir": str(media_dir), "skip_music": skip_music,
                                         "cue_sheet": cue_sheet, "score_wav": str(score_wav) if score_wav else None,
                                         "allow_fallbacks": sorted(fallbacks.allowed)})
    code = ckpt.code_version()
    # what the picture, sound and plan depend on besides each other: the project files and decisions, the media folder, the code
    inputs = {**project_inputs(manifest, voice_sample), "media": media_listing_fingerprint(media_dir), "code": code}
    voice_id = inputs.pop("voice")
    mood_id = inputs.pop("mood", None)   # chapter moods (C4) change the picture only; absent when no chapter has one
    corr_id = inputs.pop("correction", None)   # the correction setting and manual grades (C1) change the picture only
    outputs_id = inputs.pop("outputs", None)   # the HDR output (O2) adds a picture and a master; it changes nothing before them
    with ckpt.stage("prepare", {"media": inputs["media"], "manifest": inputs["manifest"]}, reusable=False) as st:
        kept, rep = prepare_assets(media_dir, manifest)
        say(f"curation: {rep.summary()}")
        clusters = GeoClusterer().cluster(kept, manifest)
        say("chapters: " + ", ".join(f"{c.cluster_id}={len(c.media_ids)}" for c in clusters))
        st.complete(data={"assets": len(kept), "clusters": {c.cluster_id: len(c.media_ids) for c in clusters}})

    synth = VoiceSynthesizer(CACHE_DIR, pronunciations=manifest.pronunciations,
                             project_dir=(Path(manifest.root) if manifest.root else None), allow_fallbacks=fallbacks)
    planner = StoryPlanner(manifest.target_duration_sec)
    with ckpt.stage("plan", {**inputs, "voice": voice_id, "output_filename": output_filename,
                             "allow_fallbacks": sorted(fallbacks.allowed)}) as st:
        if st.reused:
            sb = NarrativeStoryboard.model_validate_json(st.blob("storyboard"))
            fallbacks.events.extend(st.data.get("fallback_events", []))
        else:
            n_fb = len(fallbacks.events)
            sb = planner.plan_storyboard(manifest.title, clusters, kept, manifest=manifest, synthesizer=synth,
                                         voice_sample_path=str(voice_sample) if voice_sample else None,
                                         lineage=[Path(output_filename).stem])  # the same lineage rule as scripts/plan_dry_run.py
            st.complete(data={"fallback_events": _fallback_events(fallbacks, n_fb)}, files=_storyboard_files(sb),
                        blobs={"storyboard": sb.model_dump_json(indent=1)})
    say(f"planned {sb.actual_duration_sec:.1f}s, {sum(len(c.clips) for c in sb.chapters) + len(sb.cold_open) + len(sb.reprise)} shots")
    coarse_disk_check(manifest, sb, ckpt, say, output_filename, allow_low_disk)      # before the score, the snap and the measurements: refuse early

    score = None
    score_info: dict = {"source": "none"}
    snap_report = None
    hit_times: list = []
    entry_hits: list = []
    boundaries: Optional[list] = None
    music_stretched: list = []
    score_comp, cues = _score_inputs(sb, manifest, planner, score_wav, skip_music, cue_sheet)
    score_comp["regen_music"] = regen_music
    with ckpt.stage("score", {"plan": ckpt.digest("plan"), "code": code, **score_comp}) as st:
        if st.reused:
            d = st.data
            score = Path(d["score"]) if d.get("score") else None
            score_info, hit_times, entry_hits, boundaries = d["score_info"], d["hit_times"], d["entry_hits"], d["boundaries"]
            music_stretched = d.get("music_stretched", [])
            say(f"score (reused): {score}")
        else:
            if score_wav is not None:
                score = Path(score_wav)
                score_info = {"source": "given", "file": score.name, "seeds": None, "seeds_reason": "score supplied, not composed by this run"}
                say(f"score (given): {score}")
            elif not skip_music and cue_sheet and manifest.music.palette:
                # ACE-Step: only one generation process may run on the machine at a time (enforced by the "ace" job in src/core/jobs.py)
                from src.music.ace_generator import compose_score_from_cue_sheet
                from src.music.cue_sheet import validate_cue_sheet

                problems = validate_cue_sheet(cues)
                if problems:
                    say(f"cue sheet warnings: {problems}")
                res = compose_score_from_cue_sheet(cues, Path(MUSIC_DIR) / f"score_cues_{manifest.project_id}.wav",
                                                   cache_dir=CACHE_DIR / "music_a7", n_candidates=3, workers=1,
                                                   allow_stretch=not regen_music)
                music_stretched = list(res.stretched)
                for sc in music_stretched:
                    say(f"score cue {sc['id']}: cached render stretched x{sc['ratio']:.4f} ({sc['bpm_base']} to {sc['bpm']} bpm)")
                raw_hits = list(getattr(res, "hit_times", []) or [])
                score, hit_times = Path(res.path), [float(h[0] if isinstance(h, (list, tuple)) else h) for h in raw_hits]
                entry_hits = [float(h[0]) for h in raw_hits if isinstance(h, (list, tuple)) and len(h) > 1 and h[1] == "entry"]
                boundaries = list(getattr(res, "boundaries", []) or [])
                score_info = {"source": "cue_sheet", "file": score.name, "seeds": {c.id: c.seed for c in getattr(res, "cues", [])}}
                say(f"score (cue sheet): {score}")
            elif not skip_music and manifest.music.movements:
                from src.music.ace_generator import AceStepMusicGenerator
                gen = AceStepMusicGenerator(WORKSPACE_ROOT)
                score = compose_score(sb, manifest, sb.actual_duration_sec, Path(MUSIC_DIR), gen)
                score_info = {"source": "movements", "file": Path(score).name, "seeds": {m.key: m.seed for m in manifest.music.movements}}
                say(f"score: {score}")
            st.complete(data={"score": str(score) if score else None, "score_sha": file_identity(score)["sha"] if score else None,
                              "score_info": score_info, "hit_times": hit_times, "entry_hits": entry_hits, "boundaries": boundaries,
                              "music_stretched": music_stretched},
                        files=[score])
    with ckpt.stage("snap", {"plan": ckpt.digest("plan"), "score": ckpt.digest("score"), "code": code}) as st:
        if st.reused:
            sb = NarrativeStoryboard.model_validate_json(st.blob("storyboard"))
            snap_report = st.data["snap_report"]
            say(f"beat snap (reused): {snap_report}")
        else:
            if score is not None:
                from itertools import accumulate
                from src.audio.beats import beat_grid
                from src.audio.build import movement_durations
                from src.director.beatsnap import snap_storyboard

                if boundaries:
                    sections = [float(x) for x in boundaries]
                else:
                    sections = list(accumulate(movement_durations(sb, manifest, sb.actual_duration_sec, planner.policy)))[:-1]
                grid = beat_grid(score, sections=sections)
                src_durs = {a.file_path: a.duration_sec for a in kept}
                snap_report = snap_storyboard(sb, grid, src_durs, planner.policy)
                say(f"beat snap: {snap_report}, tempo {grid.tempo:.1f} bpm")
                if entry_hits:
                    from src.director.beatsnap import align_title_to_hit
                    moved = align_title_to_hit(sb, entry_hits[0], src_durs, planner.policy)
                    say(f"title cut aligned to the score hit at {entry_hits[0]:.2f}s (moved {moved:+.2f}s)")
            st.complete(data={"snap_report": snap_report}, blobs={"storyboard": sb.model_dump_json(indent=1)})

    from src.render import diskbudget
    assembler = VideoAssembler(CACHE_DIR, OUTPUT_DIR, manifest=manifest, width=sb.width, height=sb.height, fps=sb.fps, fallbacks=fallbacks,
                               cache_mode=manifest.cache,
                               disk_guard=_disk_guard(manifest, sb, hdr_names, say, allow_low_disk, output_filename, ckpt))
    with ckpt.stage("picture", {**inputs, **({"mood": mood_id} if mood_id else {}), **({"correction": corr_id} if corr_id else {}), "snap": ckpt.digest("snap"),
                                "size": [sb.width, sb.height, sb.fps]}) as st:
        if st.reused:
            picture, starts, total = Path(st.data["picture"]), st.data["starts"], st.data["total"]
            fallbacks.events.extend(st.data.get("fallback_events", []))
        else:
            n_fb = len(fallbacks.events)
            # CPU slots, not memory: the picture render runs ``assembler.jobs`` ffmpeg processes at once
            with job("ffmpeg", description=f"render picture {manifest.project_id}", cpu_slots=assembler.jobs):
                picture, starts, total = assembler.render_picture(sb, hit_times=hit_times)   # lower-thirds are drawn in the join groups
            st.complete(data={"picture": str(picture), "starts": starts, "total": total,
                              "fallback_events": _fallback_events(fallbacks, n_fb)}, files=[picture, *assembler.picture_members(picture)])
    say(f"picture {picture} ({total:.2f}s)")
    work = CACHE_DIR / "render" / (manifest.project_id or "project")
    with ckpt.stage("audio", {**inputs, "voice": voice_id, "snap": ckpt.digest("snap"), "picture": ckpt.digest("picture"),
                              "score": ckpt.digest("score")}) as st:
        if st.reused:
            wav, audio_report = Path(st.data["wav"]), st.data["audio_report"]
            fallbacks.events.extend(st.data.get("fallback_events", []))
        else:
            n_fb = len(fallbacks.events)
            wav, audio_report = build_audio(sb, starts, total, synth, voice_sample, work, score, CACHE_DIR)
            st.complete(data={"wav": str(wav), "audio_report": audio_report, "fallback_events": _fallback_events(fallbacks, n_fb)},
                        files=[wav])
    stem = Path(output_filename).stem
    with ckpt.stage("encode", {**inputs, "output_filename": output_filename, "snap": ckpt.digest("snap"),
                               "picture": ckpt.digest("picture"), "audio": ckpt.digest("audio"), "score": ckpt.digest("score")}) as st:
        if st.reused:
            d = st.data
            from src.render.metadata import ChapterMark
            out, provenance, marks = Path(d["output"]), d["provenance"], [ChapterMark(*m) for m in d["marks"]]
            youtube_file, youtube_warnings, assembler.metadata_mux_error = d["youtube_file"], d["youtube_warnings"], d["metadata_mux_error"]
            sb.youtube_description = d["youtube_description"]
            fallbacks.events.extend(d.get("fallback_events", []))
        else:
            n_fb = len(fallbacks.events)
            provenance, meta_file, marks = _provenance_and_metadata(
                manifest, sb, kept, voice_sample, score_info, starts, total, work, stem,
                options={"output_filename": output_filename, "cue_sheet": cue_sheet, "skip_music": skip_music,
                         "score_wav": Path(score_wav).name if score_wav else None, "media_dir": str(media_dir),
                         "allow_fallbacks": sorted(fallbacks.allowed)}, say=say)
            with job("ffmpeg", description=f"final encode {output_filename}"):
                out = assembler.final_encode(picture, wav, sb, starts, total, Path(OUTPUT_DIR) / output_filename, hit_times=hit_times,
                                             metadata=meta_file)
            youtube_file, youtube_warnings = None, []
            if marks:
                try:
                    from src.render.metadata import write_youtube_file
                    path, youtube_warnings = write_youtube_file(Path(OUTPUT_DIR), stem, manifest, sb, marks)
                    sb.youtube_description, youtube_file = path.read_text(encoding="utf-8"), str(path)
                    for w in youtube_warnings:
                        say(f"youtube chapters: {w}")
                except Exception as e:  # noqa: BLE001
                    say(f"youtube description not written: {e}")
            st.complete(data={"output": str(out), "provenance": provenance, "marks": [[m.title, m.start_sec, m.end_sec] for m in marks or []],
                              "youtube_file": youtube_file, "youtube_warnings": youtube_warnings, "youtube_description": sb.youtube_description,
                              "metadata_mux_error": assembler.metadata_mux_error, "fallback_events": _fallback_events(fallbacks, n_fb)},
                        files=[out, youtube_file])

    hdr_master = None
    if hdr_names:
        hdr_master = _render_hdr(manifest, sb, ckpt, say, fallbacks, hdr_names[0], inputs=inputs, mood_id=mood_id, corr_id=corr_id,
                                 outputs_id=outputs_id, hit_times=hit_times, starts=starts, total=total, wav=wav, work=work, kept=kept,
                                 voice_sample=voice_sample, score_info=score_info, output_filename=output_filename, media_dir=media_dir,
                                 cue_sheet=cue_sheet, skip_music=skip_music, score_wav=score_wav, hdr_names=hdr_names, allow_low_disk=allow_low_disk)

    result = {
        "output": str(out), "duration_sec": round(total, 3),
        "shots": sum(len(c.clips) for c in sb.chapters) + len(sb.cold_open) + len(sb.reprise),
        "master": audio_report["master"], "audio": audio_report, "beat_snap": snap_report, "seconds": round(time.time() - t0),
        "fallbacks": list(fallbacks.events),   # quality fallbacks that were allowed and used; empty means none
        "music_stretched": music_stretched,    # score cues that reused a time-stretched cached render (id, ratio, bpm before and after)
        "provenance": provenance, "chapters": [[m.title, m.start_sec, m.end_sec] for m in marks or []], "youtube_file": youtube_file,
        "youtube_warnings": youtube_warnings, "metadata_mux_error": assembler.metadata_mux_error,
        "run_id": ckpt.run_id,
    }
    if hdr_master is not None:
        result["hdr"] = hdr_master
    if assembler.metadata_mux_error:
        say(f"WARNING: the master has no chapters or tags: {assembler.metadata_mux_error}")
    if fallbacks.events:
        say(f"WARNING: {len(fallbacks.events)} quality fallback(s) used: " + ", ".join(sorted({e["kind"] for e in fallbacks.events})))
    from src.qa.film_qa import qa_gate
    with ckpt.stage("film_qa", {"encode": ckpt.digest("encode"), "code": code}) as st:
        if st.reused:
            qa = dict(st.data["qa"])
            say(f"film QA (reused): {qa.get('status')}")
        else:
            qa = qa_gate(out, sb, result, manifest, allow_qa_fail, say)
            st.complete(data={"qa": qa}, files=[qa["report"]] if qa.get("report") else [])
    failed = qa.get("status") == "FAIL"   # blocked follows this run's --allow-qa-fail, also for a reused stage
    qa["blocked"], qa["allowed_fail"] = failed and not allow_qa_fail, failed and allow_qa_fail
    result["qa"] = qa
    if hdr_names and hdr_master is not None:
        # it also reads the SDR master ("hdr: matches SDR"), so the SDR encode is an input of this stage too
        with ckpt.stage("film_qa_hdr", {"encode_hdr": ckpt.digest("encode_hdr"), "encode": ckpt.digest("encode"), "code": code}) as st:
            if st.reused:
                qa_hdr = dict(st.data["qa"])
                say(f"film QA of the HDR master (reused): {qa_hdr.get('status')}")
            else:
                qa_hdr = qa_gate(hdr_master["output"], sb, result, manifest, allow_qa_fail, say, output=hdr_names[0])
                st.complete(data={"qa": qa_hdr}, files=[qa_hdr["report"]] if qa_hdr.get("report") else [])
        failed_hdr = qa_hdr.get("status") == "FAIL"
        qa_hdr["blocked"], qa_hdr["allowed_fail"] = failed_hdr and not allow_qa_fail, failed_hdr and allow_qa_fail
        result["qa_hdr"] = qa_hdr
    # Q7/O1: the presets named in story.yaml `delivery.auto` (the phone preview), encoded from the master once per master
    from src.render.delivery import deliver_auto, notify_render_finished
    presets = list(manifest.delivery.auto or [])
    from src.render.delivery import PRESETS
    hdr_presets = [p for p in presets if PRESETS[p].output != "sdr709"]
    hdr_blocked = bool(hdr_presets) and bool((result.get("qa_hdr") or {}).get("blocked"))   # an HDR file is not made from a master that failed its QA
    deliver_inputs = {"encode": ckpt.digest("encode"), "presets": presets, "code": code}
    if hdr_presets and hdr_names:
        deliver_inputs.update({"encode_hdr": ckpt.digest("encode_hdr"), "hdr_blocked": hdr_blocked})   # the HDR presets read the HDR master
    with ckpt.stage("delivery", deliver_inputs) as st:
        if st.reused:
            delivery = st.data["delivery"]
        else:
            delivery = deliver_auto(manifest, Path(out), say=say, skip=hdr_presets if hdr_blocked else ()) if presets else []
            st.complete(data={"delivery": delivery}, files=[r["output"] for r in delivery if r.get("output")])
    if delivery:
        result["delivery"] = delivery
    # read last, so the film QA and delivery stages are counted too (empty unless this was a resume)
    result["resumed_stages"] = [e["stage"] for e in ckpt.events if e["action"] == "reused"]
    (Path(OUTPUT_DIR) / (Path(output_filename).stem + ".render.json")).write_text(json.dumps(result, indent=1, default=str))
    (Path(OUTPUT_DIR) / (Path(output_filename).stem + ".storyboard.json")).write_text(sb.model_dump_json(indent=1))
    notify_render_finished(result)
    return result
