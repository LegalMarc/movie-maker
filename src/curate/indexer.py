"""Resumable pre-indexer: fill the analysis caches the planner reads, so planning and rendering do not pay for analysis.

``movie-maker index`` runs a list of stages over the library, cheapest first. Every stage calls the same cached
analysis function the planner calls, and skips an asset whose cache entry exists, so a stop and a restart resume where
the last run ended. Nothing here computes anything of its own except the speech gate (``audio.speech_gate``).

=============  ===========================================  =====================================
stage          calls                                        cache
=============  ===========================================  =====================================
dedupe         ``curate.dedupe.analyze``                    data/cache/dedupe
gate           ``audio.speech_gate.gate`` (videos)          data/cache/speechgate
framing        ``render.framing.analyze`` (stills)          data/cache/framing
people         ``curate.people.faces_of``                   data/cache/people
pose           ``curate.pose.pose_of`` (faces or humans)    data/cache/pose
ocr            ``curate.tags.ocr_text`` (text in frame)     data/cache/tags
focus          ``curate.focus.still_focus`` (stills)        data/cache/focus
highlights     ``curate.highlights.analyze_video``          data/cache/highlights
transcripts    ``audio.transcribe.transcribe_speech``       data/cache/transcripts
captions       ``curate.captions.caption_assets`` (opt-in)  data/cache/tags/captions.json
=============  ===========================================  =====================================

Transcription runs only on videos the speech gate found speech in, and only on the gated windows. ``captions`` is
opt-in (``--stages captions``): it holds the exclusive ``captioner`` slot, has this machine's Splash server load the 27 GB
vision model, captions what is missing and has it unloaded.

Each stage reports a status per asset: ``done`` (cached), ``missing``, ``skip`` (does not concern this asset) or
``unknown`` (depends on the dedupe analysis, which is not cached yet). ``--dry-run`` prints these counts and computes
nothing.

``run_index`` stops cleanly at a deadline (``--max-minutes``) and, with an ``IdleGate`` (``--idle``), finishes the
current batch, then waits whenever the machine stops being idle.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from src.core.models import MediaAsset, MediaType

logger = logging.getLogger(__name__)

DONE, MISSING, SKIP, UNKNOWN = "done", "missing", "skip", "unknown"


def _is_video(a: MediaAsset) -> bool:
    return a.media_type == MediaType.VIDEO


def _is_still(a: MediaAsset) -> bool:
    return a.media_type in (MediaType.PHOTO, MediaType.LIVE_PHOTO)


# ------------------------------------------------------------------------------ stage status functions
# Each returns DONE, MISSING, SKIP or UNKNOWN for one asset without computing anything.

def _status_dedupe(a: MediaAsset) -> str:
    from src.curate import dedupe
    return DONE if dedupe.is_cached(a) else MISSING


def _status_gate(a: MediaAsset) -> str:
    from src.audio import speech_gate
    if not _is_video(a):
        return SKIP
    return DONE if speech_gate.is_cached(a.file_path) else MISSING


def _status_framing(a: MediaAsset) -> str:
    from src.render import framing
    if not _is_still(a):
        return SKIP
    return DONE if framing.is_cached(a.file_path) else MISSING


def _info(a: MediaAsset):
    from src.curate import dedupe
    return dedupe.cached_info(a)


def _status_people(a: MediaAsset) -> str:
    from src.curate import people
    info = _info(a)
    if info is not None and info.error:
        return SKIP
    return DONE if people.is_cached(a) else MISSING


def _status_pose(a: MediaAsset) -> str:
    from src.curate import pose
    info = _info(a)
    if info is None:
        return UNKNOWN
    if info.error or (info.faces <= 0 and info.humans <= 0):
        return SKIP
    return DONE if pose.is_cached(a) else MISSING


def _status_ocr(a: MediaAsset) -> str:
    from src.curate import tags
    info = _info(a)
    if info is None:
        return UNKNOWN
    if info.error or info.text_chars < tags.OCR_TRIGGER_CHARS:
        return SKIP
    return MISSING if tags.ocr_pending(a, info) else DONE


def _status_focus(a: MediaAsset) -> str:
    from src.curate import focus
    if not _is_still(a):
        return SKIP
    info = _info(a)
    if info is not None and info.error:
        return SKIP
    return DONE if focus.is_cached(a) else MISSING


def _status_highlights(a: MediaAsset) -> str:
    from src.curate import highlights
    if not _is_video(a):
        return SKIP
    return DONE if highlights.is_cached(a.file_path) else MISSING


def _gate_verdict(a: MediaAsset):
    """The cached speech gate verdict of a video, or None when the gate has not run on it."""
    from src.audio import speech_gate
    return speech_gate.gate(a.file_path) if speech_gate.is_cached(a.file_path) else None


def _status_transcripts(a: MediaAsset) -> str:
    from src.audio import transcribe
    if not _is_video(a):
        return SKIP
    if transcribe.is_cached(a.file_path):   # a whole-file transcript from an earlier run counts, gate or no gate
        return DONE
    v = _gate_verdict(a)
    if v is None:
        return UNKNOWN
    return MISSING if v.speech else SKIP


def _status_captions(a: MediaAsset) -> str:
    from src.curate import captions
    return DONE if captions.is_captioned(a, _captions_cache()) else MISSING


_caps_memo: Dict[str, object] = {}


def _captions_cache() -> dict:
    """The captions file, read once per status sweep (``_reset_memo`` clears it)."""
    if "caps" not in _caps_memo:
        from src.curate import captions
        _caps_memo["caps"] = captions.load_captions()
    return _caps_memo["caps"]  # type: ignore[return-value]


def _reset_memo() -> None:
    _caps_memo.clear()


# ------------------------------------------------------------------------------ stage run functions

def _run_dedupe(a: MediaAsset) -> None:
    from src.curate import dedupe
    info = dedupe.analyze(a)
    if info.error:
        raise RuntimeError(info.error)


def _run_gate(a: MediaAsset) -> None:
    from src.audio import speech_gate
    v = speech_gate.gate(a.file_path)
    if v.error:
        raise RuntimeError(v.error)


def _run_framing(a: MediaAsset) -> None:
    from src.render import framing
    framing.analyze(a.file_path)


def _run_people(a: MediaAsset) -> None:
    from src.curate import people
    people.faces_of(a)


def _run_pose(a: MediaAsset) -> None:
    from src.curate import pose
    p = pose.pose_of(a)
    if p.error:
        raise RuntimeError(p.error)


def _run_ocr(a: MediaAsset) -> None:
    from src.curate import tags
    tags.ocr_text(a)


def _run_focus(a: MediaAsset) -> None:
    from src.curate import focus
    f = focus.still_focus(a)
    if f.error:
        raise RuntimeError(f.error)


def _run_highlights(a: MediaAsset) -> None:
    from src.curate import highlights
    vi = highlights.analyze_video(a.file_path)
    if vi.error:
        raise RuntimeError(vi.error)


def _run_transcripts(a: MediaAsset) -> None:
    """Whisper on the gated speech windows only. The planner's ``transcribe(path)`` finds the merged result."""
    from src.audio import speech_gate, transcribe
    v = speech_gate.gate(a.file_path)
    if not v.speech:
        return
    transcribe.transcribe_speech(a.file_path, v.windows, v.whole_file)


@dataclass(frozen=True)
class Stage:
    name: str
    about: str
    status: Callable[[MediaAsset], str]
    run: Optional[Callable[[MediaAsset], None]] = None   # per asset; None for a bulk stage
    slot: Optional[str] = None                           # job slot the stage needs (checked before each batch when idle)
    parallel: bool = True                                # False for a model stage: one asset at a time
    default: bool = True                                 # part of a plain ``movie-maker index``
    bulk: bool = False                                   # runs its own loop over all pending assets (captions)


STAGES: Tuple[Stage, ...] = (
    Stage("dedupe", "representative frame, Vision labels, faces, text, feature print", _status_dedupe, _run_dedupe),
    Stage("gate", "speech windows per video (SoundAnalysis), decides what Whisper sees", _status_gate, _run_gate),
    Stage("framing", "faces, people, saliency and horizon of stills for Ken Burns", _status_framing, _run_framing),
    Stage("people", "face descriptors for the principal people model", _status_people, _run_people),
    Stage("pose", "body pose for reaction pairs (assets with faces or people)", _status_pose, _run_pose),
    Stage("ocr", "accurate text recognition where fast OCR saw text", _status_ocr, _run_ocr),
    Stage("focus", "focus and face grade of stills", _status_focus, _run_focus),
    Stage("highlights", "motion, shake, sharpness and audio interest of videos", _status_highlights, _run_highlights),
    Stage("transcripts", "Whisper on the speech windows of videos with speech", _status_transcripts, _run_transcripts,
          slot="whisper", parallel=False),
    Stage("captions", "one-sentence captions from the local vision model (loads and unloads 27 GB)", _status_captions,
          slot="captioner", parallel=False, default=False, bulk=True),
)
STAGE_NAMES = tuple(s.name for s in STAGES)


def select_stages(names: Optional[Sequence[str]]) -> List[Stage]:
    """The stages to run, in pipeline order. None means every default stage. Raises ``ValueError`` on an unknown name."""
    if not names:
        return [s for s in STAGES if s.default]
    bad = [n for n in names if n not in STAGE_NAMES]
    if bad:
        raise ValueError(f"unknown stage {bad}; known: {', '.join(STAGE_NAMES)}")
    return [s for s in STAGES if s.name in names]


# ------------------------------------------------------------------------------ asset set

def load_assets(media_dir: Path, manifest=None) -> List[MediaAsset]:
    """Scan and score the library (cheap, cached), applying the manifest's exclusions like ``prepare_assets``."""
    from src.director.pipeline import scan_and_score

    assets = scan_and_score(Path(media_dir), manifest)
    if manifest and manifest.exclude:
        assets = [a for a in assets if not manifest.is_excluded(a.id)]
    return assets


def kept_assets(assets: List[MediaAsset]) -> Tuple[List[MediaAsset], bool]:
    """(assets worth analysing further, whether junk and duplicates were dropped).

    The planner only sees what ``dedupe.filter_assets`` keeps, so the expensive stages skip junk and near-duplicates.
    That needs every dedupe analysis; until all are cached the whole list is returned and the flag is False."""
    from src.curate import dedupe

    if not assets or not all(dedupe.is_cached(a) for a in assets):
        return list(assets), False
    kept, _ = dedupe.filter_assets(assets)
    return kept, True


# ------------------------------------------------------------------------------ status sweep (dry run)

@dataclass
class StageCounts:
    name: str
    total: int = 0          # assets the stage looked at
    done: int = 0
    missing: int = 0
    skip: int = 0
    unknown: int = 0
    computed: int = 0       # filled by a real run
    failed: int = 0
    seconds: float = 0.0
    note: str = ""

    @property
    def pending(self) -> int:
        return self.missing + self.unknown


def sweep(assets: Sequence[MediaAsset], stages: Sequence[Stage]) -> List[StageCounts]:
    """Count cached and missing entries per stage without computing or writing anything."""
    _reset_memo()
    pool = kept_assets(list(assets))[0]
    out: List[StageCounts] = []
    for st in stages:
        looked_at = list(assets) if st.name == "dedupe" else pool
        c = StageCounts(st.name, total=len(looked_at))
        for a in looked_at:
            s = st.status(a)
            if s == DONE:
                c.done += 1
            elif s == SKIP:
                c.skip += 1
            elif s == UNKNOWN:
                c.unknown += 1
            else:
                c.missing += 1
        out.append(c)
    return out


# ------------------------------------------------------------------------------ the run

@dataclass
class IndexSummary:
    stages: List[StageCounts] = field(default_factory=list)
    stopped: Optional[str] = None      # why the run ended early, None when every stage finished
    seconds: float = 0.0

    @property
    def computed(self) -> int:
        return sum(s.computed for s in self.stages)

    @property
    def failed(self) -> int:
        return sum(s.failed for s in self.stages)

    @property
    def complete(self) -> bool:
        return self.stopped is None


class _Stop(Exception):
    """The deadline passed (or the idle wait ran out of time): end the run."""


def run_index(assets: List[MediaAsset], stages: Sequence[Stage], *, idle_gate=None, max_minutes: Optional[float] = None,
              workers: int = 1, log: Callable[[str], None] = print, clock: Callable[[], float] = time.monotonic,
              progress_every: float = 15.0, captions_url: Optional[str] = None,
              captions_model: Optional[str] = None) -> IndexSummary:
    """Run ``stages`` over ``assets``, skipping what is cached. Returns the per-stage counts.

    ``idle_gate`` (an ``IdleGate``) makes the run pause between batches whenever the machine is not idle.
    ``max_minutes`` stops the run cleanly at that age. ``workers`` is the batch size of the stages that may run in
    parallel; model stages always run one asset at a time."""
    t0 = clock()
    deadline = None if not max_minutes else t0 + max_minutes * 60.0
    summary = IndexSummary()
    # the expensive stages see only what the planner can see (no junk, no near-duplicates); that needs every dedupe
    # analysis, so the pool is narrowed once dedupe is cached, at the start or right after the dedupe stage
    pool = list(assets) if any(s.name == "dedupe" for s in stages) else kept_assets(list(assets))[0]

    def wait_turn(slot: Optional[str]) -> None:
        if deadline is not None and clock() >= deadline:
            raise _Stop("time limit")
        if idle_gate is not None and not idle_gate.check(slot).ok:
            if not idle_gate.wait(slot, deadline, on_wait=lambda why: log(f"  paused: {why}")):
                raise _Stop("time limit while waiting for the machine to be idle")
            log("  resumed")

    try:
        for st in stages:
            _reset_memo()
            counts = StageCounts(st.name, total=len(pool))
            summary.stages.append(counts)
            _run_stage(st, pool, counts, wait_turn, workers, log, clock, progress_every, captions_url, captions_model,
                       idle_gate, deadline)
            if st.name == "dedupe":
                pool = kept_assets(list(assets))[0]
    except _Stop as s:
        summary.stopped = str(s)
        log(f"stopped: {s}")
    summary.seconds = clock() - t0
    return summary


def _run_stage(st: Stage, pool: List[MediaAsset], counts: StageCounts, wait_turn, workers: int, log, clock,
               progress_every: float, captions_url, captions_model, idle_gate, deadline) -> None:
    t_stage = clock()
    statuses = [(a, st.status(a)) for a in pool]
    counts.done = sum(1 for _, s in statuses if s == DONE)
    counts.skip = sum(1 for _, s in statuses if s == SKIP)
    todo = [a for a, s in statuses if s in (MISSING, UNKNOWN)]
    counts.missing = len(todo)
    log(f"[{st.name}] {counts.done} cached, {len(todo)} to do" + (f", {counts.skip} not applicable" if counts.skip else ""))
    if not todo:
        return
    if st.bulk:
        _run_bulk(st, todo, counts, log, clock, captions_url, captions_model, idle_gate, deadline)
        counts.seconds = clock() - t_stage
        return
    step = max(1, workers) if st.parallel else 1
    last_report = clock()
    for i in range(0, len(todo), step):
        wait_turn(st.slot)
        batch = todo[i:i + step]
        results = _run_batch(st, batch, step)
        for a, err in results:
            if err is None:
                counts.computed += 1
            else:
                counts.failed += 1
                log(f"  [{st.name}] {a.id}: {err}")
        if clock() - last_report >= progress_every or i + step >= len(todo):
            n = min(i + step, len(todo))
            per = (clock() - t_stage) / max(1, n)
            log(f"[{st.name}] {n}/{len(todo)}  {counts.failed} failed  {per:.2f}s each")
            last_report = clock()
    counts.seconds = clock() - t_stage
    log(f"[{st.name}] done: {counts.computed} computed, {counts.failed} failed, {counts.seconds:.0f}s")


def _run_batch(st: Stage, batch: List[MediaAsset], step: int) -> List[Tuple[MediaAsset, Optional[str]]]:
    def one(a: MediaAsset) -> Tuple[MediaAsset, Optional[str]]:
        try:
            if st.status(a) in (DONE, SKIP):   # an earlier step of this run (or another process) already did it
                return a, None
            st.run(a)  # type: ignore[misc]
            return a, None
        except Exception as e:  # one bad asset never blocks the rest
            logger.debug("index %s %s failed", st.name, a.id, exc_info=True)
            return a, f"{type(e).__name__}: {e}"

    if step == 1:
        return [one(a) for a in batch]
    with ThreadPoolExecutor(max_workers=step) as ex:
        return list(ex.map(one, batch))


def _run_bulk(st: Stage, todo: List[MediaAsset], counts: StageCounts, log, clock, url, model, idle_gate, deadline) -> None:
    """The captions stage: take the exclusive slot, load the model, caption, unload. With an idle gate or a deadline
    the loop stops (and the model is unloaded) as soon as the machine is busy or time is up, instead of waiting with
    27 GB loaded."""
    from src.core import jobs as J
    from src.curate import captions as CAP

    try:
        lease = J.acquire(st.slot, f"index captions via {model or CAP.DEFAULT_MODEL}", wait=idle_gate is None, timeout=None if idle_gate is None else 0)
    except J.JobBusy as e:
        log(f"[{st.name}] skipped, slot busy: {e}")
        counts.note = "slot busy"
        return
    try:
        def go() -> bool:
            if deadline is not None and clock() >= deadline:
                return False
            return idle_gate is None or idle_gate.check(st.slot).ok

        with CAP.model_session(url, model) as server:
            counts.computed = CAP.caption_assets(todo, server, log=log, should_continue=go)
    except RuntimeError as e:
        log(f"[{st.name}] failed: {e}")
        counts.failed = len(CAP.pending(todo))
        counts.computed = len(todo) - counts.failed
        counts.note = "captioner failed, resumes next run"
    finally:
        lease.release()
    counts.missing = max(0, len(todo) - counts.computed)
    if counts.computed < len(todo) and not counts.failed:
        counts.note = "stopped early, resumes next run"
    log(f"[{st.name}] done: {counts.computed} captioned of {len(todo)}")
