"""Chapter preview (roadmap item Q3): one chapter, or one shot with its neighbours, at 540p in about a minute.

``movie-maker preview --project P --chapter ID [--shot N]`` and the review page's Preview buttons (through
``movie-maker review watch``, see ``src/editorial/watch.py``) render a short clip that shows the chapter as the next full
render would, without touching the project and without any model:

* The plan is the real one. ``director.dry_run.plan_in_memory`` plans the whole film (the planner is global: it allocates
  runtime, borrows shots and builds the montages across chapters) with the human decisions read the way the render reads
  them, in memory: ``edit.sqlite`` overlaid with an unsaved ``review/decisions.json`` (trims, swaps, must and never, shot
  order), and story edits of that file (script, cards, score palette) applied to the manifest in memory
  (``editorial.sources.story_with_edits``). Nothing is written to the project, its database or its cache.
* The picture is the film's own engine: ``director.layout`` for the segments and transitions, ``VideoAssembler`` at 960x540
  (its cache keys include the size, so 540p clips cache apart from the 1080p ones), the same join groups, finishing look and
  lower-thirds. The animated map is drawn at 1080p (its type is laid out for it, and the clip is usually already cached)
  and scaled down.
* The narration is the cached take (``voice.cached.CachedVoice``: no synthesis, no Whisper). A chapter whose script changed
  since the last voice render plays the earlier take and the result says so.
* The sound is the film's mixer (``audio.build.build_audio``: narration, ambience, clip sound, breathing windows, ducking)
  over the existing score of the last full render, cut to the chapter's span. The score keeps the level it has in the film
  (the gain the mixer gave the whole file), and the mix gets the master gain of the last render. A chapter whose length
  changed gets the slice time-stretched (within 3 percent, ``music.stretch``) or trimmed or extended with a short fade.
* Shot mode renders the chapter in full for sound and cuts out the window of the shot, the one before it and the one after it,
  with the picture of just those three shots (their own transitions between them).

The result file is ``review/media/previews/<id>.mp4``; ``ckpt.set_preview`` names it in ``status.json`` for the page.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from src.core import safety
from src.core.config import CACHE_DIR, MUSIC_DIR, OUTPUT_DIR
from src.core.jobs import job
from src.core.manifest import ProjectManifest
from src.core.models import NarrativeStoryboard
from src.director import layout as L
from src.render import intermediate as I
from src.render.checkpoint import current_checkpoint, media_listing_fingerprint, project_inputs, short_hash

logger = logging.getLogger(__name__)

DEFAULT_HEIGHT = 540
REQUESTS_DIR = "preview_requests"
PREVIEW_DIR = Path("media") / "previews"
PREVIEW_STAGES = ["preview_plan", "preview_score", "preview_picture", "preview_audio", "preview_encode"]
SAMPLE_RATE = 48000
SCORE_FADE_IN_SEC = 0.08
SCORE_FADE_OUT_SEC = 0.4
AUDIO_TAIL_FADE_SEC = 0.25
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")


class PreviewError(RuntimeError):
    """A preview that cannot be made (unknown chapter, bad request); the message is shown to the user as it is."""


# ------------------------------------------------------------------------------------------------ the request

@dataclass(frozen=True)
class PreviewRequest:
    """What the page asks for. ``id`` names the result files (``<id>.mp4`` and ``<id>.json`` in ``review/media/previews``)."""
    id: str
    chapter: str
    shot: Optional[int] = None        # 1-based place of the shot in its chapter
    asset: Optional[str] = None       # the shot's asset id; wins over ``shot`` when the plan still holds it
    height: int = DEFAULT_HEIGHT
    requested_at: str = ""

    @staticmethod
    def make_id(chapter: str, shot: Optional[int] = None) -> str:
        return f"{chapter}_s{shot}" if shot else chapter


def parse_request(data: object, fallback_id: str = "") -> PreviewRequest:
    """A request document as the page writes it::

        {"id": "cluster_3", "chapter": "cluster_3", "shot": 7, "asset": "IMG_1133.MOV", "height": 540, "requested_at": "ISO"}

    ``shot`` and ``asset`` only for the per-shot button. Every field is checked: the id becomes a file name."""
    if not isinstance(data, dict):
        raise PreviewError("the request is not a JSON object")
    chapter = data.get("chapter")
    if not isinstance(chapter, str) or not SAFE_ID.match(chapter):
        raise PreviewError(f"bad chapter id {chapter!r}")
    shot = data.get("shot")
    if shot is not None:
        if isinstance(shot, bool) or not isinstance(shot, int) or not 1 <= shot <= 999:
            raise PreviewError(f"bad shot number {shot!r}: use a whole number from 1")
    asset = data.get("asset")
    if asset is not None and (not isinstance(asset, str) or not asset or len(asset) > 200):
        raise PreviewError("bad asset id")
    height = data.get("height", DEFAULT_HEIGHT)
    if isinstance(height, bool) or not isinstance(height, int) or not 180 <= height <= 1080:
        raise PreviewError(f"bad height {height!r}: use a whole number from 180 to 1080")
    rid = data.get("id") or fallback_id or PreviewRequest.make_id(chapter, shot)
    if not isinstance(rid, str) or not SAFE_ID.match(rid):
        raise PreviewError(f"bad request id {rid!r}")
    return PreviewRequest(rid, chapter, shot, asset, int(height), str(data.get("requested_at") or ""))


# ------------------------------------------------------------------------------------------------ the project's inputs

def load_preview_manifest(project_dir: Path) -> Tuple[ProjectManifest, List[str]]:
    """The manifest with the page's story edits applied in memory, and a note for each applied edit.

    ``story.yaml`` is not written. Edits the page saved in ``review/decisions.json`` (or ingested earlier into
    ``edit.sqlite``) that are newer than the file apply, by the rules of ``review ingest``; an invalid set is ignored with a note."""
    from src.editorial.overrides import load_overrides
    from src.editorial.sources import story_with_edits

    project_dir = Path(project_dir)
    manifest = ProjectManifest.load(project_dir)
    notes: List[str] = []
    edits = load_overrides(project_dir).edits()
    if edits:
        data, rep = story_with_edits(project_dir, edits)
        if rep.errors:
            notes.append("story edits ignored: " + "; ".join(rep.errors[:3]))
        elif rep.changes:
            manifest = ProjectManifest.model_validate(data)
            manifest.root = project_dir
            notes.append("story edits applied in memory (not written to story.yaml): " + ", ".join(p for p, _, _ in rep.changes[:6])
                         + (" ..." if len(rep.changes) > 6 else ""))
    return manifest, notes


def decisions_summary(project_dir: Path) -> dict:
    """Which decisions the preview read: the sha of ``review/decisions.json`` (when there is one), when it was saved, and how
    many asset decisions and story edits the planner and the manifest saw (database plus file)."""
    import hashlib as _h
    from src.editorial.overrides import DECISIONS_FILE, load_overrides

    project_dir = Path(project_dir)
    f = project_dir / DECISIONS_FILE
    out: dict = {"file": None, "saved_at": None, "assets": 0, "edits": 0}
    if f.is_file():
        raw = f.read_bytes()
        out["file"] = _h.sha256(raw).hexdigest()[:8]
        try:
            out["saved_at"] = json.loads(raw.decode("utf-8")).get("saved_at")
        except ValueError:
            pass
    ov = load_overrides(project_dir)
    out["assets"] = ov.asset_decision_count()
    out["edits"] = len(ov.edits())
    return out


# ------------------------------------------------------------------------------------------------ the last full render

@dataclass
class LastRender:
    """What the preview borrows from the newest finished render: its storyboard (where each chapter sits on the film's
    timeline and so in the score), the score file and the master gain."""
    storyboard: NarrativeStoryboard
    stem: str
    source: str                         # how it was found, for the notes
    score: Optional[Path] = None
    master_gain_db: Optional[float] = None


def _read_json(p: Path) -> Optional[dict]:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _master_gain(render_json: Optional[dict], target: float = -16.0) -> Optional[float]:
    m = ((render_json or {}).get("audio") or {}).get("master") or {}
    i = m.get("input_I")
    return round(float(target) - float(i), 3) if isinstance(i, (int, float)) and np.isfinite(i) else None


def find_last_render(manifest: ProjectManifest, output_dir: Path = OUTPUT_DIR, music_dir: Path = MUSIC_DIR,
                     runs_base: Optional[Path] = None, stem: Optional[str] = None,
                     score_override: Optional[Path] = None) -> Optional[LastRender]:
    """The newest full render of the project that left a storyboard beside its master.

    1. ``stem`` given: ``<output_dir>/<stem>.storyboard.json``.
    2. The newest finished ``render`` or ``iterate`` run of the project (``data/runs``) whose ``encode`` stage wrote a master with a
       storyboard beside it; its ``score`` stage names the score file.
    3. The newest ``<stem>.storyboard.json`` in the output folder that has a ``.render.json`` and an ``.mp4`` beside it (plans
       and review runs have neither).
    The score is ``score_override``, else the run's, else ``<music_dir>/score_cues_<project_id>.wav``."""
    from src.render.checkpoint import list_runs

    output_dir = Path(output_dir)
    pid = getattr(manifest, "project_id", "") or "project"
    found: Optional[Tuple[str, Path, str, Optional[str]]] = None   # (stem, storyboard path, source, score path from the run)
    if stem:
        p = output_dir / f"{stem}.storyboard.json"
        if not p.is_file():
            raise PreviewError(f"no storyboard {p}")
        found = (stem, p, f"--from-render {stem}", None)
    else:
        for st in list_runs(pid, runs_base):
            if st.get("command", "render") not in ("render", "iterate"):
                continue
            by = {s["name"]: s for s in st.get("stages", [])}
            enc = ((by.get("encode") or {}).get("outputs") or {}).get("data") or {}
            if (by.get("encode") or {}).get("status") != "done" or not enc.get("output"):
                continue
            sbp = Path(enc["output"]).with_suffix(".storyboard.json")
            if sbp.is_file():
                score = (((by.get("score") or {}).get("outputs") or {}).get("data") or {}).get("score")
                found = (sbp.name[:-len(".storyboard.json")], sbp, f"render run {st.get('run_id')}", score)
                break
        if found is None:
            cands = [sb for sb in output_dir.glob("*.storyboard.json")
                     if sb.with_name(sb.name.replace(".storyboard.json", ".render.json")).is_file()
                     and sb.with_name(sb.name.replace(".storyboard.json", ".mp4")).is_file()]
            if cands:
                newest = max(cands, key=lambda p: p.with_name(p.name.replace(".storyboard.json", ".render.json")).stat().st_mtime)
                found = (newest.name[:-len(".storyboard.json")], newest, "newest render in the output folder", None)
    if found is None:
        return None
    fstem, sbp, source, run_score = found
    sb = NarrativeStoryboard.model_validate_json(sbp.read_text(encoding="utf-8"))
    score: Optional[Path] = None
    for cand in (score_override, run_score, Path(music_dir) / f"score_cues_{pid}.wav"):
        if cand and Path(cand).is_file():
            score = Path(cand)
            break
    return LastRender(sb, fstem, source, score, _master_gain(_read_json(sbp.with_name(fstem + ".render.json"))))


# ------------------------------------------------------------------------------------------------ storyboard cuts

def chapter_storyboard(sb: NarrativeStoryboard, chapter_id: str) -> NarrativeStoryboard:
    """A deep copy of ``sb`` holding only chapter ``chapter_id`` (no cold open, title, reprise or end card), laid out from t = 0 at its
    map. The chapter's map, shots, transitions and narration are those of the film."""
    chap = next((c for c in sb.chapters if c.chapter_id == chapter_id), None)
    if chap is None:
        known = ", ".join(c.chapter_id for c in sb.chapters)
        raise PreviewError(f"the plan has no chapter {chapter_id!r} (chapters: {known})")
    if not chap.clips:
        raise PreviewError(f"chapter {chapter_id} has no shots in the plan")
    sub = sb.model_copy(update={"chapters": [chap], "cold_open": [], "reprise": [], "opening_card": None, "end_card": None}, deep=True)
    L.apply_layout(sub)
    return sub


@dataclass(frozen=True)
class ShotWindow:
    first: int            # indices into the chapter's clips
    last: int
    index: int            # the requested shot
    start_sec: float      # of the window on the chapter's timeline
    end_sec: float
    note: str = ""


def shot_window(sub: NarrativeStoryboard, shot: Optional[int] = None, asset: Optional[str] = None) -> ShotWindow:
    """The requested shot with the one before and the one after it, on the timeline of a laid-out single-chapter storyboard."""
    chap = sub.chapters[0]
    clips = chap.clips
    idx, note = None, ""
    if asset:
        idx = next((i for i, c in enumerate(clips) if c.asset_id == asset), None)
        if idx is None and shot is None:
            raise PreviewError(f"asset {asset} is not in chapter {chap.chapter_id} of the preview plan")
        if idx is None:
            note = f"{asset} is not in the preview plan (a decision moved or replaced it): showing the shot now at place {shot}"
    if idx is None:
        if shot is None or not 1 <= shot <= len(clips):
            raise PreviewError(f"chapter {chap.chapter_id} has {len(clips)} shots: there is no shot {shot}")
        idx = shot - 1
    starts = L.segment_starts(sub)
    lo, hi = max(0, idx - 1), min(len(clips) - 1, idx + 1)
    t0 = starts[f"clip:{clips[lo].clip_id}"]
    t1 = starts[f"clip:{clips[hi].clip_id}"] + clips[hi].duration_sec
    return ShotWindow(lo, hi, idx, t0, t1, note)


def window_storyboard(sub: NarrativeStoryboard, win: ShotWindow) -> NarrativeStoryboard:
    """The picture of a shot window: the chosen clips with the transitions between them. The first one is entered by a cut (no
    map before it), and a chapter whose card the map carries gets no lower-third on the window's first shot either."""
    chap = sub.chapters[0]
    w = chap.model_copy(update={"clips": [c for c in chap.clips[win.first:win.last + 1]], "voiceover": None,
                                "map_scene": None, **({"card_title": None} if chap.map_scene is not None else {})}, deep=True)
    return sub.model_copy(update={"chapters": [w]}, deep=True)


def chapter_summary(sub: NarrativeStoryboard) -> dict:
    chap = sub.chapters[0]
    return {"chapter": chap.chapter_id, "shots": len(chap.clips), "seconds": round(float(sub.actual_duration_sec), 2)}


# ------------------------------------------------------------------------------------------------ the score

def _score_identity(path: Path) -> dict:
    st = Path(path).stat()
    return {"path": str(Path(path).resolve()), "size": st.st_size, "mtime": int(st.st_mtime)}


def score_gain_db(score: Path, music_lufs: float = -23.0, cache_dir: Optional[Path] = None) -> float:
    """The gain the mixer gives the whole score file (``audio.mix.render_mix`` normalises the file to ``music_lufs`` before it
    cuts it to the film), so a slice can be mixed at the level it has in the film. Measured once per file and cached."""
    from src.audio.loudness import gain_to_lufs, integrated_lufs  # noqa: F401
    from src.audio.mix import load_48k_stereo

    cdir = Path(cache_dir or CACHE_DIR) / "preview"
    cdir.mkdir(parents=True, exist_ok=True)
    key = short_hash({**_score_identity(score), "target": music_lufs})
    cache = cdir / f"score_gain_{key}.json"
    got = _read_json(cache)
    if got and "gain_db" in got:
        return float(got["gain_db"])
    cur = integrated_lufs(load_48k_stereo(Path(score)))
    gain = float(np.clip(music_lufs - cur, -40.0, 40.0)) if np.isfinite(cur) else 0.0
    cache.write_text(json.dumps({"gain_db": gain, "lufs": cur, **_score_identity(score)}), encoding="utf-8")
    return gain


def read_span(score: Path, start_sec: float, length_sec: float) -> np.ndarray:
    """``length_sec`` seconds of the score from ``start_sec`` as float32 stereo at 48 kHz, zero-padded past the end of the file."""
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly

    with sf.SoundFile(str(score)) as f:
        sr = f.samplerate
        a = int(round(max(start_sec, 0.0) * sr))
        n = int(round(length_sec * sr))
        f.seek(min(a, f.frames))
        x = f.read(n, dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = x[:, :2]
    if sr != SAMPLE_RATE:
        g = gcd(sr, SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, sr // g, axis=0).astype(np.float32)
    want = int(round(length_sec * SAMPLE_RATE))
    if x.shape[0] < want:
        x = np.pad(x, ((0, want - x.shape[0]), (0, 0)))
    return x[:want]


def fit_score(score: Path, old_start: float, old_len: float, new_len: float, max_stretch: Optional[float] = None) -> Tuple[np.ndarray, str]:
    """The chapter's slice of the score at its new length. Returns (samples of exactly ``new_len`` seconds, how it was fitted).

    Same length (within 5 ms): the slice as it is. Within ``max_stretch`` (3 percent, ``music.stretch.MAX_STRETCH``): the slice
    time-stretched by new over old, pitch kept, so the chapter's music still ends where the chapter does. Further off: the
    slice trimmed, or extended with the music that follows it in the film. A short fade closes it either way."""
    from src.music.stretch import MAX_STRETCH, time_stretch

    cap = MAX_STRETCH if max_stretch is None else max_stretch
    ratio = new_len / old_len if old_len > 0 else 1.0
    if abs(new_len - old_len) <= 0.005:
        x, how = read_span(score, old_start, new_len), "same length"
    elif abs(ratio - 1.0) <= cap:
        x = time_stretch(read_span(score, old_start, old_len), ratio, SAMPLE_RATE)
        want = int(round(new_len * SAMPLE_RATE))
        x = x[:want] if x.shape[0] >= want else np.pad(x, ((0, want - x.shape[0]), (0, 0)), mode="edge")
        how = f"time-stretched x{ratio:.4f}"
    else:
        x = read_span(score, old_start, new_len)
        how = f"{'trimmed' if new_len < old_len else 'extended'} ({old_len:.2f} s in the last render, {new_len:.2f} s now)"
    return fade_edges(x), how


def fade_edges(x: np.ndarray, fade_in: float = SCORE_FADE_IN_SEC, fade_out: float = SCORE_FADE_OUT_SEC) -> np.ndarray:
    """A copy of ``x`` (n, channels) with a linear fade in over ``fade_in`` seconds and a fade out over ``fade_out`` seconds."""
    x = np.array(x, dtype=np.float32, copy=True)
    n_in, n_out = min(int(fade_in * SAMPLE_RATE), x.shape[0]), min(int(fade_out * SAMPLE_RATE), x.shape[0])
    if n_in > 1:
        x[:n_in] *= np.linspace(0.0, 1.0, n_in, dtype=np.float32)[:, None]
    if n_out > 1:
        x[-n_out:] *= np.linspace(1.0, 0.0, n_out, dtype=np.float32)[:, None]
    return x


@dataclass
class ScoreSlice:
    path: Optional[Path]
    gain_db: Optional[float]
    fit: str
    old_span: Optional[Tuple[float, float]] = None


def make_score_slice(last: Optional[LastRender], chapter_id: str, new_len: float, work_dir: Path, score_wav: Optional[Path] = None,
                     no_music: bool = False, notes: Optional[List[str]] = None) -> ScoreSlice:
    """The score of the chapter as a WAV of exactly ``new_len`` seconds (written to ``work_dir``, cached), or no score with the reason in ``notes``."""
    import soundfile as sf

    notes = notes if notes is not None else []
    if no_music:
        return ScoreSlice(None, None, "no music (asked for)")
    score = Path(score_wav) if score_wav else (last.score if last else None)
    if last is None and score is None:
        notes.append("no earlier full render was found: the preview has no score")
        return ScoreSlice(None, None, "no score")
    if score is None or not Path(score).is_file():
        notes.append("the last render's score file was not found (use --score-wav): the preview has no score")
        return ScoreSlice(None, None, "no score")
    span = None
    if last is not None:
        span = next(((a, b) for cid, a, b in L.chapter_spans(last.storyboard) if cid == chapter_id), None)
    if span is None:
        notes.append(f"chapter {chapter_id} is not in the last render ({last.stem if last else 'none'}): the preview has no score")
        return ScoreSlice(None, None, "no score")
    a, b = span
    gain = score_gain_db(score)
    key = short_hash({**_score_identity(score), "a": round(a, 3), "b": round(b, 3), "len": round(new_len, 3), "v": 1})
    out = Path(work_dir) / f"score_{chapter_id}_{key}.wav"
    how_file = out.with_suffix(".json")
    if out.is_file() and _read_json(how_file):
        how = _read_json(how_file)["fit"]
    else:
        x, how = fit_score(score, a, b - a, new_len)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + ".part.wav")
        sf.write(str(tmp), x, SAMPLE_RATE, subtype="FLOAT")
        tmp.replace(out)
        how_file.write_text(json.dumps({"fit": how}), encoding="utf-8")
    if abs((b - a) - new_len) > 0.005:
        notes.append(f"chapter length changed from {b - a:.2f} s in the last render to {new_len:.2f} s: score {how}")
    return ScoreSlice(out, gain, how, (a, b))


# ------------------------------------------------------------------------------------------------ audio and encode

def preview_master(mix_wav: Path, out_wav: Path, gain_db: Optional[float]) -> dict:
    """Master the chapter mix. With the master gain of the last render the chapter keeps its loudness in the film (a chapter that
    is quiet in the film is quiet here); without one it is normalised to -16 LUFS like a whole film."""
    import soundfile as sf
    from src.audio.master import master, true_peak_limit

    if gain_db is None:
        return {"mode": "normalised", **master(mix_wav, out_wav)}
    x, sr = sf.read(str(mix_wav), dtype="float32", always_2d=True)
    y = true_peak_limit(x * np.float32(10 ** (gain_db / 20)), -1.45, sr)
    sf.write(str(out_wav), y, sr, subtype="FLOAT")
    return {"mode": "film gain", "gain_db": gain_db}


def cut_audio(wav: Path, out_wav: Path, start_sec: float, length_sec: float) -> Path:
    """The ``length_sec`` seconds of ``wav`` from ``start_sec``, with a short fade at both ends so the cut does not click."""
    import soundfile as sf

    with sf.SoundFile(str(wav)) as f:
        sr = f.samplerate
        f.seek(min(int(round(start_sec * sr)), f.frames))
        x = f.read(int(round(length_sec * sr)), dtype="float32", always_2d=True)
    want = int(round(length_sec * sr))
    if x.shape[0] < want:
        x = np.pad(x, ((0, want - x.shape[0]), (0, 0)))
    sf.write(str(out_wav), fade_edges(x, 0.02, AUDIO_TAIL_FADE_SEC), sr, subtype="FLOAT")
    return out_wav


def encode_preview(picture: Path, audio_wav: Path, out: Path, total_sec: float) -> Path:
    """One light encode of the picture (its concat list of ProRes groups) and the mixed audio: H.264 yuv420p BT.709, AAC 160 kbps."""
    from src.render import joins
    from src.render.assembler import _run

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.mp4")
    _run(["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error", *joins.concat_input_args(picture), "-i", str(audio_wav),
          "-map", "0:v", "-map", "1:a", "-vf", "format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-profile:v", "high",
          "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
          "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2", "-t", f"{total_sec:.3f}", "-movflags", "+faststart", str(tmp)])
    tmp.replace(out)
    return out


# ------------------------------------------------------------------------------------------------ the session

@dataclass
class PreviewResult:
    output: Path
    duration_sec: float
    chapter: str
    shot: Optional[int]
    height: int
    seconds: float                                  # wall time of the whole preview
    stage_seconds: Dict[str, float]
    notes: List[str] = field(default_factory=list)
    plan: dict = field(default_factory=dict)
    decisions: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["output"] = str(self.output)
        return d


@contextlib.contextmanager
def asr_cache_only():
    """No Whisper inside the block: ``audio.transcribe`` serves its cache only (a miss is an empty transcript), whatever the planner
    asks for. Used around the plan, where dialogue selection transcribes the videos it considers."""
    import os
    from src.audio.transcribe import CACHE_ONLY_ENV

    prev = os.environ.get(CACHE_ONLY_ENV)
    os.environ[CACHE_ONLY_ENV] = "1"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(CACHE_ONLY_ENV, None)
        else:
            os.environ[CACHE_ONLY_ENV] = prev


PREVIEW_PRORES_PROFILE = "lt"


def use_preview_codec() -> str:
    """Make this process's render intermediates ProRes LT instead of HQ unless ``MOVIE_MAKER_PRORES_PROFILE`` says otherwise.

    The shots and join groups of a 540p preview are cached like any others and HQ costs about 30 MB for a four second shot at 540p
    (a chapter leaves about 1 GB); LT is half of that and indistinguishable once the preview is encoded to H.264. The profile is part
    of every cache key, so these files never mix with the full render's. Call before the first render in the process (the codec is
    decided once). Returns the profile in use."""
    import os

    os.environ.setdefault("MOVIE_MAKER_PRORES_PROFILE", PREVIEW_PRORES_PROFILE)
    I.select.cache_clear()
    return os.environ["MOVIE_MAKER_PRORES_PROFILE"]


def preview_size(sb: NarrativeStoryboard, height: int) -> Tuple[int, int]:
    """Width and height of the preview: the film's aspect at ``height`` (both even)."""
    h = int(height) - int(height) % 2
    w = int(round(sb.width * h / sb.height / 2.0)) * 2
    return w, h


@dataclass
class _PlanEntry:
    key: str
    storyboard: NarrativeStoryboard
    durations: Dict[str, float]          # source file -> length in seconds, for the video shots (the beat snap must not run a shot past its source)
    manifest: ProjectManifest
    voice: object
    notes: List[str]
    decisions: dict = field(default_factory=dict)   # what decisions.json and the database held when the plan was made or checked


PLAN_KEEP = 4   # plans kept on disk per project
PICTURE_ONLY_INPUTS = ("mood", "correction", "outputs")   # project_inputs components that move the picture and never the plan (the HDR master of O2 is an extra picture and encode)


class PreviewSession:
    """One project's previews. The plan is kept for as long as its inputs (project files, decisions, the media folder, the voice
    cache, the code) do not change: in memory for the next request of this process, and on disk for the next process, so a second
    chapter requested a moment later, or by another command, costs no re-plan (the plan is the slow step: minutes on 800 files)."""

    def __init__(self, project_dir: Path, media_dir: Optional[Path] = None, voice_sample: Optional[Path] = None,
                 from_render: Optional[str] = None, score_wav: Optional[Path] = None, no_music: bool = False,
                 keep_lock: bool = True, jobs: int = 3, say: Callable[[str], None] = lambda m: None,
                 output_dir: Optional[Path] = None, cache_dir: Optional[Path] = None, runs_base: Optional[Path] = None,
                 music_dir: Optional[Path] = None):
        """``runs_base``: the folder of this project's checkpoint runs (default ``data/runs/<project>``); the last render is looked up in
        it and the preview's own run is written to it."""
        self.project_dir = Path(project_dir)
        self.runs_base = Path(runs_base) if runs_base else None
        self.media_dir, self.voice_sample = media_dir, voice_sample
        self.from_render, self.score_wav, self.no_music, self.keep_lock = from_render, score_wav, no_music, keep_lock
        self.jobs, self.say = jobs, say
        self.output_dir = Path(output_dir) if output_dir else Path(OUTPUT_DIR)
        self.cache_dir = Path(cache_dir) if cache_dir else Path(CACHE_DIR)
        self.music_dir = Path(music_dir) if music_dir else Path(MUSIC_DIR)
        self._plan: Optional[_PlanEntry] = None

    # ---- stage 1: the plan
    def _plan_dir(self, manifest: ProjectManifest) -> Path:
        return self.cache_dir / "preview" / (getattr(manifest, "project_id", "") or "project")

    def plan(self) -> Tuple[_PlanEntry, str]:
        """(plan entry, where it came from: ``"memory"``, ``"disk"`` or ``"planned"``). Plans in memory with the decisions applied and the
        cached narration; the only thing written is the plan's own cache file."""
        from src.director.dry_run import plan_in_memory
        from src.director.pipeline import resolve_media_dir
        from src.render.checkpoint import code_fingerprint
        from src.voice.cached import CachedVoice

        manifest, notes = load_preview_manifest(self.project_dir)
        decisions = decisions_summary(self.project_dir)
        media = resolve_media_dir(manifest, self.media_dir)
        (self.cache_dir / "voiceover").mkdir(parents=True, exist_ok=True)        # so the voice cache stamp below is the same before and after the first plan
        # a chapter's mood, the correction setting and a shot's manual grade change only the picture (render.checkpoint): they are
        # not part of the plan's key, so a slider on the Grade tab never re-plans. The picture reads them fresh, below.
        inputs = {k: v for k, v in project_inputs(manifest, self.voice_sample).items() if k not in PICTURE_ONLY_INPUTS}
        key = short_hash({**inputs, "media": media_listing_fingerprint(media),
                          "keep_lock": self.keep_lock, "voice_cache": _voice_cache_stamp(self.cache_dir), "code": code_fingerprint(), "v": 1})
        if self._plan is not None and self._plan.key == key:
            self._plan.decisions = decisions       # the same decisions, perhaps saved again since
            self._plan.manifest = manifest         # with this moment's mood and correction settings
            return self._plan, "memory"
        voice = CachedVoice(self.cache_dir, pronunciations=manifest.pronunciations, project_dir=self.project_dir)
        pdir = self._plan_dir(manifest)
        cached = _read_json(pdir / f"plan_{key}.json")
        if cached and cached.get("key") == key:
            self._plan = _PlanEntry(key, NarrativeStoryboard.model_validate_json(cached["storyboard"]), cached["durations"], manifest, voice,
                                    notes + cached["notes"], decisions)
            return self._plan, "disk"
        stem = Path(manifest.output_filename).stem
        # the lineage the next iterate or render plans under, so a shot order saved against the last plan or render still applies
        with asr_cache_only():
            res = plan_in_memory(manifest, lineage=[stem, f"{stem}_plan"], keep_lock=self.keep_lock, synthesizer=voice, media_dir=media,
                                 voice_sample=self.voice_sample)
        plan_notes: List[str] = []
        if voice.stale:
            plan_notes.append("narration changed since the last voice render, so the earlier take plays and its words may not match the page: "
                              + ", ".join(sorted(voice.stale)))
        if voice.missing:
            plan_notes.append("no narration audio is cached for " + ", ".join(sorted(voice.missing)) + ": those chapters play without narration")
        used = {c.source_path for c in L.all_clips(res.storyboard)}
        durations = {a.file_path: float(a.duration_sec) for a in res.assets if a.file_path in used and a.duration_sec}
        self._save_plan(pdir, key, res.storyboard, durations, plan_notes)
        self._plan = _PlanEntry(key, res.storyboard, durations, manifest, voice, notes + plan_notes, decisions)
        return self._plan, "planned"

    @staticmethod
    def _save_plan(pdir: Path, key: str, sb: NarrativeStoryboard, durations: Dict[str, float], notes: List[str]) -> None:
        """Keep the plan for the next process. A failure to write it costs only the next plan's time."""
        try:
            from src.render.checkpoint import write_json_atomic
            pdir.mkdir(parents=True, exist_ok=True)
            write_json_atomic(pdir / f"plan_{key}.json", {"key": key, "storyboard": sb.model_dump_json(), "durations": durations, "notes": notes})
            old = sorted(pdir.glob("plan_*.json"), key=lambda f: f.stat().st_mtime, reverse=True)[PLAN_KEEP:]
            for f in old:
                f.unlink(missing_ok=True)
        except OSError as e:
            logger.warning("preview plan not cached: %s", e)

    # ---- the preview
    def render(self, req: PreviewRequest, out: Optional[Path] = None) -> PreviewResult:
        """Make the preview file for ``req`` and return what was done. Raises ``PreviewError`` for a request the plan cannot satisfy."""
        from src.audio.build import DEFAULT_MIX, build_audio
        from src.audio.mix import MixParams
        from src.render.assembler import VideoAssembler

        ckpt = current_checkpoint()
        ckpt.declare(PREVIEW_STAGES, options={"command": "preview", "chapter": req.chapter, "shot": req.shot, "height": req.height})
        t_all = time.time()
        times: Dict[str, float] = {}
        notes: List[str] = []
        out = Path(out) if out else self.project_dir / "review" / PREVIEW_DIR / f"{req.id}.mp4"
        safety.assert_not_in_media(out)

        t = time.time()
        with ckpt.stage("preview_plan", {"chapter": req.chapter}, reusable=False) as st:
            entry, plan_from = self.plan()
            sub = chapter_storyboard(entry.storyboard, req.chapter)
            notes += entry.notes
            st.complete(data={"plan_from": plan_from, **chapter_summary(sub)})
        times["plan"] = round(time.time() - t, 2)
        sb = entry.storyboard
        total = float(sub.actual_duration_sec)
        work = self.cache_dir / "preview" / (getattr(entry.manifest, "project_id", "") or "project") / req.chapter
        work.mkdir(parents=True, exist_ok=True)

        t = time.time()
        with ckpt.stage("preview_score", {"chapter": req.chapter}, reusable=False) as st:
            last = find_last_render(entry.manifest, self.output_dir, self.music_dir, runs_base=self.runs_base, stem=self.from_render, score_override=self.score_wav)
            if last is None and not self.no_music and not self.score_wav:
                notes.append("no earlier full render was found: the preview has no score and no film loudness")
            elif last is not None:
                notes.append(f"score and loudness from {last.stem} ({last.source})")
            score = make_score_slice(last, req.chapter, total, work, self.score_wav, self.no_music, notes)
            if score.path is not None:
                from src.audio.beats import beat_grid_from_samples
                from src.director.beatsnap import snap_storyboard

                import soundfile as sf
                x, sr = sf.read(str(score.path), dtype="float32", always_2d=True)
                grid = beat_grid_from_samples(x.mean(axis=1), sr)
                snap = snap_storyboard(sub, grid, entry.durations)   # cuts land on the beats of the slice that plays under them
                notes.append(f"cuts snapped to the score: {snap['moved']} of {snap['cuts']} moved, mean {snap['mean_abs_shift']:.2f} s")
            st.complete(data={"fit": score.fit, "gain_db": score.gain_db})
        times["score"] = round(time.time() - t, 2)
        total = float(sub.actual_duration_sec)

        win = None
        if req.shot or req.asset:
            win = shot_window(sub, req.shot, req.asset)
            if win.note:
                notes.append(win.note)
        pic_sb = window_storyboard(sub, win) if win else sub

        w, h = preview_size(sb, req.height)
        assembler = VideoAssembler(self.cache_dir, self.output_dir, manifest=entry.manifest, width=w, height=h, fps=sb.fps,
                                   jobs=self.jobs, map_reference=preview_size(sb, min(sb.height, 1080)))   # a 4K film previews with 1080p maps
        t = time.time()
        with ckpt.stage("preview_picture", {"chapter": req.chapter}, reusable=False) as st:
            with job("ffmpeg", description=f"preview picture {req.id}", cpu_slots=assembler.jobs):
                picture, _starts, pic_total = assembler.render_picture(pic_sb, fade_out=0.0)
            st.complete(data={"size": [w, h], "seconds": round(pic_total, 3)})
        times["picture"] = round(time.time() - t, 2)

        t = time.time()
        with ckpt.stage("preview_audio", {"chapter": req.chapter}, reusable=False) as st:
            drop = [c.chapter_id for c in sub.chapters if c.voiceover is not None and not c.voiceover.audio_file_path]
            for c in sub.chapters:
                if c.chapter_id in drop:
                    c.voiceover = None
            mix = dataclasses.replace(MixParams(**DEFAULT_MIX), music_gain_db=score.gain_db) if score.gain_db is not None else MixParams(**DEFAULT_MIX)
            with job("ffmpeg", description=f"preview audio {req.id}", cpu_slots=1):
                mix_wav, report = build_audio(sub, L.segment_starts(sub), total, entry.voice, self.voice_sample, work, score.path, self.cache_dir,
                                              mix_params=mix, with_master=False)
            mastered = work / "master.wav"
            m = preview_master(mix_wav, mastered, last.master_gain_db if last else None)
            for cid, rep in (report.get("ambience") or {}).items():
                if rep.get("borrowed_from"):
                    notes.append(f"the ambience bed of {cid} is borrowed from {rep['borrowed_from']} in the film; the preview plays without it")
            audio = cut_audio(mastered, work / f"audio_{req.id}.wav", win.start_sec, pic_total) if win else \
                cut_audio(mastered, work / f"audio_{req.id}.wav", 0.0, pic_total)
            st.complete(data={"master": m, "window": [win.start_sec, win.end_sec] if win else None})
        times["audio"] = round(time.time() - t, 2)

        t = time.time()
        with ckpt.stage("preview_encode", {"chapter": req.chapter}, reusable=False) as st:
            with job("ffmpeg", description=f"preview encode {req.id}", cpu_slots=2):
                encode_preview(picture, audio, out, pic_total)
            st.complete(data={"output": str(out)}, files=[out])
        times["encode"] = round(time.time() - t, 2)

        try:
            ckpt.set_preview(out, f"{req.id} ({pic_total:.0f} s, {w}x{h})")
        except Exception:  # noqa: BLE001  the status file is a convenience
            pass
        shots = len(pic_sb.chapters[0].clips)
        return PreviewResult(out, round(pic_total, 3), req.chapter, req.shot, h, round(time.time() - t_all, 2), times, notes,
                             {**chapter_summary(sub), "window": [round(win.start_sec, 2), round(win.end_sec, 2)] if win else None,
                              "shots_rendered": shots, "plan_from": plan_from, "score": score.fit, "size": [w, h]},
                             entry.decisions)


def _voice_cache_stamp(cache_dir: Path) -> list:
    d = Path(cache_dir) / "voiceover"
    try:
        return [d.stat().st_mtime_ns, len(list(d.glob("vo_*.wav")))]
    except OSError:
        return []


# ------------------------------------------------------------------------------------------------ running one

def _foreign_run_active(review_dir: Path, window_sec: float = 60.0) -> bool:
    """A render or iterate run of another process is writing ``status.json`` (it says running and was updated in the last
    minute): a preview then leaves the file alone and only answers its own request."""
    import os
    from datetime import datetime
    from src.core.status import read_status

    doc = read_status(review_dir)
    if not doc or doc.get("state") != "running" or doc.get("pid") == os.getpid():
        return False
    try:
        age = time.time() - datetime.fromisoformat(str(doc.get("updated_at"))).timestamp()
    except (TypeError, ValueError):
        return False
    return age < window_sec


def run_preview(session: PreviewSession, req: PreviewRequest, say: Callable[[str], None] = lambda m: None,
                out: Optional[Path] = None, status: bool = True) -> PreviewResult:
    """One preview as a checkpoint run of its own (command ``preview``; stage names ``preview_*`` keep its durations out of the
    ETA of a render). While it runs ``review/status.json`` shows its step and progress, unless another process's run owns the file."""
    from src.core import status as S
    from src.render.checkpoint import checkpoint_scope

    manifest = ProjectManifest.load(session.project_dir)
    ckpt = checkpoint_scope(getattr(manifest, "project_id", "") or "project", base=session.runs_base, say=say, command="preview")
    review = session.project_dir / "review"
    if status and not _foreign_run_active(review):
        S.attach(ckpt, review, "preview")
    with ckpt:
        res = session.render(req, out)
        ckpt.finish({"output": str(res.output), "seconds": res.seconds, "chapter": req.chapter})
    return res


def make_preview_renderer(session: PreviewSession, say: Callable[[str], None] = lambda m: None) -> Callable[[PreviewRequest, Path], dict]:
    """The renderer the watcher calls: ``(request, out_mp4) -> info`` for the result file (see ``editorial.watch.PreviewWatcher``)."""
    def render(req: PreviewRequest, out: Path) -> dict:
        res = run_preview(session, req, say=say, out=out)
        d = res.as_dict()
        return {"chapter": req.chapter, "shot": req.shot, "asset": req.asset, "height": res.height, "duration_sec": d["duration_sec"],
                "seconds": d["seconds"], "stage_seconds": d["stage_seconds"], "notes": d["notes"], "plan": d["plan"], "decisions": d["decisions"]}
    return render
