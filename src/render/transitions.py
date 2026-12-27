"""
Exact-duration transition chain for the Director's Cut (plan decision D5).

Policy (see `apply_policy`): hard cut INTO every map segment, a 0.4 s dip
through black OUT of each map into its chapter's first shot, 0.6 s dissolves
between shots inside a chapter. The film fades in from black over 1.0 s and out
to black over 2.0 s (`build_xfade_graph(fade_in=, fade_out=)`).

All maths is done in whole frames (30 fps) so xfade offsets are frame exact and
the rendered length equals `total_duration` to the frame:

    start[0]   = 0
    start[i]   = start[i-1] + dur[i-1] - overlap(i-1 -> i)
    total      = start[-1] + dur[-1]
    overlap    = d for dissolve / dip_black, 0 for cut

Typical assembler call order:

    segs  = [Segment(path, dur, "map" | "shot", chapter), ...]
    trans = apply_policy(segs)
    path, starts, total = render_timeline(segs, trans, out_mp4)
    # `starts[i]` is where segs[i] begins on the final timeline (audio mixer
    # input); `total` is the picture length in seconds.

Inputs must already be normalized (1920x1080, 30 fps, yuv420p). The graph still
adds `settb=AVTB,fps=30,format=yuv420p,setsar=1` per input as a safety net and
trims every input to exactly its frame count (padding by cloning the last frame
if a source is shorter than requested).

Scaling: `render_timeline` renders groups of <= `max_group` segments to
intermediate files (split preferentially at hard cuts, i.e. one per chapter) and
joins them. When every group boundary is a cut, the join is a stream-copy
concat (no second generation loss); otherwise the join is another xfade chain.
It renders the whole timeline in one call and caches nothing. The assembler uses
`src.render.joins` instead (groups only at hard cuts, each cached under its own
hash, so one changed shot re-renders one group); `render_timeline` stays as the
single-pass reference and for the graph maths both share.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from src.core import safety

FPS = 30
FFMPEG = "/opt/homebrew/bin/ffmpeg" if Path("/opt/homebrew/bin/ffmpeg").exists() else "ffmpeg"
FFPROBE = "/opt/homebrew/bin/ffprobe" if Path("/opt/homebrew/bin/ffprobe").exists() else "ffprobe"

MAP_DIP_SEC = 0.4
DISSOLVE_SEC = 0.6
FADE_IN_SEC = 1.0
FADE_OUT_SEC = 2.0

_XFADE = {"dissolve": "fade", "dip_black": "fadeblack"}


@dataclass(frozen=True)
class Segment:
    """One already-normalized clip on the timeline. kind: "map" | "shot"."""

    path: Path | str
    duration_sec: float
    kind: str = "shot"
    chapter: Optional[str] = None

    @property
    def frames(self) -> int:
        return _frames(self.duration_sec)


@dataclass(frozen=True)
class Transition:
    """Join between consecutive segments: "cut" | "dissolve" | "dip_black"."""

    type: str = "cut"
    duration_sec: float = 0.0

    def __post_init__(self):
        if self.type not in ("cut", "dissolve", "dip_black"):
            raise ValueError(f"unknown transition type {self.type!r}")

    @property
    def frames(self) -> int:
        """Frames of overlap this transition consumes (0 for a cut)."""
        if self.type == "cut":
            return 0
        n = _frames(self.duration_sec)
        if n < 1:
            raise ValueError("dissolve/dip duration must be at least one frame")
        return n


def _frames(sec: float) -> int:
    return int(round(sec * FPS))


def _t(frames: int) -> float:
    return frames / FPS


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------

def apply_policy(
    segments: Sequence[Segment],
    dip_sec: float = MAP_DIP_SEC,
    dissolve_sec: float = DISSOLVE_SEC,
) -> List[Transition]:
    """D5 policy: cut into maps, dip out of a map, dissolve between shots."""
    out: List[Transition] = []
    for prev, cur in zip(segments, segments[1:]):
        if cur.kind == "map":
            out.append(Transition("cut", 0.0))
        elif prev.kind == "map":
            out.append(Transition("dip_black", dip_sec))
        else:
            out.append(Transition("dissolve", dissolve_sec))
    return out


# ---------------------------------------------------------------------------
# Layout maths
# ---------------------------------------------------------------------------

def _validate(segments: Sequence[Segment], transitions: Sequence[Transition]) -> None:
    if not segments:
        raise ValueError("no segments")
    if len(transitions) != len(segments) - 1:
        raise ValueError(
            f"need {len(segments) - 1} transitions for {len(segments)} segments, got {len(transitions)}"
        )
    for i, seg in enumerate(segments):
        need = (transitions[i - 1].frames if i > 0 else 0) + (
            transitions[i].frames if i < len(transitions) else 0
        )
        if seg.frames < max(need, 1):
            raise ValueError(
                f"segment {i} ({seg.duration_sec}s) is shorter than its transitions ({_t(need):.3f}s)"
            )


def layout_frames(
    segments: Sequence[Segment], transitions: Sequence[Transition]
) -> Tuple[List[int], int]:
    """Frame-exact (segment start frames, total frames)."""
    _validate(segments, transitions)
    starts = [0]
    for i in range(1, len(segments)):
        starts.append(starts[-1] + segments[i - 1].frames - transitions[i - 1].frames)
    return starts, starts[-1] + segments[-1].frames


def compute_layout(
    segments: Sequence[Segment], transitions: Sequence[Transition]
) -> Tuple[List[float], float]:
    """(segment start seconds on the final timeline, total seconds)."""
    starts, total = layout_frames(segments, transitions)
    return [_t(s) for s in starts], _t(total)


# ---------------------------------------------------------------------------
# Filter graph
# ---------------------------------------------------------------------------

def build_xfade_graph(
    segments: Sequence[Segment],
    transitions: Sequence[Transition],
    fade_in: float = 0.0,
    fade_out: float = 0.0,
    out_label: str = "vout",
    pix_fmt: str = "yuv420p",
    tail: str = "",
) -> Tuple[List[str], str, float, List[float]]:
    """
    Returns (input_args, filter_complex, total_duration, segment_starts).

    The final stream is labelled `[out_label]`. `fade_in`/`fade_out` are fades
    from/to black on the whole result (they do not change the duration).
    `pix_fmt` is the format every input is normalised to (xfade needs one format for both inputs; the ProRes
    intermediates are yuv422p10le). `tail` is a filter chain appended after the fades (colour tags, finishing look).
    """
    starts, total_f = layout_frames(segments, transitions)
    n = len(segments)

    input_args: List[str] = []
    parts: List[str] = []
    for i, seg in enumerate(segments):
        input_args += ["-i", str(seg.path)]
        parts.append(
            f"[{i}:v]tpad=stop_mode=clone:stop_duration=2,"
            f"trim=end_frame={seg.frames},setpts=PTS-STARTPTS,"
            f"settb=AVTB,fps={FPS},format={pix_fmt},setsar=1[s{i}]"
        )

    acc = "s0"
    acc_frames = segments[0].frames
    for i in range(1, n):
        tr = transitions[i - 1]
        nxt = f"s{i}"
        lbl = f"a{i}"
        if tr.type == "cut":
            parts.append(
                f"[{acc}][{nxt}]concat=n=2:v=1:a=0,setpts=PTS-STARTPTS,"
                f"settb=AVTB,fps={FPS},format={pix_fmt},setsar=1[{lbl}]"
            )
            acc_frames += segments[i].frames
        else:
            d = tr.frames
            offset = _t(acc_frames - d)
            parts.append(
                f"[{acc}][{nxt}]xfade=transition={_XFADE[tr.type]}:"
                f"duration={_t(d):.6f}:offset={offset:.6f},"
                f"settb=AVTB,fps={FPS},format={pix_fmt},setsar=1[{lbl}]"
            )
            acc_frames += segments[i].frames - d
        acc = lbl
    assert acc_frames == total_f

    fades = []
    if fade_in > 0:
        fades.append(f"fade=t=in:st=0:d={fade_in:.6f}")
    if fade_out > 0:
        fades.append(f"fade=t=out:st={_t(total_f) - fade_out:.6f}:d={fade_out:.6f}")
    chain = [*fades, tail] if tail else fades
    parts.append(f"[{acc}]{','.join(chain) if chain else 'null'}[{out_label}]")

    return input_args, ";".join(parts), _t(total_f), [_t(s) for s in starts]


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

DEFAULT_ENCODE = ["-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p"]


def _run(cmd: List[str]) -> None:
    r = safety.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({r.returncode}): {' '.join(cmd[:6])} ...\n{r.stderr[-2000:]}")


def _render_chain(
    segments, transitions, out_path: Path, fade_in: float, fade_out: float, encode: Sequence[str],
    pix_fmt: str = "yuv420p", tail: str = "",
) -> None:
    input_args, graph, total, _ = build_xfade_graph(segments, transitions, fade_in, fade_out, pix_fmt=pix_fmt, tail=tail)
    frames = _frames(total)
    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", *input_args,
           "-filter_complex", graph, "-map", "[vout]", "-an",
           "-frames:v", str(frames), "-r", str(FPS), *encode,
           "-movflags", "+faststart", str(out_path)]
    _run(cmd)


def plan_groups(
    segments: Sequence[Segment],
    transitions: Sequence[Transition],
    max_group: int = 12,
    min_group: int = 5,
) -> List[Tuple[int, int]]:
    """Split [0, n) into [a, b) ranges, closing at cuts (chapters) when big enough."""
    n = len(segments)
    groups, a = [], 0
    for i in range(1, n):
        size = i - a
        boundary_is_cut = transitions[i - 1].type == "cut"
        if size >= max_group or (boundary_is_cut and size >= min_group):
            groups.append((a, i))
            a = i
    groups.append((a, n))
    return groups


def render_timeline(
    segments: Sequence[Segment],
    transitions: Sequence[Transition],
    out_path,
    fade_in: float = FADE_IN_SEC,
    fade_out: float = FADE_OUT_SEC,
    max_group: int = 12,
    jobs: int = 2,
    encode: Sequence[str] = tuple(DEFAULT_ENCODE),
    work_dir: Optional[Path] = None,
    pix_fmt: str = "yuv420p",
    tail: str = "",
    suffix: str = ".mp4",
) -> Tuple[Path, List[float], float]:
    """Render the whole timeline to `out_path`. Returns (path, segment_starts, total_duration).

    `pix_fmt` and `tail` are passed to `build_xfade_graph` for every chain this renders (a stream-copy join of cut-only
    groups has no filter graph, so the parts must already carry them); `suffix` names the group part files (a container
    that can hold `encode`, e.g. ".mov" for ProRes)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    starts, total = compute_layout(segments, transitions)  # also validates
    groups = plan_groups(segments, transitions, max_group)

    if len(groups) == 1:
        _render_chain(segments, transitions, out_path, fade_in, fade_out, encode, pix_fmt, tail)
        return out_path, starts, total

    own_tmp = work_dir is None
    work = Path(tempfile.mkdtemp(prefix="timeline_", dir=out_path.parent)) if own_tmp else Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    try:
        part_paths = [work / f"part_{k:03d}{suffix}" for k in range(len(groups))]

        def do_group(k: int) -> None:
            a, b = groups[k]
            _render_chain(
                segments[a:b], transitions[a:b - 1], part_paths[k],
                fade_in if k == 0 else 0.0,
                fade_out if k == len(groups) - 1 else 0.0,
                encode, pix_fmt, tail,
            )

        with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
            list(ex.map(do_group, range(len(groups))))

        # Join stage: each part is a super-segment with its exact computed length.
        supers, joins = [], []
        for k, (a, b) in enumerate(groups):
            _, gtotal = compute_layout(segments[a:b], transitions[a:b - 1])
            supers.append(Segment(part_paths[k], gtotal, "group"))
            if k > 0:
                joins.append(transitions[a - 1])

        if all(t.type == "cut" for t in joins):
            lst = work / "concat.txt"
            lst.write_text("".join(f"file '{p.resolve()}'\n" for p in part_paths))
            _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
                  "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(out_path)])
        else:
            _render_chain(supers, joins, out_path, 0.0, 0.0, encode, pix_fmt, tail)
    finally:
        if own_tmp:
            shutil.rmtree(work, ignore_errors=True)
    return out_path, starts, total


def probe_frames(path) -> int:
    """Decoded video frame count (exact, slow-ish). For tests and QA."""
    r = subprocess.run(
        [FFPROBE, "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True)
    return int(r.stdout.strip().rstrip(","))


def probe_duration(path) -> float:
    r = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True)
    return float(r.stdout.strip())
