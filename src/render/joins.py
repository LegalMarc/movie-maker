"""Incremental picture join: the timeline is cut into groups at hard cuts, each group is rendered and cached under a hash of
its own contents, and the picture is the stream-copy concatenation of the groups.

Why: a change to one shot used to change the hash of the whole joined picture, so every dissolve and every frame of the
film was re-rendered. A group's hash covers only its member segments (by file name, which is content addressed), the
transitions between them, its fades, the finishing look and the lower-thirds that land inside it, so a swap re-renders that
shot, its transition neighbours (they are in the same group, because a dissolve never crosses a group boundary) and the
group's own join, and nothing else. Groups are ProRes (``render.intermediate``), which is intra-only, so concatenating them
with ``-c copy`` is frame exact and costs no generation.

Group rules
    * A boundary lies only on a hard cut (a dissolve or a dip needs both of its shots in one filter graph).
    * A group has at least ``min_group`` segments (the tail is merged into its predecessor if it is shorter), so a film does
      not become hundreds of one-shot files. There is no upper limit: a run of dissolves with no cut stays one group.
    * A boundary never falls inside a lower-third's life. The overlay is drawn inside the group that owns its start frame,
      and that group always contains the whole overlay, so nothing is cut off at a boundary (the one exception is the
      film's own end, where it ends with the film as before). A boundary that would split an overlay is simply skipped.

A group does not know where it sits on the film's timeline: its overlays are placed at frames local to the group and
its fade-out is a flag, so moving a group later in the film (because an earlier shot got longer) keeps its cache hit.
"""

from __future__ import annotations

import hashlib
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

from src.core import safety
from src.render import intermediate
from src.render.transitions import FPS, Segment, Transition, build_xfade_graph, layout_frames

logger = logging.getLogger(__name__)

MIN_GROUP = 3
GROUP_VERSION = 1   # bump when the group graph or its inputs change in a way the key does not see
MIN_BYTES = 1000


@dataclass(frozen=True)
class MaskedFinish:
    """The finishing look of an HDR master, in the precision and the light domain it needs (``render.hdr``). ffmpeg's ``vignette`` works
    on 8 bits and multiplies the signal, which for an HLG picture rounds a sky to 8 bits and darkens bright areas far more than dark ones.
    This one converts the picture to scene-linear light (``to_linear``, a 1D table), multiplies it by ``mask`` (a 16 bit grey image
    holding the vignette's falloff as a scene-light factor) in float, converts back (``from_linear``) and adds the same grain as
    the SDR finishing (``tail``). ``matrix`` is swscale's name of the picture's YCbCr matrix. As a group-key part it is its ``str``."""

    mask: Path
    to_linear: Path
    from_linear: Path
    tail: str
    matrix: str = "bt2020"

    def __str__(self) -> str:
        return f"masked:{Path(self.mask).name}:{Path(self.to_linear).name}:{Path(self.from_linear).name}:{self.tail}:{self.matrix}"

    def __bool__(self) -> bool:
        return True

    def graph(self, in_label: str, mask_input: int, out_label: str, pix_fmt: str) -> str:
        def q(p: Path) -> str:      # a path inside a filter option
            return str(p).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
        m = self.matrix
        return (f"[{in_label}]scale=in_color_matrix={m}:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int,format=gbrpf32le,"
                f"lut1d=file='{q(self.to_linear)}':interp=linear[lin_{out_label}];[{mask_input}:v]format=gbrpf32le[mask_{out_label}];"
                f"[lin_{out_label}][mask_{out_label}]blend=all_mode=multiply,lut1d=file='{q(self.from_linear)}':interp=linear,"
                f"scale=out_color_matrix={m}:out_range=tv:flags=accurate_rnd+full_chroma_int,format={pix_fmt}{',' + self.tail if self.tail else ''}[{out_label}]")


@dataclass(frozen=True)
class Overlay:
    """A pre-rendered RGBA clip (alpha fades baked in) that appears at ``start_frame`` for ``frames`` frames."""

    clip: Path
    start_frame: int
    frames: int

    @property
    def end_frame(self) -> int:
        return self.start_frame + self.frames


@dataclass(frozen=True)
class Group:
    a: int                                  # first segment index on the film timeline
    b: int                                  # one past the last
    start_frame: int                        # of the group on the film timeline (not part of its key)
    frames: int
    segments: Tuple[Segment, ...]
    transitions: Tuple[Transition, ...]     # between the group's own segments
    overlays: Tuple[Overlay, ...]           # start frames are local to the group
    fade_in: float
    fade_out: float


def run_ffmpeg(cmd: Sequence[str]) -> None:
    """The one place a group render runs ffmpeg (tests replace it to count invocations)."""
    r = safety.run(list(cmd), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({r.returncode}): {' '.join(cmd[:6])} ...\n{r.stderr[-2000:]}")


def plan_groups(
    segments: Sequence[Segment],
    transitions: Sequence[Transition],
    overlays: Sequence[Overlay] = (),
    min_group: int = MIN_GROUP,
) -> List[Tuple[int, int]]:
    """Split [0, n) into [a, b) ranges at hard cuts. ``overlays`` carry film-timeline frames (see the module rules)."""
    n = len(segments)
    starts, _ = layout_frames(segments, transitions)
    groups, a = [], 0
    for i in range(1, n):
        if i - a < min_group or transitions[i - 1].type != "cut":
            continue
        if any(o.start_frame < starts[i] < o.end_frame for o in overlays):
            continue
        groups.append((a, i))
        a = i
    groups.append((a, n))
    if len(groups) > 1 and groups[-1][1] - groups[-1][0] < min_group:
        (pa, _), (_, pb) = groups[-2], groups[-1]
        groups[-2:] = [(pa, pb)]
    return groups


def build_groups(
    segments: Sequence[Segment],
    transitions: Sequence[Transition],
    overlays: Sequence[Overlay] = (),
    fade_in: float = 0.0,
    fade_out: float = 0.0,
    min_group: int = MIN_GROUP,
) -> List[Group]:
    starts, total = layout_frames(segments, transitions)
    ranges = plan_groups(segments, transitions, overlays, min_group)
    out: List[Group] = []
    for k, (a, b) in enumerate(ranges):
        seg, tr = tuple(segments[a:b]), tuple(transitions[a:b - 1])
        _, frames = layout_frames(seg, tr)
        g0 = starts[a]
        mine = tuple(Overlay(o.clip, o.start_frame - g0, o.frames) for o in overlays if g0 <= o.start_frame < g0 + frames)
        out.append(Group(a, b, g0, frames, seg, tr, mine, fade_in if k == 0 else 0.0,
                         fade_out if k == len(ranges) - 1 else 0.0))
    owned = sum(len(g.overlays) for g in out)
    if owned != len(overlays):
        raise ValueError(f"{len(overlays) - owned} overlay(s) start outside the timeline")
    return out


def group_key(g: Group, *, size: Tuple[int, int], render_version: int, finishing: Optional[str],
              codec_id: Optional[str] = None) -> str:
    """Content hash of everything the group's file depends on, and nothing about where the group sits in the film."""
    parts = (GROUP_VERSION, render_version, codec_id or intermediate.codec_id(), size, finishing or "",
             [(Path(s.path).name, s.frames) for s in g.segments],
             [(t.type, t.frames) for t in g.transitions],
             f"{g.fade_in:.4f}", f"{g.fade_out:.4f}",
             [(o.clip.name, o.start_frame, o.frames) for o in g.overlays])
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode())
        h.update(b"\x1f")
    return h.hexdigest()[:16]


def group_graph(g: Group, codec: intermediate.Codec, finishing: Optional[object]) -> Tuple[List[str], str]:
    """(ffmpeg input args, filter_complex ending in ``[vout]``): xfade chain, fades, finishing look, lower-thirds, format. ``finishing``
    is a filter fragment (the SDR master's) or a ``MaskedFinish`` (an HDR master's, which reads its vignette mask as the last input)."""
    n = len(g.segments)
    args, graph, _total, _ = build_xfade_graph(g.segments, g.transitions, g.fade_in, g.fade_out, out_label="g",
                                               pix_fmt=codec.pix_fmt)
    parts, cur = [graph], "g"
    mask_input = n + len(g.overlays)
    if isinstance(finishing, MaskedFinish):
        parts.append(finishing.graph(cur, mask_input, "fin", codec.pix_fmt))
        cur = "fin"
    elif finishing:
        parts.append(f"[{cur}]{finishing}[fin]")
        cur = "fin"
    for k, o in enumerate(g.overlays):
        args += ["-i", str(o.clip)]
        parts.append(f"[{n + k}:v]setpts=PTS+{o.start_frame / FPS:.6f}/TB[o{k}]")
        parts.append(f"[{cur}][o{k}]overlay=x=0:y=0:format=auto:eof_action=pass[l{k}]")
        cur = f"l{k}"
    if isinstance(finishing, MaskedFinish):
        args += ["-loop", "1", "-framerate", str(FPS), "-i", str(finishing.mask)]
    parts.append(f"[{cur}]{codec.format_filter()}[vout]")
    return args, ";".join(parts)


def render_group(g: Group, out: Path, codec: intermediate.Codec, finishing: Optional[str]) -> Path:
    """Render one group to ``out`` (a ``.part`` file first, so a killed render never leaves a cache hit)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part" + codec.suffix)
    args, graph = group_graph(g, codec, finishing)
    run_ffmpeg(["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error", *args, "-filter_complex", graph,
                "-map", "[vout]", "-an", "-frames:v", str(g.frames), "-r", str(FPS), *codec.encode_args(), str(part)])
    part.replace(out)
    return out


def group_paths(groups: Sequence[Group], group_dir: Path, *, size: Tuple[int, int], render_version: int,
                finishing: Optional[object] = None, output: str = intermediate.DEFAULT_OUTPUT) -> List[Path]:
    """The cache file name of every group, rendered or not (what ``render_groups`` would write)."""
    codec = intermediate.select(size[1], output, role="group")
    return [Path(group_dir) / f"group_{group_key(g, size=size, render_version=render_version, finishing=finishing, codec_id=codec.id)}{codec.suffix}"
            for g in groups]


def render_groups(
    groups: Sequence[Group],
    group_dir: Path,
    *,
    size: Tuple[int, int],
    render_version: int,
    finishing: Optional[str] = None,
    jobs: int = 2,
    on_render: Optional[Callable[[Group, Path], None]] = None,
    output: str = intermediate.DEFAULT_OUTPUT,
) -> List[Path]:
    """The cached file of every group, rendering the ones that are missing (``jobs`` at a time). In film order. ``output`` selects the
    master the groups are tagged for (an HDR master's groups are separate files with their own keys)."""
    codec = intermediate.select(size[1], output, role="group")
    group_dir = Path(group_dir)
    paths = group_paths(groups, group_dir, size=size, render_version=render_version, finishing=finishing, output=output)
    todo = [(g, p) for g, p in zip(groups, paths) if not (p.exists() and p.stat().st_size > MIN_BYTES)]
    if todo:
        t0 = time.time()

        def one(item: Tuple[Group, Path]) -> None:
            g, p = item
            render_group(g, p, codec, finishing)
            if on_render:
                on_render(g, p)

        with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
            list(ex.map(one, todo))
        logger.info("rendered %d of %d join groups in %.0fs", len(todo), len(groups), time.time() - t0)
    return paths


def write_concat_list(paths: Sequence[Path], list_path: Path, header: Sequence[str] = ()) -> Path:
    """An ffmpeg concat-demuxer list. ``header`` lines become ``#`` comments (the demuxer ignores them)."""
    lines = [f"# {h}\n" for h in header]
    for p in paths:
        q = str(Path(p).resolve()).replace("'", "'\\''")
        lines.append(f"file '{q}'\n")
    list_path = Path(list_path)
    list_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = list_path.with_suffix(list_path.suffix + ".tmp")
    tmp.write_text("".join(lines))
    tmp.replace(list_path)
    return list_path


def read_header(list_path: Path) -> List[str]:
    return [ln[2:].rstrip("\n") for ln in Path(list_path).read_text().splitlines(True) if ln.startswith("# ")]


def read_members(list_path: Path) -> List[Path]:
    """The files a concat list names, in order (the inverse of ``write_concat_list``)."""
    out: List[Path] = []
    for ln in Path(list_path).read_text().splitlines():
        if ln.startswith("file '") and ln.endswith("'"):
            out.append(Path(ln[6:-1].replace("'\\''", "'")))
    return out


def concat_input_args(picture: Path) -> List[str]:
    """ffmpeg input args that read ``picture``: a concat list (``.txt``) through the demuxer, anything else as a file."""
    if Path(picture).suffix == ".txt":
        return ["-f", "concat", "-safe", "0", "-i", str(picture)]
    return ["-i", str(picture)]


def concat_copy(paths: Sequence[Path], out: Path, work: Optional[Path] = None) -> Path:
    """Stream-copy the groups into one file (the delivery encode reads the list directly; this is for QA and tests)."""
    out = Path(out)
    lst = write_concat_list(paths, (Path(work) if work else out.parent) / (out.stem + ".concat.txt"))
    run_ffmpeg(["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                "-c", "copy", str(out)])
    return out
