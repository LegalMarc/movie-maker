"""Disk budget of a render: what the picture stages need, per output, checked before they start.

A 4K film keeps ProRes intermediates: about 69 MB per second of picture per cache at 2160p, in three caches (the
graded source mezzanines, the shots, the join groups), per output. A 450 s film with an SDR and an HLG master is about 175 GiB in
``full`` mode, which no longer fits a Mac that is also holding the originals. This module holds the arithmetic and the two guards that
keep a render from dying on a full disk:

* :func:`budget` estimates, for each output, what stays on disk when its picture stage is done (``kept``), what its stage needs on top of
  that while it runs (``transient``) and what its master and delivery files weigh. :func:`check` compares the peak with the free space and
  raises :class:`DiskBudgetError` before any shot is rendered, naming the numbers, ``movie-maker clean`` with the space it would free, and
  the other ways out.
* :func:`ensure_free` is the run-time guard of ``lean`` mode: before each window of picture it checks the window fits, so a disk that
  something else filled during the render stops the render with the same message instead of failing in the middle of an ffmpeg write.

Cache modes (``cache:`` in story.yaml)
    ``full``  every intermediate stays (mezzanines, shots, join groups): a retrim, a retime or a one-shot swap is as cheap as it can be.
    ``lean``  only the join groups stay. The shots and mezzanines of a window of groups are made, the groups are rendered from them, and
              the shots and mezzanines no later window needs are removed. What a resume needs is exactly the groups already finished.
              A swap re-renders its group's shots from the sources instead of from cached shots.
    ``auto``  (default) ``lean`` for a frame taller than 1440 pixels, ``full`` otherwise: 1080p renders behave as before.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from src.render import intermediate

GIB = 2 ** 30
CACHE_MODES = ("auto", "full", "lean")
RESERVE_GIB = 2.0            # always left free: the sound work files, the metadata mux, the operating system
WINDOW_SEC = 30.0            # lean mode: seconds of picture whose shots and mezzanines exist at the same time
MEZZ_MARGIN = 1.13           # mezzanines hold 2 s of margin each side of a range: measured 78 MB per second of picture where the shots hold 69 (one 4K chapter, v7_4k_hdr_default.md)
MAP_SEC = 3.0                # a chapter's animated map clip
ENV_ALLOW_LOW = "MOVIE_MAKER_ALLOW_LOW_DISK"
# typical master bitrates at 2160p from the 4K benchmark (Mbps): the x264 CRF 18 master and the x265 CRF 19 HLG master
MASTER_MBPS_2160 = {"sdr709": 40.0, "hlg2020": 39.0}      # the HLG master measured 39.0 Mbps on a 4K chapter (v7_4k_hdr_default.md)
DEFAULT_MASTER_MBPS_2160 = 40.0
DELIVERY_MBPS_2160 = {"family-preview": 0.6, "tv-4k-hdr": 38.0, "youtube-4k": 45.0, "appletv-hdr": 40.0}     # tv-4k-hdr is capped at 40 Mbps, so it runs close to it


@dataclass(frozen=True)
class MasterState:
    """What is already in the output folder for one output. ``exists``: its master file. ``reencode``: the encode stage will run, which writes
    the video-only file and the muxed master beside an old master (about twice a master at the peak) and makes the delivery files again.
    ``missing``: the delivery presets whose file does not exist (None: all of them). An existing master that is not re-encoded costs nothing;
    a delivery file that is missing costs its size either way."""
    exists: bool = False
    reencode: bool = True
    missing: Optional[Sequence[str]] = None


@dataclass
class Guard:
    """What ``render_picture`` needs to check the disk before it renders: the film's length (it sizes the master), the outputs rendered
    after this one (their need counts ahead, so the SDR picture does not start when the HLG one cannot follow), the delivery presets and
    whether a shortfall only warns."""
    seconds: float
    later: Sequence[str] = ()
    presets: Sequence[str] = ()
    allow_low_disk: bool = False
    say: Optional[Callable[[str], None]] = None
    masters: Optional[dict] = None           # output -> MasterState: which masters and delivery files exist already and whether the encode will run again
    output_dir: Optional[Path] = None        # where the masters go; its volume is checked on its own when it is not the cache volume


class DiskBudgetError(RuntimeError):
    """The free space on the cache volume is less than the render needs. The message is the whole explanation."""


def resolve_mode(mode: Optional[str], frame_height: int) -> str:
    """``auto`` is ``lean`` for a frame taller than 1440 pixels (``intermediate.LARGE_FRAME_HEIGHT``) and ``full`` below it."""
    mode = (mode or "auto").strip().lower()
    if mode not in CACHE_MODES:
        raise ValueError(f"cache must be one of {CACHE_MODES}, got {mode!r}")
    if mode == "auto":
        return "lean" if frame_height > intermediate.LARGE_FRAME_HEIGHT else "full"
    return mode


def allow_low_disk_from_env() -> bool:
    return os.environ.get(ENV_ALLOW_LOW, "").strip().lower() in ("1", "true", "yes", "on")


def mb_per_sec(profile: str, width: int, height: int) -> float:
    """Megabytes of one second of picture in this ProRes profile at this frame size (measured at 2160p, scaled by the pixel count)."""
    return intermediate.MB_PER_SEC_2160[profile] * (width * height) / (3840 * 2160)


@dataclass(frozen=True)
class OutputNeed:
    """What one output's picture stage and master need, in GiB."""
    output: str
    kept: float             # on disk when the picture stage is done and stays: the join groups (all three caches in full mode)
    transient: float        # on disk during the stage on top of ``kept`` and gone after it (a lean window's shots and mezzanines)
    master: float           # the master and the delivery files made from it (the video-only file and the mux exist together once)

    @property
    def total(self) -> float:
        return self.kept + self.transient + self.master


@dataclass
class Budget:
    mode: str
    width: int
    height: int
    seconds: float
    needs: List[OutputNeed] = field(default_factory=list)
    reserve: float = RESERVE_GIB

    @property
    def steady(self) -> float:
        """What is on disk once every output is done."""
        return sum(n.kept + n.master for n in self.needs) + self.reserve

    def _peak(self, masters: bool) -> float:
        peak, before = 0.0, 0.0
        for n in self.needs:
            m = n.master if masters else 0.0
            peak = max(peak, before + n.kept + n.transient + m)
            before += n.kept + m
        return peak

    @property
    def peak(self) -> float:
        """The most the render holds at once: the outputs are rendered one after the other, so output ``i`` runs on top of everything the
        earlier outputs left (their groups and masters)."""
        return self._peak(True) + self.reserve

    @property
    def cache_peak(self) -> float:
        """The peak without the masters and delivery files, for a cache volume that does not hold the output folder."""
        return self._peak(False) + self.reserve

    @property
    def masters(self) -> float:
        """The masters and delivery files of every output together, for the output folder's own volume."""
        return sum(n.master for n in self.needs) + self.reserve

    def lines(self) -> List[str]:
        out = [f"{n.output}: {n.kept:.1f} GiB of {'join groups' if self.mode == 'lean' else 'mezzanines, shots and join groups'} kept"
               + (f" plus {n.transient:.1f} GiB of shots and mezzanines while a window renders" if n.transient else "")
               + f", {n.master:.1f} GiB of master and delivery files" for n in self.needs]
        return out


def _master_gib(output: str, seconds: float, width: int, height: int, presets: Sequence[str], state: MasterState = MasterState()) -> float:
    """The master and the delivery files an output still has to write. The master is the video-only file and the muxed file, which exist
    together (twice its size at the peak) whenever the encode runs, also beside an old master of the same name; a master that exists and is
    not re-encoded adds nothing. A delivery file counts when the encode runs (they are made again from the new master) or when it is missing."""
    scale = (width * height) / (3840 * 2160)
    mbps = MASTER_MBPS_2160.get(output, DEFAULT_MASTER_MBPS_2160) * scale
    encode_runs = (not state.exists) or state.reencode
    # presets that read this output's master: the HDR ones read the HDR master, the others the SDR one
    from src.render.delivery import PRESETS
    mine = [p for p in presets if p in PRESETS and PRESETS[p].output == output]
    missing = set(mine) if state.missing is None else set(state.missing)
    deliveries = sum(DELIVERY_MBPS_2160.get(p, 0.0) * scale for p in mine if encode_runs or p in missing)
    return seconds * ((2.0 * mbps if encode_runs else 0.0) + deliveries) / 8.0 * 1e6 / GIB


def output_need(output: str, *, seconds: float, width: int, height: int, mode: str, missing_seconds: Optional[float] = None,
                missing_shot_seconds: Optional[float] = None, fixed_seconds: float = 0.0, presets: Sequence[str] = (),
                shot_profile: Optional[str] = None, group_profile: Optional[str] = None, existing_groups_gib: float = 0.0,
                master: MasterState = MasterState()) -> OutputNeed:
    """The need of one output. ``seconds`` is the film's length (it sizes the master); ``missing_seconds`` the picture that still has to be
    rendered into groups and ``missing_shot_seconds`` the shots among it that are not cached (default: all of it), so a resume counts only
    what it will write. Full mode keeps those shots and their mezzanines; lean mode only has them while a window renders. ``fixed_seconds``
    is the length of the maps and cards of the film: their clips are kept in both modes, one set per output (an output whose picture is
    being rendered already has them on disk when the check runs, so it passes 0). ``existing_groups_gib`` is what an earlier render left
    of this output's join groups (``existing_group_gib``): it is not written again. ``master``: what the output folder holds already
    (see ``MasterState``)."""
    shot = shot_profile or intermediate.select(height).profile
    group = group_profile or intermediate.group_profile(height)
    missing = seconds if missing_seconds is None else max(0.0, min(missing_seconds, seconds))
    shots = missing if missing_shot_seconds is None else max(0.0, min(missing_shot_seconds, missing))
    r_shot, r_group = mb_per_sec(shot, width, height), mb_per_sec(group, width, height)
    if mode == "lean":
        window = min(WINDOW_SEC, missing)
        kept, transient = missing * r_group, window * (1.0 + MEZZ_MARGIN) * r_shot       # a window's shots and its mezzanines
    else:
        kept, transient = missing * r_group + shots * (1.0 + MEZZ_MARGIN) * r_shot, 0.0
    kept += fixed_seconds * r_shot
    kept_gib = max(0.0, kept * 1e6 / GIB - existing_groups_gib)
    return OutputNeed(output, kept_gib, transient * 1e6 / GIB, _master_gib(output, seconds, width, height, presets, master))


def budget(outputs: Sequence[str], *, seconds: float, width: int, height: int, mode: str, presets: Sequence[str] = (),
           missing_seconds: Optional[dict] = None, missing_shot_seconds: Optional[dict] = None, fixed_seconds: Optional[dict] = None,
           existing_groups_gib: Optional[dict] = None, masters: Optional[dict] = None, **kw) -> Budget:
    """The budget of rendering ``outputs`` in order. ``missing_seconds`` and ``missing_shot_seconds`` map an output to the picture (and shot)
    seconds that still need rendering; an output not in them is rendered whole. ``existing_groups_gib`` maps an output to the join groups an
    earlier render left that this one reuses; ``masters`` maps an output to its ``MasterState``."""
    miss, miss_shots, fixed = missing_seconds or {}, missing_shot_seconds or {}, fixed_seconds or {}
    states, existing = masters or {}, existing_groups_gib or {}
    return Budget(mode, width, height, seconds,
                  [output_need(o, seconds=seconds, width=width, height=height, mode=mode, missing_seconds=miss.get(o),
                               missing_shot_seconds=miss_shots.get(o), fixed_seconds=fixed.get(o, 0.0), presets=presets,
                               existing_groups_gib=existing.get(o, 0.0), master=states.get(o, MasterState()), **kw)
                   for o in outputs])


# ------------------------------------------------------------------------------------------------ what an earlier render left

_PROFILE_TAGS = {"proxy": "apco", "lt": "apcs", "standard": "apcn", "hq": "apch"}      # the ProRes 422 fourcc of each profile
_SDR_LIST = re.compile(r"^picture_[0-9a-f]{16}\.concat\.txt$")


def _group_matches(path: Path, width: int, height: int, profile: str) -> bool:
    """The group file is a ProRes of this frame size and profile (so this plan can reuse it, in a render that keys it the same)."""
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,codec_tag_string", "-of", "json", str(path)],
                           capture_output=True, text=True, timeout=30)
        st = (json.loads(r.stdout or "{}").get("streams") or [{}])[0]
    except (OSError, subprocess.SubprocessError, ValueError):
        return False
    return (st.get("width"), st.get("height")) == (width, height) and st.get("codec_tag_string") == _PROFILE_TAGS.get(profile)


def existing_group_gib(cache_dir: Path, output: str, width: int, height: int, group_profile: Optional[str] = None) -> float:
    """GiB of the join groups the newest picture list of ``output`` names, when they are of this frame size and group profile (an earlier
    render of a similar plan: a resume, an iteration after a swap). The groups of a plan that changed are counted too, which is why the
    precise check in ``render_picture`` (the exact missing groups) is the one that refuses; this one is for what comes later."""
    from src.render import joins

    cache_dir = Path(cache_dir)
    prefix = "picture_" if output == "sdr709" else f"picture_{output}_"
    lists = [p for p in cache_dir.glob(f"{prefix}*.concat.txt") if (_SDR_LIST.match(p.name) if output == "sdr709" else True)]
    if not lists:
        return 0.0
    newest = max(lists, key=lambda p: p.stat().st_mtime)
    members = [m for m in joins.read_members(newest) if m.is_file()]
    if not members or not _group_matches(members[0], width, height, group_profile or intermediate.group_profile(height)):
        return 0.0
    return sum(m.stat().st_size for m in members) / GIB


# ------------------------------------------------------------------------------------------------ free space

def free_gib(path: Path) -> float:
    """Free space, in GiB, of the volume that holds ``path`` (or the nearest folder above it that exists)."""
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free / GIB


def reclaimable_gib() -> Optional[float]:
    """What ``movie-maker clean`` would free right now (its dry run), or None when that cannot be worked out here."""
    try:
        from src.core import cleanup as CL, config
        from src.render import color
        refs, ids = CL.gather_references(config.WORKSPACE_ROOT, config.OUTPUT_DIR)
        items = CL.plan_cleanup(config.OUTPUT_DIR, config.CACHE_DIR, refs, project_ids=ids, notes=[], lut_dir=color.LUT_DIR)
        return sum(c.bytes for c in items) / GIB
    except Exception:  # noqa: BLE001  a hint, never a reason to fail
        return None


def message(b: Budget, free: float, cache_dir: Path, *, need: Optional[float] = None, what: str = "render") -> str:
    need = b.peak if need is None else need
    lines = [f"Not enough disk space for this {what}: a {b.width}x{b.height} film of {b.seconds:.0f} s with cache {b.mode} needs about "
             f"{need:.0f} GiB at its peak and {b.steady:.0f} GiB when it is done, and the volume holding {cache_dir} has {free:.0f} GiB free "
             f"(short by {need - free:.0f} GiB; Time Machine local snapshots are not counted as free)."]
    lines += ["  " + ln for ln in b.lines()]
    rec = reclaimable_gib()
    lines.append("What you can do:")
    lines.append("  - `movie-maker clean` lists what it would remove (old masters, intermediates of earlier renders, stale colour tables)"
                 + (f"; its dry run finds {rec:.1f} GiB right now" if rec is not None else "") + "; add --apply to remove it, --older-than 0 to also offer files from the last two weeks.")
    if b.mode != "lean":
        lines.append("  - `cache: lean` in story.yaml keeps only the join groups (about a third of the space) and re-renders a swapped shot from its source.")
    if any(n.output != "sdr709" for n in b.needs):
        lines.append("  - `outputs: [sdr709]` drops the HLG master and its caches.")
    if b.height > 1080:
        small = budget([n.output for n in b.needs], seconds=b.seconds, width=1920, height=1080, mode="lean")
        lines.append(f"  - `resolution: [1920, 1080]` with `cache: lean` (the 1080p film) needs about {small.peak:.0f} GiB at the peak for this film.")
    lines.append(f"  - Free the space some other way, or run anyway with --allow-low-disk (or {ENV_ALLOW_LOW}=1) when you know part of the "
                 "cache is there already.")
    return "\n".join(lines)


def _same_volume(a: Path, b: Path) -> bool:
    def probe(p: Path) -> Path:
        p = Path(p)
        while not p.exists() and p != p.parent:
            p = p.parent
        return p
    try:
        return os.stat(probe(a)).st_dev == os.stat(probe(b)).st_dev
    except OSError:
        return True


def check(b: Budget, cache_dir: Path, *, allow_low_disk: bool = False, say=None, output_dir: Optional[Path] = None, what: str = "render",
          warn_only: bool = False) -> float:
    """Raise :class:`DiskBudgetError` when the budget's peak does not fit the free space of the cache volume (and, when ``output_dir`` is on
    another volume, when the masters do not fit that one). Returns the free GiB of the cache volume. With ``allow_low_disk`` or
    ``warn_only`` the shortfall is said (through ``say``) and the render goes on."""
    split = output_dir is not None and not _same_volume(cache_dir, output_dir)
    free = free_gib(cache_dir)
    need = b.cache_peak if split else b.peak
    problems = []
    if need > free:
        problems.append(message(b, free, cache_dir, need=need, what=what))
    if split:
        out_free = free_gib(output_dir)
        if b.masters > out_free:
            problems.append(f"Not enough disk space for the masters: they need about {b.masters:.0f} GiB with the {b.reserve:.0f} GiB kept free and the "
                            f"volume holding {output_dir} has {out_free:.0f} GiB free. `movie-maker clean` lists old masters it can remove.")
    if not problems:
        return free
    text = "\n".join(problems)
    if allow_low_disk or warn_only or allow_low_disk_from_env():
        if say is not None:
            say("WARNING (disk): " + text.replace("\n", "\n  "))
        return free
    raise DiskBudgetError(text)


def ensure_free(cache_dir: Path, need_gib: float, *, what: str, allow_low_disk: bool = False, say=None) -> float:
    """The lean-mode guard before each window: ``need_gib`` more than the reserve must be free now."""
    free = free_gib(cache_dir)
    if free >= need_gib + RESERVE_GIB:
        return free
    text = (f"The disk filled up during the render: {what} needs about {need_gib:.1f} GiB (plus {RESERVE_GIB:.0f} GiB kept free) and the "
            f"volume holding {cache_dir} has {free:.1f} GiB free. Everything finished so far is kept: free some space "
            "(`movie-maker clean` lists what it can remove) and continue with `movie-maker render --resume`.")
    if allow_low_disk or allow_low_disk_from_env():
        if say is not None:
            say("WARNING (disk): " + text)
        return free
    raise DiskBudgetError(text)
