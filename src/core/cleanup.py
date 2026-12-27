"""Disk cleanup (R9): ``movie-maker clean [--keep N] [--older-than DAYS] [--apply]``.

Planning and applying are separate. :func:`plan_cleanup` is pure: it looks at two folders and a
:class:`References` value and returns a list of :class:`Candidate` (path, bytes, reason, category). Nothing is removed
until :func:`apply_plan` runs, and the command only calls it with ``--apply``.

What may be offered
    * **Masters** in ``data/outputs``: ``*.mp4`` grouped by project and lineage (the file stem without its ``_vN``
      token, so ``sample_trip_directors_cut_v5`` and ``..._v6`` are one lineage). The newest ``--keep`` per lineage
      stay, and so does every master a review-page run refers to. JSON files (render, storyboard, notes) are never
      touched, kept render or not: they are small and they are the record.
    * **Render intermediates** in ``data/cache`` that the pipeline rebuilds from the originals: shot clips
      (``shots/{clip_id}_{key}.mov``, ProRes; the H.264 ``.mp4`` files of earlier renders match too), mezzanines (``mezz/``,
      the graded copies of the used source ranges, kept when they cover a range the newest storyboard reads, even if its shot
      is cached: a retrim is served from them), overlay tracks,
      ``picture_*`` (the concat list of join groups, and ``groups/group_*.mov``), decoded DNG stills, ``render/<project>/`` work files. Only when older than ``--older-than`` days
      and not used by the project's newest storyboard.
    * With ``--include-legacy``: files that only the v1 to v4 pipeline wrote and no current code reads.
    * Interrupted-render leftovers (``.part.mp4``, ``.video.mp4``, ``.audio.m4a``) older than ``--older-than`` days.
    * **Generated colour tables** in ``assets/luts`` (7 to 25 MB each, rebuilt on first use): lattices whose look fingerprint is not
      current, mood lattices no project names, input tables of an older working space or size, shapers and C6 tone tables of an older working
      space, tables the pre-C9 pipeline wrote, and shapers or tone tables no current shot of the newest storyboards names (older than
      ``--older-than`` days, and only when every shot's correction could be resolved). The current plain lattice and the moods
      the projects of this checkout name are kept.

What is never offered
    Analysis caches (dedupe, framing, focus, people, tags, pose, highlights, motion_kind, transcripts, scan manifest,
    maps), voice and music caches (voiceover, music, music_a7, ambience), anything unclassified, and everything under
    ``projects/`` (the review folder with its ``history/`` and ``backups/``, ``edit.sqlite``, ``story.yaml``). The
    review folder is only reported.
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, NamedTuple, Optional, Set

from src.core import safety

DEFAULT_KEEP = 3
DEFAULT_OLDER_THAN_DAYS = 14

# categories, in the order a report shows them
CATEGORIES = ("master", "partial", "clip_cache", "mezz_cache", "overlay_cache", "map_cache", "picture_cache", "group_cache", "decoded_stills", "render_work",
              "lut_cache", "legacy_cache")

_VERSION = re.compile(r"_v\d+(?:\.\d+)*")
_CLIP_FILE = re.compile(r"^(?P<clip>clip_.+)_(?P<key>[0-9a-f]{16})\.(?:mp4|mov)$")
_CONV_FILE = re.compile(r"^conv_[0-9a-f]{16}\.png$")
# generated colour tables (assets/luts), by the names ``render.color`` and ``render.correction`` give them
_LUT_GRADE = re.compile(r"^grade_.+_(?P<lfp>[0-9a-f]{12})(?:_m(?P<mfp>[0-9a-f]{12}))?\.cube$")
_LUT_INPUT = re.compile(r"^in_(?:hlg_bt2020|sdr_bt709)_n(?P<n>\d+)_(?P<wfp>[0-9a-f]{12})\.cube$")
_LUT_SCENE = re.compile(r"^(?:hlg_to_scene_n\d+|scene_to_hlg_n\d+)_(?P<hfp>[0-9a-f]{12})\.cube$")       # the HDR finishing's 1D tables (O2)
_MASK_FILE = re.compile(r"^vignette_\d+x\d+_(?P<hfp>[0-9a-f]{12})\.png$")                            # the HDR finishing's vignette masks, cache/finishing
_PICTURE_LIST = re.compile(r"^picture_(?:(?P<out>[a-z0-9]+)_)?[0-9a-f]{16}\.")                         # the output is in the name, none means the SDR master
_LUT_GFX = re.compile(r"^gfx_sdr709_to_hlg2020_n(?P<n>\d+)_(?P<hfp>[0-9a-f]{12})\.cube$")      # the HDR output's graphics table (O2)
_LUT_SHAPER = re.compile(r"^(?:work_(?P<wfp>[0-9a-f]{12})_(?P<cfp>[0-9a-f]{12})|tone_(?P<twfp>[0-9a-f]{12})_.+_(?P<tfp>[0-9a-f]{12}))\.cube$")   # a shot's gain shaper, or (C6) its tone table
_LUT_OLDER = re.compile(r"^(?:hlg_bt2020_to_709_atlantic|srgb_atlantic)_[0-9a-f]{12}(?:_m[0-9a-f]{12})?\.cube$"
                        r"|^in_(?:hlg_bt2020|sdr_bt709)_[0-9a-f]{12}\.cube$|^work_[0-9a-f]{12}\.cube$|^(?:hlg|srgb)_[0-9a-f]{12}\.cube$")
_PARTIAL_SUFFIXES = (".part.mp4", ".part.mov", ".video.mp4", ".audio.m4a", ".trim.wav", ".tmp.mp4", ".tmp.m4a")
_NEVER_TOUCH_SUFFIXES = {".json", ".yaml", ".yml", ".sqlite", ".md"}

# top-level cache entries and what they are. Anything not listed is "other" and is never offered.
_ANALYSIS = {"dedupe", "framing", "focus", "people", "tags", "pose", "highlights", "motion_kind", "transcripts", "editorial",
             "maps", "proxies", "correction", "scan_manifest.json", "wiktionary_ipa.json"}
_VOICE_MUSIC = {"voiceover", "music", "music_a7", "ambience"}
_LEGACY = re.compile(r"^(clip_clip_.*\.mp4|conv_clip_.*\.png|visual_track\.mp4|narration_track\.wav|audio_chap_\d+\.wav|concat_.*\.txt)$")


class Candidate(NamedTuple):
    path: Path
    bytes: int
    reason: str
    category: str


@dataclass
class References:
    """What the current work still uses. Built by :func:`gather_references`; tests build it by hand."""
    master_stems: Set[str] = field(default_factory=set)        # output stems that a review-page run points at
    clip_files: Set[str] = field(default_factory=set)          # exact shots/ file names the newest storyboards use
    clip_ids_unresolved: Set[str] = field(default_factory=set)  # clip ids whose key could not be computed: keep all of their files
    clip_ids_used: Set[str] = field(default_factory=set)       # every clip id of the newest storyboards (the newest cached file of each is kept)
    mezz_needs: Dict[str, List[tuple]] = field(default_factory=dict)  # mezzanine family -> (start_ms, end_ms) ranges the newest storyboards read
    mezz_unresolved: bool = False                              # a video shot's mezzanine family could not be computed: no mezzanine is offered
    conv_files: Set[str] = field(default_factory=set)          # conv_<hash>.png names the newest storyboards use
    audio_clip_files: Set[str] = field(default_factory=set)    # render/<project>/clips/*.wav names the newest storyboards use
    storyboards: Dict[str, str] = field(default_factory=dict)  # project id -> newest storyboard file name
    map_files: Set[str] = field(default_factory=set)           # maphdr_* intermediates (shots/) the newest storyboards use (HDR outputs, O2)
    maps_unresolved: bool = False                              # a chapter's map clip could not be named: no maphdr_* is offered
    lut_looks: Set[str] = field(default_factory=set)           # look names the projects of this checkout use (the default look always counts)
    lut_moods: Set[str] = field(default_factory=set)           # fingerprints of the chapter moods the projects name
    shaper_files: Set[str] = field(default_factory=set)        # shaper file names the newest storyboards' corrections use
    lut_moods_unknown: bool = False                            # some project's manifest could not be read: its moods are unknown, so no mood lattice is offered
    shapers_unresolved: bool = False                           # some shot's correction could not be resolved: no shaper is dropped for being unused
    has_storyboard: bool = False                               # False: no storyboard found, so no render intermediate is offered
    blocked_reason: str = ""                                   # set when a newest storyboard cannot be read: no intermediate is offered


# ------------------------------------------------------------------------------------------------ helpers

def lineage_of(stem: str) -> str:
    """``sample_trip_directors_cut_v6`` -> ``sample_trip_directors_cut`` (the ``_vN`` token removed, anything after it kept)."""
    return _VERSION.sub("", stem, count=1)


def project_of(stem: str, project_ids: Iterable[str]) -> str:
    best = ""
    for pid in project_ids:
        if (stem == pid or stem.startswith(pid + "_")) and len(pid) > len(best):
            best = pid
    return best or "(no project)"


def _files(d: Path) -> List[Path]:
    if not d.is_dir():
        return []
    out: List[Path] = []
    for e in os.scandir(d):
        try:
            if e.is_file(follow_symlinks=False):
                out.append(Path(e.path))
        except OSError:
            continue
    return sorted(out)


def _stat(p: Path):
    try:
        return p.lstat()
    except OSError:
        return None


def dir_bytes(d: Path) -> int:
    total = 0
    if not d.exists():
        return 0
    for root, _dirs, files in os.walk(d):
        for n in files:
            st = _stat(Path(root) / n)
            if st is not None:
                total += st.st_size
    return total


def human(n: float) -> str:
    """Sizes the way ``du -h`` shows them (powers of 1024)."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} TB"


# ------------------------------------------------------------------------------------------------ planning

def plan_cleanup(outputs_dir: Path, cache_dir: Path, refs: References, keep: int = DEFAULT_KEEP,
                 older_than_days: float = DEFAULT_OLDER_THAN_DAYS, include_legacy: bool = False,
                 project_ids: Iterable[str] = (), now: Optional[float] = None,
                 notes: Optional[List[str]] = None, lut_dir: Optional[Path] = None) -> List[Candidate]:
    """What could be removed, with its size and the reason. Reads the file system, changes nothing."""
    outputs_dir, cache_dir = Path(outputs_dir), Path(cache_dir)
    now = time.time() if now is None else now
    cutoff = now - float(older_than_days) * 86400.0
    say = (lambda m: notes.append(m)) if notes is not None else (lambda m: None)
    out: List[Candidate] = []

    def old_enough(st) -> bool:
        return st.st_mtime <= cutoff

    def add(p: Path, st, reason: str, category: str) -> None:
        out.append(Candidate(p, st.st_size, reason, category))

    # ---- masters and interrupted-render leftovers in outputs
    masters: Dict[tuple, List[tuple]] = {}
    for f in _files(outputs_dir):
        st = _stat(f)
        if st is None:
            continue
        if f.name.endswith(_PARTIAL_SUFFIXES):
            if old_enough(st):
                add(f, st, f"leftover of an interrupted render, older than {older_than_days:g} days", "partial")
            continue
        if f.suffix.lower() != ".mp4":
            continue
        masters.setdefault((project_of(f.stem, project_ids), lineage_of(f.stem)), []).append((st.st_mtime, f.name, f, st))
    for (proj, lineage), items in sorted(masters.items()):
        items.sort(key=lambda t: (t[0], t[1]), reverse=True)
        for rank, (_m, _n, f, st) in enumerate(items, 1):
            if rank <= keep:
                continue
            if f.stem in refs.master_stems:
                continue   # a review-page run still points at it
            add(f, st, f"master {rank} of {len(items)} in {proj}/{lineage} (newest {keep} kept, no review run uses it)", "master")

    # ---- render intermediates in the cache
    if refs.blocked_reason:
        say(refs.blocked_reason + ": no render intermediate is offered")
    elif not refs.has_storyboard:
        say("no storyboard found in data/outputs: no render intermediate is offered (nothing says what the newest cut needs)")
    else:
        # shots/: clip files, then the overlay tracks
        shots = cache_dir / "shots"
        titles_newest: Optional[Path] = None
        title_files = [f for f in _files(shots) if f.name.startswith("titles_") and f.suffix == ".mov"]
        if title_files:
            titles_newest = max(title_files, key=lambda f: (_stat(f).st_mtime if _stat(f) else 0, f.name))
        # A clip of the newest storyboard whose current-code key is not in the cache (the framing solver or the look changed
        # since the last render) keeps its newest cached file: that is what the last render used.
        by_clip: Dict[str, List[Path]] = {}
        for f in _files(shots):
            m0 = _CLIP_FILE.match(f.name)
            if m0 and m0.group("clip") in refs.clip_ids_used and _stat(f) is not None:
                by_clip.setdefault(m0.group("clip"), []).append(f)
        last_render: Set[Path] = set()
        for files in by_clip.values():
            if not any(f.name in refs.clip_files for f in files):
                last_render.add(max(files, key=lambda f: (_stat(f).st_mtime, f.name)))
        for f in _files(shots):
            st = _stat(f)
            if st is None or not old_enough(st):
                continue
            n = f.name
            m = _CLIP_FILE.match(n)
            if n.endswith((".part.mp4", ".part.mov")) and n.startswith("clip_"):
                add(f, st, f"unfinished clip render, older than {older_than_days:g} days", "partial")
            elif m:
                if n in refs.clip_files or m.group("clip") in refs.clip_ids_unresolved:
                    continue
                if f in last_render:
                    continue   # the newest file of a clip whose current key is not cached yet
                add(f, st, f"shot clip not used by the newest storyboard, older than {older_than_days:g} days; rebuilt from the original", "clip_cache")
            elif n.startswith("maphdr_") and f.suffix == ".mov":
                if n.endswith(".part.mov"):
                    add(f, st, f"unfinished HDR map clip, older than {older_than_days:g} days", "partial")
                elif n not in refs.map_files and not refs.maps_unresolved:
                    add(f, st, f"HDR map clip the newest storyboard does not use, older than {older_than_days:g} days; made again from the map clip", "map_cache")
            elif n.startswith(("titles_", "gap_", "ltclip_")) and f.suffix in (".mov", ".txt"):
                if titles_newest is not None and n in (titles_newest.name, titles_newest.with_suffix(".txt").name):
                    continue   # the newest lower-third track stays
                add(f, st, f"overlay track part, older than {older_than_days:g} days; rebuilt on the next render", "overlay_cache")
        # mezz/: graded copies of the used source ranges. A file stays when it is the one a range of the newest storyboards is
        # served from (the same choice the renderer makes), so a retrim inside it never decodes the 4K source again.
        mezz_dir = cache_dir / "mezz"
        if refs.mezz_unresolved:
            say("a video shot of the newest storyboard could not be resolved to a mezzanine: no mezzanine is offered")
        elif mezz_dir.is_dir():
            from src.render import mezzanine

            needed: Set[Path] = set()
            for family, needs in refs.mezz_needs.items():
                files = mezzanine.list_files(mezz_dir, family)
                for need in needs:
                    f = mezzanine.find_covering(files, need)
                    if f is not None:
                        needed.add(f.path)
            for f in _files(mezz_dir):
                st = _stat(f)
                if st is None or not old_enough(st):
                    continue
                if f.name.endswith(".part.mov"):
                    add(f, st, f"unfinished mezzanine render, older than {older_than_days:g} days", "partial")
                elif mezzanine.parse_name(f.name) is not None and f not in needed:
                    add(f, st, f"mezzanine no shot of the newest storyboard is cut from, older than {older_than_days:g} days; "
                               f"rebuilt from the original (one decode and grade of the range)", "mezz_cache")
        # picture_*: the joined picture timeline; the newest one stays. It is a concat list of join groups (.concat.txt) since
        # the incremental join, a ProRes file (.mov) before that and an H.264 file (.mp4) before that.
        pics = [f for f in _files(cache_dir) if f.name.startswith("picture_") and f.suffix in (".mp4", ".mov", ".txt")
                and not f.name.endswith((".part.mp4", ".part.mov"))]
        # the newest list of EACH output stays (a film with an HDR master has two): the output is in the list's name, none is the SDR master
        def output_of(f: Path) -> str:
            m = _PICTURE_LIST.match(f.name)
            return (m.group("out") if m else None) or "sdr709"

        newest_pics: Dict[str, Path] = {}
        for f in pics:
            o = output_of(f)
            if o not in newest_pics or (_stat(f).st_mtime if _stat(f) else 0, f.name) > (_stat(newest_pics[o]).st_mtime if _stat(newest_pics[o]) else 0, newest_pics[o].name):
                newest_pics[o] = f
        keep_pics = set(newest_pics.values())
        for f in pics:
            st = _stat(f)
            if st is None or f in keep_pics or not old_enough(st):
                continue
            add(f, st, f"picture timeline cache, not the newest of its output, older than {older_than_days:g} days; rebuilt on the next render", "picture_cache")
        # groups/group_<hash>.mov: the cached join groups. The ones the newest picture list of any output names stay.
        keep_groups: Set[str] = set()
        for newest_pic in keep_pics:
            if newest_pic.suffix == ".txt":
                keep_groups |= set(re.findall(r"^file '.*/(group_[0-9a-f]+\.mov)'$", newest_pic.read_text(errors="replace"), re.M))
        for f in _files(cache_dir / "groups"):
            st = _stat(f)
            if st is None or not old_enough(st):
                continue
            if f.name.endswith(".part.mov"):
                add(f, st, f"unfinished join group render, older than {older_than_days:g} days", "partial")
            elif f.name.startswith("group_") and f.suffix == ".mov" and f.name not in keep_groups:
                add(f, st, f"join group not in the newest picture, older than {older_than_days:g} days; rebuilt from the shots", "group_cache")
        # finishing/vignette_<w>x<h>_<fp>.png: the HDR finishing's masks, rebuilt on first use; stale when the HDR code moved
        from src.render import hdr
        for f in _files(cache_dir / "finishing"):
            st = _stat(f)
            if st is None:
                continue
            m = _MASK_FILE.match(f.name)
            if f.name.endswith(".part.png"):
                if old_enough(st):
                    add(f, st, f"unfinished vignette mask write, older than {older_than_days:g} days", "partial")
            elif m and m.group("hfp") != hdr.fingerprint() and old_enough(st):
                add(f, st, f"vignette mask of an older HDR output, older than {older_than_days:g} days; rebuilt on first use", "lut_cache")
        # conv_<hash>.png: DNG decoded by sips
        for f in _files(cache_dir):
            st = _stat(f)
            if st is None or not _CONV_FILE.match(f.name) or f.name in refs.conv_files or not old_enough(st):
                continue
            add(f, st, f"decoded DNG still not used by the newest storyboard, older than {older_than_days:g} days; sips rebuilds it", "decoded_stills")
        # render/<project>/: sound work files
        rdir = cache_dir / "render"
        if rdir.is_dir():
            for proj in sorted(p for p in rdir.iterdir() if p.is_dir()):
                for f in _files(proj) + _files(proj / "clips"):
                    st = _stat(f)
                    if st is None or not old_enough(st) or f.suffix.lower() in _NEVER_TOUCH_SUFFIXES:
                        continue
                    if f.parent.name == "clips" and f.name in refs.audio_clip_files:
                        continue
                    add(f, st, f"render work file, older than {older_than_days:g} days; the next render rebuilds it", "render_work")
    if lut_dir is not None:
        _plan_luts(Path(lut_dir), refs, cutoff, older_than_days, add, say)
    if include_legacy:
        for f in _files(cache_dir):
            st = _stat(f)
            if st is not None and _LEGACY.match(f.name) and old_enough(st):
                add(f, st, "written by the v1 to v4 pipeline only; no current code reads it (explicit --include-legacy)", "legacy_cache")
    out.sort(key=lambda c: (CATEGORIES.index(c.category), str(c.path)))
    return out


def _plan_luts(lut_dir: Path, refs: References, cutoff: float, older_than_days: float, add, say) -> None:
    """Stale generated colour tables in ``lut_dir`` (and ``shapers/``). Everything here is rebuilt on first use, so a table is offered as
    soon as no current code and no project of this checkout can ask for it; nothing unrecognised is ever offered."""
    from src.render import color, working

    wfp = working.fingerprint()
    looks = {color.DEFAULT_LOOK} | set(refs.lut_looks)
    look_fps = {color.output_fingerprint(l, o) for l in looks if l in color.LOOKS for o in working.OUTPUTS}   # one lattice per look and output (O2)
    for f in _files(lut_dir):
        st = _stat(f)
        if st is None:
            continue
        n = f.name
        if n.endswith(".part"):
            if st.st_mtime <= cutoff:
                add(f, st, f"unfinished table write, older than {older_than_days:g} days", "partial")
            continue
        g, i, gfx, scene = _LUT_GRADE.match(n), _LUT_INPUT.match(n), _LUT_GFX.match(n), _LUT_SCENE.match(n)
        if scene:
            from src.render import hdr
            if scene.group("hfp") != hdr.fingerprint():
                add(f, st, "finishing table of an older HDR output; rebuilt on first use", "lut_cache")
        elif gfx:
            from src.render import hdr
            if gfx.group("hfp") != hdr.fingerprint() or int(gfx.group("n")) != hdr.GFX_LUT_SIZE:
                add(f, st, "graphics table of an older HDR output; rebuilt on first use", "lut_cache")
        elif g:
            if g.group("lfp") not in look_fps:
                add(f, st, "lattice of a look or working space that is not current; rebuilt on first use", "lut_cache")
            elif g.group("mfp") and g.group("mfp") not in refs.lut_moods and not refs.lut_moods_unknown:
                add(f, st, "mood lattice no chapter of any project here names; rebuilt on first use", "lut_cache")
        elif i:
            if i.group("wfp") != wfp or int(i.group("n")) != color.INPUT_LUT_SIZE:
                add(f, st, "input table of an older working space or size; rebuilt on first use", "lut_cache")
        elif _LUT_OLDER.match(n):
            add(f, st, "table written by the pipeline before the working space (C9); nothing reads it", "lut_cache")
    for f in _files(Path(lut_dir) / "shapers"):
        st = _stat(f)
        if st is None:
            continue
        n = f.name
        m = _LUT_SHAPER.match(n)
        if n.endswith(".part"):
            if st.st_mtime <= cutoff:
                add(f, st, f"unfinished shaper write, older than {older_than_days:g} days", "partial")
        elif m and (m.group("wfp") or m.group("twfp")) != wfp:
            add(f, st, "shaper or tone table of an older working space; rebuilt on first use", "lut_cache")
        elif _LUT_OLDER.match(n):
            add(f, st, "shaper written by the pipeline before the working space (C9); nothing reads it", "lut_cache")
        elif (m and refs.has_storyboard and not refs.shapers_unresolved and not refs.blocked_reason and n not in refs.shaper_files
              and st.st_mtime <= cutoff):
            add(f, st, f"shaper or tone table no shot of the newest storyboard names, older than {older_than_days:g} days; rebuilt on first use", "lut_cache")
    if refs.lut_moods_unknown:
        say("a project's manifest could not be read: no mood lattice is offered")
    if refs.shapers_unresolved and refs.has_storyboard:
        say("some shot's correction could not be resolved: no shaper is offered for being unused (older working spaces are still offered)")


def summarize(items: Iterable[Candidate]) -> Dict[str, tuple]:
    """category -> (files, bytes)."""
    s: Dict[str, tuple] = {}
    for c in items:
        n, b = s.get(c.category, (0, 0))
        s[c.category] = (n + 1, b + c.bytes)
    return s


# ------------------------------------------------------------------------------------------------ inventory and reports

class InventoryRow(NamedTuple):
    name: str
    bytes: int
    files: int
    kind: str      # 'regenerable' | 'analysis' | 'voice_music' | 'legacy' | 'other'
    action: str


def classify_cache_entry(name: str, is_dir: bool) -> str:
    if name in _ANALYSIS:
        return "analysis"
    if name in _VOICE_MUSIC:
        return "voice_music"
    if name in ("shots", "render", "groups", "mezz") and is_dir:
        return "regenerable"
    if re.match(r"^picture_[0-9a-f]+(?:\.concat\.txt|\.mp4|\.mov)$", name) or _CONV_FILE.match(name):
        return "regenerable"
    if _LEGACY.match(name):
        return "legacy"
    return "other"


_ACTIONS = {
    "regenerable": "offered when older than --older-than days and not used by the newest storyboard",
    "analysis": "never cleared (expensive to recompute)",
    "voice_music": "never cleared (voice and music take hours)",
    "legacy": "offered only with --include-legacy",
    "other": "never cleared (not recognised)",
}


def cache_inventory(cache_dir: Path) -> List[InventoryRow]:
    """Every top-level cache entry with its size, grouped (the many flat files are counted by kind)."""
    cache_dir = Path(cache_dir)
    rows: Dict[str, List[int]] = {}
    order: List[str] = []

    def bump(label: str, kind: str, nbytes: int, nfiles: int) -> None:
        key = f"{label}\x00{kind}"
        if key not in rows:
            rows[key] = [0, 0]
            order.append(key)
        rows[key][0] += nbytes
        rows[key][1] += nfiles

    if not cache_dir.is_dir():
        return []
    for e in sorted(os.scandir(cache_dir), key=lambda e: e.name):
        if e.name == ".gitkeep":
            continue
        is_dir = e.is_dir(follow_symlinks=False)
        kind = classify_cache_entry(e.name, is_dir)
        if is_dir:
            bump(e.name + "/", kind, dir_bytes(Path(e.path)), sum(len(f) for _r, _d, f in os.walk(e.path)))
        else:
            st = _stat(Path(e.path))
            label = ("picture_*" + Path(e.name).suffix if e.name.startswith("picture_") else "conv_<hash>.png" if _CONV_FILE.match(e.name)
                     else "conv_clip_*.png" if e.name.startswith("conv_clip_") else "clip_clip_*.mp4" if e.name.startswith("clip_clip_")
                     else "audio_chap_*.wav" if e.name.startswith("audio_chap_") else e.name)
            bump(label, kind, st.st_size if st else 0, 1)
    out = []
    for key in order:
        label, kind = key.split("\x00")
        out.append(InventoryRow(label, rows[key][0], rows[key][1], kind, _ACTIONS[kind]))
    return sorted(out, key=lambda r: -r.bytes)


def review_report(projects_dir: Path) -> Dict[str, Dict[str, int]]:
    """project -> {subfolder or '(files)': bytes} for every ``projects/*/review``. Report only: nothing here is ever offered."""
    res: Dict[str, Dict[str, int]] = {}
    projects_dir = Path(projects_dir)
    if not projects_dir.is_dir():
        return res
    for p in sorted(projects_dir.iterdir()):
        rv = p / "review"
        if not rv.is_dir():
            continue
        sizes: Dict[str, int] = {}
        for e in sorted(os.scandir(rv), key=lambda e: e.name):
            if e.is_dir(follow_symlinks=False):
                if e.name == "media":
                    for sub in sorted(os.scandir(e.path), key=lambda s: s.name):
                        sizes[f"media/{sub.name}"] = dir_bytes(Path(sub.path)) if sub.is_dir() else (_stat(Path(sub.path)).st_size if _stat(Path(sub.path)) else 0)
                else:
                    sizes[e.name + "/"] = dir_bytes(Path(e.path))
            else:
                st = _stat(Path(e.path))
                sizes["(files)"] = sizes.get("(files)", 0) + (st.st_size if st else 0)
        res[p.name] = sizes
    return res


# ------------------------------------------------------------------------------------------------ references

def _open_ro(path: Path) -> sqlite3.Connection:
    """Read-only, and without creating a -wal or -shm file beside a database that has none."""
    wal = Path(str(path) + "-wal")
    mode = "mode=ro" if wal.exists() else "immutable=1"
    return sqlite3.connect(f"file:{path}?{mode}", uri=True)


def review_run_stems(project_dir: Path) -> Set[str]:
    """Output stems the review database's runs point at (masters, render JSON, storyboards)."""
    db = Path(project_dir) / "edit.sqlite"
    if not db.exists():
        return set()
    stems: Set[str] = set()
    try:
        conn = _open_ro(db)
        try:
            for row in conn.execute("SELECT run_id, storyboard_path, render_path, output_path FROM runs"):
                for v in row:
                    if v:
                        n = Path(str(v)).name
                        for suf in (".storyboard.json", ".render.json", ".notes.json", ".mp4"):
                            if n.endswith(suf):
                                n = n[: -len(suf)]
                        stems.add(n)
        finally:
            conn.close()
    except sqlite3.Error:
        pass
    return stems


def gather_references(workspace_root: Path, outputs_dir: Path, say: Callable[[str], None] = lambda m: None) -> tuple:
    """(References, project ids). Reads the review databases, the newest storyboard of each project and the manifests."""
    from types import SimpleNamespace

    workspace_root, outputs_dir = Path(workspace_root), Path(outputs_dir)
    projects_dir = workspace_root / "projects"
    pdirs = [p for p in sorted(projects_dir.iterdir()) if (p / "story.yaml").exists()] if projects_dir.is_dir() else []
    ids = [p.name for p in pdirs]
    refs = References()
    for p in pdirs:
        refs.master_stems |= review_run_stems(p)
    for p in pdirs:
        try:
            from src.core.manifest import ProjectManifest
            from src.render import mood as _mood
            m = ProjectManifest.load(p)
            refs.lut_looks.add(m.look)
            refs.lut_moods |= {fp for fp in (_mood.fingerprint(x) for x in _mood.chapter_moods(m).values()) if fp}
        except Exception as e:  # noqa: BLE001  an unreadable manifest: its moods are unknown, so every mood table stays out of the offer
            say(f"{p.name}: manifest not read for its colour tables ({type(e).__name__}: {e})")
            refs.lut_moods_unknown = True     # the moods already collected stay; a mood lattice might be this project's
            refs.lut_looks.add("atlantic")
            refs.shapers_unresolved = True
    for p in pdirs:
        sbs = [f for f in _files(outputs_dir) if f.name.endswith(".storyboard.json") and project_of(f.name[:-len(".storyboard.json")], ids) == p.name]
        if not sbs:
            continue
        newest = max(sbs, key=lambda f: (_stat(f).st_mtime, f.name))
        refs.storyboards[p.name] = newest.name
        refs.has_storyboard = True
        try:
            _add_storyboard_refs(refs, newest, p, SimpleNamespace)
        except Exception as e:  # anything unreadable: keep what the storyboard might use, by clip id
            say(f"{p.name}: could not resolve the cache keys of {newest.name} ({type(e).__name__}: {e}); keeping every cached file of its clips")
            _keep_by_clip_id(refs, newest)
    return refs, ids


def _read_storyboard(path: Path):
    from src.core.models import NarrativeStoryboard
    return NarrativeStoryboard.model_validate_json(Path(path).read_text(encoding="utf-8"))


def _keep_by_clip_id(refs: References, storyboard: Path) -> None:
    from src.director.layout import all_clips
    try:
        sb = _read_storyboard(storyboard)
    except Exception:
        refs.blocked_reason = f"{storyboard.name} cannot be read"
        refs.shapers_unresolved = True    # an unreadable storyboard names unknown shapers
        return
    for c in all_clips(sb):
        refs.clip_ids_unresolved.add(c.clip_id)
        refs.clip_ids_used.add(c.clip_id)
        refs.audio_clip_files.add(f"{c.clip_id}_{c.source_in_sec:.2f}_{c.duration_sec:.2f}.wav")
    refs.mezz_unresolved = True   # without the clips' keys there is no way to say which mezzanine a shot reads
    refs.shapers_unresolved = True


def _grades_of(project_dir: Path) -> dict:
    """The shots' manual grades (assets.<id>.grade) of a project, by asset id; empty when none or unreadable."""
    try:
        from src.editorial.overrides import load_overrides
        from src.render.correction import Grade
        return {aid: Grade.model_validate(g) for aid, g in load_overrides(project_dir).grades().items()}
    except Exception:  # noqa: BLE001
        return {}


def _add_storyboard_refs(refs: References, storyboard: Path, project_dir: Path, ns) -> None:
    from src.core.manifest import ProjectManifest
    from src.core.models import MediaType
    from src.director.layout import all_clips
    from src.render import color, framing, intermediate, mood
    from src.render.assembler import VideoAssembler, _hash, _stat_key

    sb = _read_storyboard(storyboard)
    manifest = ProjectManifest.load(project_dir)
    probe = ns(manifest=manifest, width=sb.width, height=sb.height, fps=sb.fps, look=manifest.look,
               _look_fp=color.look_fingerprint(manifest.look), _frame_fp=framing.solver_fingerprint(),
               _clip_moods=mood.clip_moods(sb, manifest))   # chapter moods are part of a shot's key (C4)
    # a shot's correction (C1) is part of its key; read from the measurement cache only, never measured here. A shot whose
    # measurement is missing has an unknown key, so it is left unresolved and its cached files are kept.
    from src.core.config import CACHE_DIR
    from src.render import camera_match, correction
    corr, unmeasured, _match = camera_match.resolve_storyboard(
        sb, manifest, project_dir, correction.settings(manifest), _grades_of(project_dir), set(probe._clip_moods), manifest.look, CACHE_DIR,
        probe=None, load_still=None, measure=False)
    probe._clip_corrections = corr
    # the HDR masters the project asks for (O2) keep shots and mezzanines of their own: named from the same plan with the output's keys
    probes = [probe]
    for out_name in manifest.hdr_outputs():
        probes.append(ns(manifest=manifest, width=sb.width, height=sb.height, fps=sb.fps, look=manifest.look, output=out_name,
                         _look_fp=color.output_fingerprint(manifest.look, out_name), _frame_fp=probe._frame_fp, _clip_moods=probe._clip_moods,
                         _clip_corrections=corr))
    if unmeasured:
        refs.shapers_unresolved = True     # an unmeasured shot may name any shaper
    refs.shaper_files |= {correction.shaper_path(c).name for c in corr.values() if correction.has_table(c)}
    for out_name in manifest.hdr_outputs():       # the HDR intermediate of each chapter's map clip (O2)
        from src.render.assembler import hdr_map_name
        codec = intermediate.select(sb.height, out_name)
        for chap in sb.chapters:
            if chap.map_scene is None:
                continue
            if chap.map_scene.output_path:
                refs.map_files.add(hdr_map_name(Path(chap.map_scene.output_path), sb.width, sb.height, sb.fps, codec))
            else:
                refs.maps_unresolved = True
    refs.shaper_files |= {correction.tone_path(c).name for c in corr.values() if correction.has_tone(c)}     # C6: a clip's tone table sits beside the shapers
    for c in all_clips(sb):
        refs.clip_ids_used.add(c.clip_id)
        refs.audio_clip_files.add(f"{c.clip_id}_{c.source_in_sec:.2f}_{c.duration_sec:.2f}.wav")
        try:
            if c.clip_id in unmeasured:
                raise LookupError("correction not measured")
            for pr in probes:
                refs.clip_files.add(f"{c.clip_id}_{VideoAssembler.clip_key(pr, c)}{intermediate.SUFFIX}")
        except Exception:   # source missing or unreadable, or its correction unknown
            refs.clip_ids_unresolved.add(c.clip_id)
        if c.media_type == MediaType.VIDEO:
            try:
                if c.clip_id in unmeasured:
                    raise LookupError("correction not measured")   # its family includes the correction, so it cannot be named
                for pr in probes:
                    family, _size, need, _info = VideoAssembler.mezz_plan(pr, c)
                    refs.mezz_needs.setdefault(family, []).append(need)
            except Exception:   # source missing or unreadable: its mezzanine cannot be named, so none is offered
                refs.mezz_unresolved = True
        if c.media_type != MediaType.VIDEO and Path(c.source_path).suffix.lower() == ".dng":
            try:
                refs.conv_files.add(f"conv_{_hash(_stat_key(Path(c.source_path)))}.png")
            except Exception:
                pass


# ------------------------------------------------------------------------------------------------ apply

@dataclass
class ApplyResult:
    deleted: List[Path] = field(default_factory=list)
    freed: int = 0
    refused: List[tuple] = field(default_factory=list)   # (path, why)
    errors: List[tuple] = field(default_factory=list)


def check_deletable(path: Path, roots: Iterable[Path], workspace_root: Optional[Path] = None) -> Optional[str]:
    """None when ``path`` may be deleted, else why not. The last line of defence, independent of the plan."""
    p = Path(path)
    st = _stat(p)
    if st is None:
        return "does not exist"
    if p.is_symlink() or not p.is_file():
        return "not a regular file"
    rp = Path(os.path.realpath(p))
    if not any(rp.parent == Path(os.path.realpath(r)) or Path(os.path.realpath(r)) in rp.parents for r in roots):
        return "outside data/outputs, data/cache and the generated colour tables folder"
    if p.suffix.lower() in _NEVER_TOUCH_SUFFIXES:
        return "JSON, YAML, SQLite and notes files are never deleted"
    if workspace_root is not None and (Path(os.path.realpath(workspace_root)) / "projects") in rp.parents:
        return "inside projects/ (review folder, history, backups, database)"
    if safety.is_in_media(rp):
        return "inside the media folder"
    return None


def prune_lease_files():
    """Remove the empty lease files of the lean cache (``render.cachelease``), only when the job scheduler shows nothing running. Returns
    (files removed, reason none was)."""
    from src.render import cachelease
    return cachelease.prune()


def apply_plan(items: Iterable[Candidate], roots: Iterable[Path], workspace_root: Optional[Path] = None,
               say: Callable[[str], None] = lambda m: None) -> ApplyResult:
    res = ApplyResult()
    roots = list(roots)
    for c in items:
        why = check_deletable(c.path, roots, workspace_root)
        if why:
            res.refused.append((c.path, why))
            continue
        try:
            size = c.path.lstat().st_size
            c.path.unlink()
        except OSError as e:
            res.errors.append((c.path, str(e)))
            continue
        res.deleted.append(c.path)
        res.freed += size
    return res
