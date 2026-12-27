"""The lean cache and the disk budget: src/render/diskbudget.py and VideoAssembler's lean picture.

A tiny synthetic storyboard (stills and one real video clip at 320x180) is rendered in the real assembler. The checks: lean mode leaves
only the join groups behind and makes the same groups as full mode, a killed render resumes from its finished groups, the disk check
refuses before a single shot is rendered and says what to do, and the estimate has the numbers the docs state for the 450 s film.
"""
import shutil
import subprocess
from collections import namedtuple
from pathlib import Path

import pytest
from PIL import Image

from src.core.models import Chapter, MediaType, NarrativeStoryboard, TimelineClip
from src.render import assembler as A
from src.render import color, diskbudget as DB, framing, hdr, intermediate as I, joins as J, mezzanine
from src.render.assembler import VideoAssembler

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
SIZE = (320, 180)
GIB = 2 ** 30
Usage = namedtuple("Usage", "total used free")


@pytest.fixture(autouse=True)
def small_world(monkeypatch, small_luts):
    """Software ProRes (proxy), small colour tables in a temporary folder (``small_luts``), no photo analysis models."""
    monkeypatch.setenv("MOVIE_MAKER_INTERMEDIATE", "prores_ks")
    monkeypatch.setenv("MOVIE_MAKER_PRORES_PROFILE", "proxy")
    monkeypatch.delenv(DB.ENV_ALLOW_LOW, raising=False)
    I.select.cache_clear()
    monkeypatch.setattr(A.framing, "analyze", lambda p: framing.FocalInfo())
    yield
    I.select.cache_clear()


# ------------------------------------------------------------------ the arithmetic

def test_cache_mode_auto_is_lean_above_1440p_and_full_below():
    assert DB.resolve_mode("auto", 2160) == "lean" and DB.resolve_mode(None, 2160) == "lean"
    assert DB.resolve_mode("auto", 1080) == "full" and DB.resolve_mode("auto", 540) == "full"
    assert DB.resolve_mode("full", 2160) == "full" and DB.resolve_mode("LEAN", 1080) == "lean"
    with pytest.raises(ValueError, match="cache must be one of"):
        DB.resolve_mode("tiny", 1080)


def test_the_450_second_film_needs_about_180_gib_in_full_mode_at_standard_and_much_less_lean(monkeypatch):
    """The brief's numbers: three caches of 69 MB per second, per output, at 2160p; the lean design keeps only the groups, at the group profile."""
    monkeypatch.setenv("MOVIE_MAKER_PRORES_PROFILE", "standard")
    kw = dict(seconds=450.0, width=3840, height=2160)
    full = DB.budget(["sdr709", "hlg2020"], mode="full", **kw)
    per_output = 450 * 69e6 * (2 + DB.MEZZ_MARGIN) / GIB
    assert [n.kept for n in full.needs] == [pytest.approx(per_output)] * 2 and 85 < per_output < 95      # about 90 GiB an output, 180 for both
    assert full.peak > 170
    monkeypatch.delenv("MOVIE_MAKER_PRORES_PROFILE")
    I.select.cache_clear()
    lean = DB.budget(["sdr709", "hlg2020"], mode="lean", **kw)
    assert lean.steady < full.steady / 3, (lean.steady, full.steady)
    assert lean.peak < 60, lean.peak                                   # the figure the report states for the default 4K HDR render
    assert lean.needs[0].transient > 0 and full.needs[0].transient == 0


def test_the_second_output_runs_on_top_of_what_the_first_left():
    b = DB.budget(["sdr709", "hlg2020"], seconds=450.0, width=3840, height=2160, mode="lean")
    first, second = b.needs
    assert b.peak == pytest.approx(max(first.total, first.kept + first.master + second.total) + DB.RESERVE_GIB)


def test_a_resume_counts_only_the_picture_that_is_missing():
    whole = DB.budget(["sdr709", "hlg2020"], seconds=450.0, width=3840, height=2160, mode="lean")
    half = DB.budget(["sdr709", "hlg2020"], seconds=450.0, width=3840, height=2160, mode="lean", missing_seconds={"sdr709": 225.0, "hlg2020": 450.0})
    assert half.needs[0].kept == pytest.approx(whole.needs[0].kept / 2) and half.needs[1].kept == pytest.approx(whole.needs[1].kept)
    done = DB.budget(["hlg2020"], seconds=450.0, width=3840, height=2160, mode="lean", missing_seconds={"hlg2020": 0.0})
    assert done.needs[0].kept == 0 and done.needs[0].transient == 0 and done.needs[0].master > 0


def test_delivery_presets_add_to_the_master_they_read():
    plain = DB.budget(["sdr709", "hlg2020"], seconds=450.0, width=3840, height=2160, mode="lean")
    tv = DB.budget(["sdr709", "hlg2020"], seconds=450.0, width=3840, height=2160, mode="lean", presets=["tv-4k-hdr", "family-preview"])
    assert tv.needs[1].master > plain.needs[1].master + 1.5, "the TV file is a second HEVC file of the HDR master"
    assert 0 < tv.needs[0].master - plain.needs[0].master < 0.1, "the SDR master gains only the family preview, which is at most 30 MB"


def test_the_message_names_the_numbers_and_the_ways_out(monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "disk_usage", lambda p: Usage(0, 0, 20 * GIB))
    monkeypatch.setattr(DB, "reclaimable_gib", lambda: 41.0)
    b = DB.budget(["sdr709", "hlg2020"], seconds=450.0, width=3840, height=2160, mode="full")
    with pytest.raises(DB.DiskBudgetError) as e:
        DB.check(b, tmp_path / "cache")
    msg = str(e.value)
    for needle in ("3840x2160", "450 s", "cache full", "20 GiB free", "sdr709:", "hlg2020:", "`movie-maker clean`", "dry run finds 41.0 GiB", "--apply",
                   "cache: lean", "outputs: [sdr709]", "resolution: [1920, 1080]", "--allow-low-disk", "MOVIE_MAKER_ALLOW_LOW_DISK"):
        assert needle in msg, (needle, msg)
    lean = DB.budget(["sdr709", "hlg2020"], seconds=450.0, width=3840, height=2160, mode="lean")
    with pytest.raises(DB.DiskBudgetError) as e2:
        DB.check(lean, tmp_path / "cache")
    assert "`cache: lean` in story.yaml keeps only" not in str(e2.value), "already lean: not suggested again"


def test_check_passes_when_it_fits_and_only_warns_when_allowed(monkeypatch, tmp_path):
    b = DB.budget(["sdr709"], seconds=450.0, width=3840, height=2160, mode="lean")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: Usage(0, 0, int((b.peak + 1) * GIB)))
    assert DB.check(b, tmp_path) == pytest.approx(b.peak + 1)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: Usage(0, 0, 5 * GIB))
    said = []
    assert DB.check(b, tmp_path, allow_low_disk=True, say=said.append) == pytest.approx(5)
    assert said and said[0].startswith("WARNING (disk)")
    monkeypatch.setenv(DB.ENV_ALLOW_LOW, "1")
    assert DB.check(b, tmp_path) == pytest.approx(5), "the environment switch is the same as the flag"


def test_ensure_free_guards_a_window(monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "disk_usage", lambda p: Usage(0, 0, 10 * GIB))
    assert DB.ensure_free(tmp_path, 5.0, what="window 1") == pytest.approx(10)
    with pytest.raises(DB.DiskBudgetError, match="--resume"):
        DB.ensure_free(tmp_path, 9.0, what="window 2 of 5")


# ------------------------------------------------------------------ the assembler

def _video(path: Path, seconds: float = 6.0) -> Path:
    r = subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=s={SIZE[0]}x{SIZE[1]}:r=30",
                        "-t", str(seconds), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return path


def _storyboard(tmp_path: Path) -> NarrativeStoryboard:
    """Eight shots, hard cuts: six stills and two video shots, so three groups of three (the last merged) with one mezzanine source."""
    clips = []
    vid = _video(tmp_path / "v.mp4")
    for i in range(8):
        if i in (2, 6):
            clips.append(TimelineClip(clip_id=f"c{i}", asset_id=f"a{i}", source_path=str(vid), media_type=MediaType.VIDEO, duration_sec=1.5,
                                      source_in_sec=0.5 if i == 2 else 3.0, transition_in="cut"))
        else:
            src = tmp_path / f"s{i}.jpg"
            Image.new("RGB", (640, 360), (40 + 25 * i, 90, 200 - 20 * i)).save(src)
            clips.append(TimelineClip(clip_id=f"c{i}", asset_id=f"a{i}", source_path=str(src), media_type=MediaType.PHOTO, duration_sec=1.0,
                                      motion_effect="static", transition_in="cut"))
    return NarrativeStoryboard(title="t", theme="x", user_prompt="", width=SIZE[0], height=SIZE[1],
                               chapters=[Chapter(chapter_id="ch1", title="One", location_name="x", clips=clips)])


def _asm(tmp_path, cache="cache", **kw):
    return VideoAssembler(tmp_path / cache, tmp_path / "out", width=SIZE[0], height=SIZE[1], jobs=2, **kw)


def _files(d: Path, pattern: str):
    return sorted(p.name for p in Path(d).glob(pattern)) if Path(d).is_dir() else []


@needs_ffmpeg
def test_a_lean_render_leaves_only_the_groups_and_makes_the_groups_a_full_render_makes(tmp_path, monkeypatch):
    monkeypatch.setattr(DB, "WINDOW_SEC", 1.0)       # one group per window, so the cleaning between windows is exercised
    sb = _storyboard(tmp_path)
    lean = _asm(tmp_path, "lean", cache_mode="lean")
    assert lean.lean and lean.cache_mode == "lean" and not _asm(tmp_path, "x").lean
    freed, real_prune, made = [], VideoAssembler._prune_mezzanines, []
    monkeypatch.setattr(VideoAssembler, "_prune_mezzanines", lambda self, done, rest: (freed.append(real_prune(self, done, rest)), freed[-1])[1])
    real_mezz = VideoAssembler._render_mezzanine
    monkeypatch.setattr(VideoAssembler, "_render_mezzanine", lambda self, *a, **k: (made.append(1), real_mezz(self, *a, **k))[1])
    pic, starts, total = lean.render_picture(sb, fade_out=0.0)
    assert made and sum(freed) > 0, "the video shots were cut from mezzanines, and the mezzanines were removed after their windows"
    groups = J.read_members(pic)
    assert len(groups) >= 2 and all(g.exists() for g in groups)
    assert _files(lean.clip_dir, "c*_*.mov") == [], "the shots of finished windows are removed"
    assert not list(lean.mezz_dir.glob("mezz_*")) if lean.mezz_dir.is_dir() else True, "so are the mezzanines nothing reads any more"

    full = _asm(tmp_path, "full", cache_mode="full")
    fpic, fstarts, ftotal = full.render_picture(sb, fade_out=0.0)
    assert ftotal == pytest.approx(total) and starts == fstarts
    assert _files(full.clip_dir, "c*_*.mov"), "full mode keeps the shots"
    assert [g.name for g in J.read_members(fpic)] == [g.name for g in groups], "same keys, same files"
    from src.render.transitions import probe_frames
    assert probe_frames(Path(groups[0])) == probe_frames(Path(J.read_members(fpic)[0]))


@needs_ffmpeg
def test_a_killed_lean_render_resumes_from_its_finished_groups(tmp_path, monkeypatch):
    monkeypatch.setattr(DB, "WINDOW_SEC", 1.0)
    sb = _storyboard(tmp_path)
    asm = _asm(tmp_path, cache_mode="lean")
    real_groups, calls = J.render_groups, {"n": 0}

    def dying(win, *a, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt("killed in the second window")
        return real_groups(win, *a, **kw)

    monkeypatch.setattr(J, "render_groups", dying)
    with pytest.raises(KeyboardInterrupt):
        asm.render_picture(sb, fade_out=0.0)
    done = _files(asm.cache_dir / "groups", "group_*.mov")
    assert len(done) == 1, "the first window's group is on disk"
    shots_left = _files(asm.clip_dir, "c*_*.mov")
    assert shots_left, "the second window's shots are still there for the resume"

    monkeypatch.setattr(J, "render_groups", real_groups)
    rendered = []
    real_clip = VideoAssembler.render_clip
    monkeypatch.setattr(VideoAssembler, "render_clip", lambda self, c: (rendered.append(c.clip_id), real_clip(self, c))[1])
    pic, _s, _t = asm.render_picture(sb, fade_out=0.0)
    assert len(J.read_members(pic)) >= 2 and all(g.exists() for g in J.read_members(pic))
    first_group_clips = {"c0", "c1", "c2"}
    assert not (set(rendered) & first_group_clips), f"the finished group's shots were not rendered again: {rendered}"


@needs_ffmpeg
def test_the_disk_check_refuses_before_a_single_shot_is_rendered(tmp_path, monkeypatch):
    sb = _storyboard(tmp_path)
    said = []
    guard = DB.Guard(seconds=450.0, later=["hlg2020"], presets=["family-preview"], say=said.append)
    asm = _asm(tmp_path, cache_mode="full", disk_guard=guard)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: Usage(0, 0, 1 * GIB))
    rendered = []
    monkeypatch.setattr(VideoAssembler, "render_clip", lambda self, c: rendered.append(c.clip_id))
    with pytest.raises(DB.DiskBudgetError) as e:
        asm.render_picture(sb, fade_out=0.0)
    assert "`movie-maker clean`" in str(e.value) and "1 GiB free" in str(e.value)
    assert rendered == [] and _files(asm.clip_dir, "c*_*.mov") == [] and not (asm.cache_dir / "groups").exists(), "nothing was rendered"


@needs_ffmpeg
def test_the_disk_check_lets_a_render_through_that_fits_and_counts_only_what_is_missing(tmp_path, monkeypatch):
    sb = _storyboard(tmp_path)
    guard = DB.Guard(seconds=12.0, say=lambda m: None)
    asm = _asm(tmp_path, cache_mode="full", disk_guard=guard)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: Usage(0, 0, 50 * GIB))
    pic, _s, _t = asm.render_picture(sb, fade_out=0.0)
    assert all(g.exists() for g in J.read_members(pic))
    # the groups are all there now: a second pass needs nothing, so even a full disk does not refuse it
    monkeypatch.setattr(shutil, "disk_usage", lambda p: Usage(0, 0, 0))
    pic2, _s, _t = asm.render_picture(sb, fade_out=0.0)
    assert pic2 == pic


@needs_ffmpeg
def test_the_lean_window_guard_stops_with_the_resume_hint(tmp_path, monkeypatch):
    monkeypatch.setattr(DB, "WINDOW_SEC", 1.0)
    sb = _storyboard(tmp_path)
    asm = _asm(tmp_path, cache_mode="lean", disk_guard=DB.Guard(seconds=12.0, allow_low_disk=False))
    calls = {"n": 0}

    def usage(p):
        calls["n"] += 1
        # plenty for the whole-film check (first call), a full disk by the first window's guard
        return Usage(0, 0, 100 * GIB if calls["n"] == 1 else 0)

    monkeypatch.setattr(shutil, "disk_usage", usage)
    with pytest.raises(DB.DiskBudgetError, match="--resume"):
        asm.render_picture(sb, fade_out=0.0)


# ------------------------------------------------------------------ the profile of the groups

def test_the_group_profile_is_the_shot_profile_at_1080p_so_no_sdr_key_moves_and_lighter_at_4k(monkeypatch):
    monkeypatch.delenv("MOVIE_MAKER_PRORES_PROFILE", raising=False)
    monkeypatch.delenv(I.ENV_GROUP_PROFILE, raising=False)
    I.select.cache_clear()
    for h in (540, 1080, 1440):
        assert I.select(h, role="group").id == I.select(h).id and I.select(h, "hlg2020", role="group").id == I.select(h, "hlg2020").id
    assert I.select(2160).profile == "standard" and I.select(2160, role="group").profile == I.DEFAULT_PROFILE_GROUP_LARGE == "lt"
    assert I.select(2160, role="group").id != I.select(2160).id, "a 4K group key is its own"
    monkeypatch.setenv(I.ENV_GROUP_PROFILE, "standard")
    assert I.select(2160, role="group").profile == "standard" and I.select(2160).profile == "standard"
    with pytest.raises(ValueError, match="role"):
        I.select(2160, role="mezzanine")
    assert color.output_fingerprint(color.DEFAULT_LOOK, "sdr709") == color.look_fingerprint(color.DEFAULT_LOOK)


# ------------------------------------------------------------------ a lean render deletes only what it made, and only what nobody reads (M1)

def _clips_of(sb):
    return {c.clip_id: c for ch in sb.chapters for c in ch.clips}


@needs_ffmpeg
def test_a_shot_that_was_in_the_cache_before_survives_a_lean_render(tmp_path, monkeypatch):
    monkeypatch.setattr(DB, "WINDOW_SEC", 1.0)
    monkeypatch.setenv("MOVIE_MAKER_LOCK_DIR", str(tmp_path / "locks"))
    sb = _storyboard(tmp_path)
    clips = _clips_of(sb)
    first = _asm(tmp_path, cache_mode="full")          # another plan or project made these shots earlier
    keep = [first.render_clip(clips["c0"]), first.render_clip(clips["c3"])]
    mine = _asm(tmp_path, cache_mode="lean")
    pic, _s, _t = mine.render_picture(sb, fade_out=0.0)
    assert all(p.exists() for p in keep), "files this render did not write are not its to delete"
    assert all(g.exists() for g in J.read_members(pic))
    left = _files(mine.clip_dir, "c*_*.mov")
    assert sorted(p.name for p in keep) == left, f"only the pre-existing shots are left: {left}"


@needs_ffmpeg
def test_a_mezzanine_family_another_process_reads_is_not_removed(tmp_path, monkeypatch):
    import os
    import sys

    from src.render import cachelease

    monkeypatch.setattr(DB, "WINDOW_SEC", 1.0)
    monkeypatch.setenv("MOVIE_MAKER_LOCK_DIR", str(tmp_path / "locks"))
    sb = _storyboard(tmp_path)
    clip = _clips_of(sb)["c2"]
    asm = _asm(tmp_path, cache_mode="lean")
    asm.bind_moods(sb)
    asm.bind_corrections(sb, only={"c2"})
    family = asm.mezz_plan(clip)[0]
    # a second process holds the family's lease (it is cutting shots from it); it lets go when its stdin closes
    code = "import sys\nfrom src.render import cachelease as c\nwith c.read('mezz', sys.argv[1]):\n    print('held', flush=True)\n    sys.stdin.read()\n"
    holder = subprocess.Popen([sys.executable, "-c", code, family], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                              cwd=str(Path(__file__).resolve().parents[1]), env={**os.environ})
    try:
        assert holder.stdout.readline().strip() == "held"
        assert cachelease.held("mezz", family)
        pic, _s, _t = asm.render_picture(sb, fade_out=0.0)
        assert all(g.exists() for g in J.read_members(pic))
        assert mezzanine.list_files(asm.mezz_dir, family), "the family another process reads still has its file"
    finally:
        holder.stdin.close()
        holder.wait(timeout=30)
    # once the reader has gone, a lean render that makes the same mezzanines removes them
    assert not cachelease.held("mezz", family)
    asm2 = _asm(tmp_path, "cache2", cache_mode="lean")
    asm2.render_picture(sb, fade_out=0.0)
    assert not mezzanine.list_files(asm2.mezz_dir, asm2.mezz_plan(clip)[0])


@needs_ffmpeg
def test_a_shot_that_vanished_is_rendered_again_instead_of_failing_the_group(tmp_path, monkeypatch):
    monkeypatch.setattr(DB, "WINDOW_SEC", 100.0)
    monkeypatch.setenv("MOVIE_MAKER_LOCK_DIR", str(tmp_path / "locks"))
    sb = _storyboard(tmp_path)
    asm = _asm(tmp_path, cache_mode="lean")
    real_groups, state = J.render_groups, {"n": 0, "removed": None}
    rendered = []
    real_clip = VideoAssembler.render_clip
    monkeypatch.setattr(VideoAssembler, "render_clip", lambda self, c: (rendered.append(c.clip_id), real_clip(self, c))[1])

    def vanishing(groups, *a, **kw):
        state["n"] += 1
        if state["n"] == 1:      # another process (a `clean`, another render) removes a shot after this one made it
            victim = Path(groups[0].segments[1].path)
            victim.unlink()
            state["removed"] = victim.name
        return real_groups(groups, *a, **kw)

    monkeypatch.setattr(J, "render_groups", vanishing)
    pic, _s, _t = asm.render_picture(sb, fade_out=0.0)
    assert state["removed"] and all(g.exists() for g in J.read_members(pic)), "the group was made"
    assert rendered.count(state["removed"].split("_")[0]) == 2, f"the vanished shot was rendered a second time: {rendered}"


@needs_ffmpeg
def test_the_delete_guard_refuses_what_it_did_not_write_or_what_is_not_an_intermediate(tmp_path, monkeypatch):
    monkeypatch.setenv("MOVIE_MAKER_LOCK_DIR", str(tmp_path / "locks"))
    asm = _asm(tmp_path, cache_mode="lean")
    asm.clip_dir.mkdir(parents=True, exist_ok=True)
    mine, other, outside = asm.clip_dir / "a.mov", asm.clip_dir / "b.mov", tmp_path / "elsewhere.mov"
    for p in (mine, other, outside):
        p.write_bytes(b"x" * 2000)
    asm._note_written(mine)
    asm._note_written(outside)
    link = asm.clip_dir / "link.mov"
    link.symlink_to(other)
    asm._note_written(link)
    json_file = asm.clip_dir / "meta.json"
    json_file.write_bytes(b"{}")
    asm._note_written(json_file)
    assert asm._may_delete(mine, "shot", "a.mov")
    assert not asm._may_delete(other, "shot", "b.mov"), "not written by this assembler"
    assert not asm._may_delete(outside, "shot", "e.mov"), "outside the cache folder"
    assert not asm._may_delete(link, "shot", "link.mov"), "a symbolic link"
    assert not asm._may_delete(json_file, "shot", "meta.json"), "not an intermediate"


# ------------------------------------------------------------------ the estimate counts what is missing (L1)

def test_the_rates_are_the_measured_ones():
    kw = dict(seconds=450.0, width=3840, height=2160, mode="lean")
    assert DB.MASTER_MBPS_2160["hlg2020"] == 39.0 and 36.0 <= DB.DELIVERY_MBPS_2160["tv-4k-hdr"] <= 40.0
    hdr_only = DB.budget(["hlg2020"], **kw).needs[0].master
    assert hdr_only == pytest.approx(450 * 2 * 39.0 / 8 * 1e6 / GIB)           # video-only file and the mux exist together


def test_the_groups_a_later_output_already_has_are_not_counted_again(tmp_path):
    kw = dict(seconds=450.0, width=3840, height=2160, mode="lean")
    whole = DB.budget(["sdr709", "hlg2020"], **kw)
    reuse = DB.budget(["sdr709", "hlg2020"], existing_groups_gib={"hlg2020": 3.0}, **kw)
    assert reuse.needs[1].kept == pytest.approx(whole.needs[1].kept - 3.0) and reuse.needs[0].kept == whole.needs[0].kept
    assert DB.budget(["hlg2020"], existing_groups_gib={"hlg2020": 1e6}, **kw).needs[0].kept == 0.0


@needs_ffmpeg
def test_existing_groups_come_from_the_newest_picture_list_when_they_are_of_this_size_and_profile(tmp_path):
    cache = tmp_path / "cache"
    groups = cache / "groups"
    groups.mkdir(parents=True)
    codec = I.select(180, "hlg2020", role="group")
    g = groups / "group_0123456789abcdef.mov"
    r = subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=s={SIZE[0]}x{SIZE[1]}:r=30,{codec.format_filter()}",
                        "-t", "1", *codec.encode_args(), str(g)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    J.write_concat_list([g], cache / "picture_hlg2020_0123456789abcdef.concat.txt")
    J.write_concat_list([g], cache / "picture_fedcba9876543210.concat.txt")
    prof = codec.profile
    assert DB.existing_group_gib(cache, "hlg2020", *SIZE, prof) == pytest.approx(g.stat().st_size / GIB)
    assert DB.existing_group_gib(cache, "sdr709", *SIZE, prof) == pytest.approx(g.stat().st_size / GIB), "the SDR list has no output in its name"
    assert DB.existing_group_gib(cache, "hlg2020", 3840, 2160, prof) == 0.0, "groups of another frame size are no use"
    assert DB.existing_group_gib(cache, "hlg2020", *SIZE, "hq" if prof != "hq" else "lt") == 0.0, "nor are groups of another profile"
    assert DB.existing_group_gib(tmp_path / "nothing", "hlg2020", *SIZE, prof) == 0.0


def test_the_output_folder_is_checked_on_its_own_volume_when_it_is_another_one(monkeypatch, tmp_path):
    b = DB.budget(["sdr709", "hlg2020"], seconds=450.0, width=3840, height=2160, mode="lean")
    free = {str(tmp_path / "cache"): 200.0, str(tmp_path / "out"): 1.0}
    monkeypatch.setattr(DB, "free_gib", lambda p: free[str(p)])
    monkeypatch.setattr(DB, "_same_volume", lambda a, b_: False)
    with pytest.raises(DB.DiskBudgetError) as e:
        DB.check(b, tmp_path / "cache", output_dir=tmp_path / "out")
    assert "for the masters" in str(e.value) and "needs about 58" not in str(e.value)
    free[str(tmp_path / "out")] = 100.0
    assert DB.check(b, tmp_path / "cache", output_dir=tmp_path / "out") == 200.0
    # one volume: the masters count against the cache volume as before
    monkeypatch.setattr(DB, "_same_volume", lambda a, b_: True)
    free[str(tmp_path / "cache")] = b.peak - 1
    with pytest.raises(DB.DiskBudgetError):
        DB.check(b, tmp_path / "cache", output_dir=tmp_path / "out")


# ------------------------------------------------------------------ a master that exists, a re-encode and missing delivery files (L4)

def test_a_master_that_exists_adds_nothing_unless_the_encode_runs_again():
    kw = dict(seconds=450.0, width=3840, height=2160, mode="lean", presets=["tv-4k-hdr", "family-preview"])
    new = DB.budget(["sdr709", "hlg2020"], **kw)
    kept = DB.budget(["sdr709", "hlg2020"], masters={"sdr709": DB.MasterState(exists=True, reencode=False, missing=())}, **kw)
    again = DB.budget(["sdr709", "hlg2020"], masters={"sdr709": DB.MasterState(exists=True, reencode=True, missing=())}, **kw)
    assert kept.needs[0].master == 0.0 and kept.needs[1].master == new.needs[1].master
    sdr_master = 450.0 * 2 * 40.0 / 8 * 1e6 / GIB
    assert again.needs[0].master > sdr_master * 0.99, "the video-only file and the mux sit beside the old master"
    assert again.needs[0].master == pytest.approx(new.needs[0].master), "and the delivery files are made again from the new master"
    # an old master that is kept, with one delivery file missing: only that file counts
    one = DB.budget(["sdr709"], masters={"sdr709": DB.MasterState(exists=True, reencode=False, missing=("family-preview",))}, **kw)
    assert 0.0 < one.needs[0].master < 0.1, one.needs[0].master                     # a family preview is at most 30 MB: about 0.6 Mbps over the film
    none = DB.budget(["sdr709"], masters={"sdr709": DB.MasterState(exists=True, reencode=False, missing=())}, **kw)
    assert none.needs[0].master == 0.0
    hdr_missing = DB.budget(["hlg2020"], masters={"hlg2020": DB.MasterState(exists=True, reencode=False, missing=("tv-4k-hdr",))}, **kw)
    assert hdr_missing.needs[0].master == pytest.approx(450.0 * 38.0 / 8 * 1e6 / GIB), "a missing TV file costs its size, the master nothing"


def test_the_render_derives_the_master_states_from_the_output_folder_and_the_checkpoint(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from src.render import delivery, render_run as RR

    monkeypatch.setattr(RR, "OUTPUT_DIR", tmp_path)
    manifest = SimpleNamespace(outputs=["sdr709", "hlg2020"], delivery=SimpleNamespace(auto=["family-preview", "tv-4k-hdr"]))
    for name in ("film.mp4", "film.hdr.mp4"):
        (tmp_path / name).write_bytes(b"x")
    delivery.output_path(tmp_path / "film.mp4", "family-preview").write_bytes(b"x")
    done = SimpleNamespace(prior_done=lambda name: name == "encode")
    st = RR._master_states(manifest, "film.mp4", done)
    assert st["sdr709"] == DB.MasterState(exists=True, reencode=False, missing=("tv-4k-hdr",))
    assert st["hlg2020"].exists and st["hlg2020"].reencode, "an unfinished encode_hdr stage runs again"
    assert RR._master_states(manifest, "film.mp4", None)["sdr709"].reencode


# ------------------------------------------------------------------ the lease files and a lock folder that does not work (L1, L2)

def test_clean_prunes_the_lease_files_only_when_nothing_is_running(tmp_path, monkeypatch):
    from src.core import cleanup, jobs
    from src.render import cachelease

    monkeypatch.setenv("MOVIE_MAKER_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setenv("MOVIE_MAKER_RUNS_DIR", str(tmp_path / "runs"))
    with cachelease.read("mezz", "fam1"):
        pass
    with cachelease.read("shot", "a.mov"):
        pass
    assert len(cachelease.lease_files()) == 2
    with jobs.register_run("render"):
        removed, why = cleanup.prune_lease_files()
        assert removed == 0 and "running" in why and len(cachelease.lease_files()) == 2, "never during a render"
    with cachelease.read("mezz", "fam1"):                       # a reader holds one: it stays even when nothing is registered
        removed, why = cachelease.prune()
        assert removed == 1 and not why and [p for p in cachelease.lease_files()], "the held lease file stays"
    removed, why = cleanup.prune_lease_files()
    assert removed == 1 and cachelease.lease_files() == []


def test_a_lock_folder_that_cannot_be_used_fails_open_for_readers_and_closed_for_deleters(tmp_path, monkeypatch):
    from src.render import cachelease

    blocker = tmp_path / "a_file"
    blocker.write_text("not a folder")
    monkeypatch.setenv("MOVIE_MAKER_LOCK_DIR", str(blocker / "locks"))      # mkdir under a regular file fails
    ran = []
    with cachelease.read("mezz", "fam"):
        ran.append("read")
    assert ran == ["read"], "a reader goes on without a lease"
    with cachelease.try_exclusive("mezz", "fam") as got:
        assert got is False, "a deleter gets no lease and so deletes nothing"


@needs_ffmpeg
def test_a_lean_render_with_a_broken_lock_folder_renders_and_deletes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(DB, "WINDOW_SEC", 1.0)
    blocker = tmp_path / "a_file"
    blocker.write_text("not a folder")
    monkeypatch.setenv("MOVIE_MAKER_LOCK_DIR", str(blocker / "locks"))
    sb = _storyboard(tmp_path)
    asm = _asm(tmp_path, cache_mode="lean")
    pic, _s, _t = asm.render_picture(sb, fade_out=0.0)
    assert all(g.exists() for g in J.read_members(pic)), "the render was not killed by the lock folder"
    assert _files(asm.clip_dir, "c*_*.mov"), "and, with no lease to delete under, it left its shots"


# ------------------------------------------------------------------ full mode reads shots under leases too (L3)

@needs_ffmpeg
def test_a_full_mode_group_render_holds_the_shot_leases_and_re_renders_a_vanished_shot(tmp_path, monkeypatch):
    from src.render import cachelease

    monkeypatch.setenv("MOVIE_MAKER_LOCK_DIR", str(tmp_path / "locks"))
    sb = _storyboard(tmp_path)
    asm = _asm(tmp_path, cache_mode="full", disk_guard=DB.Guard(seconds=12.0, say=lambda m: None))
    real_groups, seen = J.render_groups, {"held": None, "n": 0, "victim": None}
    rendered = []
    real_clip = VideoAssembler.render_clip
    monkeypatch.setattr(VideoAssembler, "render_clip", lambda self, c: (rendered.append(c.clip_id), real_clip(self, c))[1])

    def probing(groups, *a, **kw):
        seen["n"] += 1
        if seen["n"] == 1:
            first = Path(groups[0].segments[0].path)
            seen["held"] = cachelease.held("shot", first.name)
            victim = Path(groups[0].segments[1].path)
            seen["victim"] = victim.name.split("_")[0]
            victim.unlink()                                    # another process removed it after it was made
        return real_groups(groups, *a, **kw)

    monkeypatch.setattr(J, "render_groups", probing)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: Usage(0, 0, 500 * GIB))
    pic, _s, _t = asm.render_picture(sb, fade_out=0.0)
    assert seen["held"] is True, "full mode takes the shot leases like lean mode"
    assert all(g.exists() for g in J.read_members(pic)) and rendered.count(seen["victim"]) == 2, rendered
    assert _files(asm.clip_dir, "c*_*.mov"), "full mode keeps its shots"


# ------------------------------------------------------------------ the guard at the write sites of colour tables (L5)

def test_the_writers_of_colour_tables_refuse_the_real_folder():
    import numpy as np

    from src.render import color, hdr

    real = Path(color.__file__).resolve().parents[2] / "assets" / "luts"
    with pytest.raises(AssertionError, match="real colour tables folder"):
        color._write_atomic(real / "probe_never_written.cube", np.zeros((8, 3)), "probe", 2)
    with pytest.raises(AssertionError, match="real colour tables folder"):
        hdr._write_1d(real / "probe_never_written.cube", [0.0, 1.0])
    assert not (real / "probe_never_written.cube").exists()
    assert Path(color.LUT_DIR).resolve() != real.resolve()
