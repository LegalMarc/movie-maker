"""Incremental picture join (src/render/joins.py): where groups split, what their cache keys cover, and a synthetic timeline of
lavfi colour sources that proves a one-segment change re-renders exactly one group and that the grouped path matches a single
xfade chain frame for frame."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.render import intermediate as I
from src.render import joins as J
from src.render.transitions import (
    Segment, Transition, _render_chain, compute_layout, layout_frames, probe_frames,
)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
CUT, DIS = Transition("cut"), Transition("dissolve", 0.4)
SIZE = (320, 180)


@pytest.fixture(autouse=True)
def software_proxy_codec(monkeypatch):
    """Small, deterministic, hardware-free intermediates for every test here."""
    monkeypatch.setenv("MOVIE_MAKER_INTERMEDIATE", "prores_ks")
    monkeypatch.setenv("MOVIE_MAKER_PRORES_PROFILE", "proxy")
    I.select.cache_clear()
    yield
    I.select.cache_clear()


def sym(*specs):
    """Symbolic segments: (name, seconds)."""
    return [Segment(Path(f"/cache/{n}.mov"), d, "shot") for n, d in specs]


# the shape of a chapter: dissolves inside a run of shots, hard cuts between the runs
TIMELINE = (sym(("a", 2), ("b", 2), ("c", 2), ("d", 2), ("e", 2), ("f", 2), ("g", 2), ("h", 2), ("i", 2)),
            [DIS, DIS, CUT, DIS, DIS, CUT, DIS, DIS])


# ------------------------------------------------------------------------------------------------ planning

def test_groups_split_only_at_hard_cuts_and_cover_every_segment():
    segs, tr = TIMELINE
    groups = J.plan_groups(segs, tr, min_group=3)
    assert groups == [(0, 3), (3, 6), (6, 9)]
    for (a, b), (c, d) in zip(groups, groups[1:]):
        assert b == c and tr[b - 1].type == "cut"
    assert groups[0][0] == 0 and groups[-1][1] == len(segs)


def test_a_dissolve_never_crosses_a_boundary_even_when_the_group_is_long():
    segs = sym(*[(f"s{i}", 2) for i in range(10)])
    assert J.plan_groups(segs, [DIS] * 9, min_group=3) == [(0, 10)]


def test_min_group_keeps_a_cut_run_from_becoming_one_file_per_shot():
    segs = sym(*[(f"s{i}", 2) for i in range(8)])
    groups = J.plan_groups(segs, [CUT] * 7, min_group=3)
    assert groups == [(0, 3), (3, 8)]          # the 2-segment tail merges into its predecessor
    assert J.plan_groups(segs, [CUT] * 7, min_group=1) == [(i, i + 1) for i in range(8)]
    assert J.plan_groups(sym(("a", 2)), [], min_group=3) == [(0, 1)]


def test_a_boundary_inside_a_lower_third_is_skipped():
    segs, tr = TIMELINE
    starts, _ = layout_frames(segs, tr)
    boundary = starts[3]
    over = J.Overlay(Path("/cache/lt.mov"), boundary - 10, 30)     # straddles the cut into segment 3
    assert J.plan_groups(segs, tr, [over], min_group=3) == [(0, 6), (6, 9)]
    ends_at = J.Overlay(Path("/cache/lt.mov"), boundary - 30, 30)  # ends exactly on the cut: no conflict
    assert J.plan_groups(segs, tr, [ends_at], min_group=3) == [(0, 3), (3, 6), (6, 9)]
    starts_at = J.Overlay(Path("/cache/lt.mov"), boundary, 30)
    assert J.plan_groups(segs, tr, [starts_at], min_group=3) == [(0, 3), (3, 6), (6, 9)]


def test_overlays_are_owned_by_the_group_that_holds_their_start_and_placed_locally():
    segs, tr = TIMELINE
    starts, _ = layout_frames(segs, tr)
    over = J.Overlay(Path("/cache/lt.mov"), starts[3] + 18, 30)
    groups = J.build_groups(segs, tr, [over], fade_out=2.0, min_group=3)
    assert [len(g.overlays) for g in groups] == [0, 1, 0]
    assert groups[1].overlays[0].start_frame == 18
    assert groups[1].overlays[0].end_frame <= groups[1].frames          # the whole overlay lies inside its group
    assert [g.fade_out for g in groups] == [0.0, 0.0, 2.0] and groups[0].fade_in == 0.0
    with pytest.raises(ValueError):
        J.build_groups(segs, tr, [J.Overlay(Path("/cache/lt.mov"), 10_000, 30)], min_group=3)


def test_group_frames_add_up_to_the_timeline():
    segs, tr = TIMELINE
    groups = J.build_groups(segs, tr, min_group=3)
    _, total = compute_layout(segs, tr)
    assert sum(g.frames for g in groups) == round(total * 30)    # cuts between groups: no overlap to subtract
    assert [g.start_frame for g in groups] == list(np.cumsum([0] + [g.frames for g in groups[:-1]]))


# ------------------------------------------------------------------------------------------------ cache keys

def keys(segs, tr, overlays=(), **kw):
    groups = J.build_groups(segs, tr, overlays, fade_out=2.0, min_group=3)
    return [J.group_key(g, size=SIZE, render_version=4, finishing=kw.get("finishing")) for g in groups]


def test_group_keys_change_only_for_the_affected_group():
    segs, tr = TIMELINE
    base = keys(segs, tr)
    assert len(set(base)) == 3 and keys(segs, tr) == base
    swapped = list(segs)
    swapped[4] = Segment(Path("/cache/e2.mov"), 2, "shot")                  # one shot swapped in the middle group
    k = keys(swapped, tr)
    assert [x == y for x, y in zip(base, k)] == [True, False, True]


def test_a_longer_shot_changes_its_group_but_a_later_group_keeps_its_hit_though_it_moved():
    segs, tr = TIMELINE
    base = keys(segs, tr)
    longer = list(segs)
    longer[1] = Segment(Path("/cache/b.mov"), 3, "shot")
    k = keys(longer, tr)
    assert [x == y for x, y in zip(base, k)] == [False, True, True]
    g_old, g_new = J.build_groups(segs, tr, min_group=3)[2], J.build_groups(longer, tr, min_group=3)[2]
    assert g_new.start_frame == g_old.start_frame + 30                      # it moved, and still hits the cache


def test_a_transition_change_a_fade_and_the_finishing_look_are_in_the_key():
    segs, tr = TIMELINE
    base = keys(segs, tr)
    tr2 = list(tr)
    tr2[3] = Transition("dissolve", 0.6)
    assert [x == y for x, y in zip(base, keys(segs, tr2))] == [True, False, True]
    assert all(a != b for a, b in zip(base, keys(segs, tr, finishing="vignette")))
    last = J.build_groups(segs, tr, fade_out=0.0, min_group=3)[2]
    assert J.group_key(last, size=SIZE, render_version=4, finishing=None) != base[2]    # the last group's fade-out is its own


def test_an_overlay_moves_the_key_of_its_group_only_and_the_codec_is_in_every_key(monkeypatch):
    segs, tr = TIMELINE
    starts, _ = layout_frames(segs, tr)
    base = keys(segs, tr)
    with_lt = keys(segs, tr, [J.Overlay(Path("/cache/lt_a.mov"), starts[3] + 18, 30)])
    assert [x == y for x, y in zip(base, with_lt)] == [True, False, True]
    later = keys(segs, tr, [J.Overlay(Path("/cache/lt_a.mov"), starts[3] + 24, 30)])
    assert later[1] != with_lt[1]                                            # a hit-snap that moves it re-renders its group
    monkeypatch.setenv("MOVIE_MAKER_PRORES_PROFILE", "hq")
    I.select.cache_clear()
    assert all(a != b for a, b in zip(base, keys(segs, tr)))                  # H.264-era and ProRes, or two profiles, never mix


def test_concat_list_quoting_and_header(tmp_path):
    p = tmp_path / "it's here.mov"
    lst = J.write_concat_list([p], tmp_path / "x.concat.txt", header=["lower-thirds: none"])
    text = lst.read_text()
    assert text.startswith("# lower-thirds: none\n") and "'\\''" in text
    assert J.read_header(lst) == ["lower-thirds: none"]
    assert J.concat_input_args(lst)[:4] == ["-f", "concat", "-safe", "0"] and J.concat_input_args(tmp_path / "a.mov") == ["-i", str(tmp_path / "a.mov")]


# ------------------------------------------------------------------------------------------------ synthetic render

def make_source(path: Path, colour: str, seconds: float, size=SIZE) -> Path:
    c = I.select()
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
           f"color=c={colour}:s={size[0]}x{size[1]}:r=30,{c.format_filter()}", "-t", str(seconds), *c.encode_args(), str(path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return path


COLOURS = ["red", "green", "blue", "yellow", "cyan", "magenta", "orange", "white", "purple"]


@pytest.fixture
def synthetic(tmp_path):
    """Nine 2 s colour shots, dissolves inside three runs of three and cuts between the runs."""
    segs = [Segment(make_source(tmp_path / f"s{i}.mov", c, 2.0), 2.0, "shot") for i, c in enumerate(COLOURS)]
    return segs, TIMELINE[1], tmp_path


@pytest.fixture
def counted(monkeypatch):
    calls = []
    real = J.run_ffmpeg
    monkeypatch.setattr(J, "run_ffmpeg", lambda cmd: (calls.append(list(cmd)), real(cmd))[1])
    return calls


@needs_ffmpeg
def test_changing_one_segment_re_renders_exactly_one_group(synthetic, counted):
    segs, tr, tmp = synthetic
    gdir = tmp / "groups"

    def render(s):
        groups = J.build_groups(s, tr, fade_out=2.0, min_group=3)
        return J.render_groups(groups, gdir, size=SIZE, render_version=4, jobs=2)

    first = render(segs)
    assert len(first) == 3 and len(counted) == 3 and all(p.exists() for p in first)
    counted.clear()
    again = render(segs)
    assert again == first and counted == []                                   # nothing changed: nothing renders

    swapped = list(segs)
    swapped[4] = Segment(make_source(tmp / "s4_new.mov", "black", 2.0), 2.0, "shot")
    new = render(swapped)
    assert len(counted) == 1                                                  # one swap, one ffmpeg run
    assert [a == b for a, b in zip(first, new)] == [True, False, True]
    assert sum(1 for p in gdir.glob("group_*.mov")) == 4

    counted.clear()
    longer = list(swapped)
    longer[0] = Segment(segs[0].path, 2.0, "shot")                            # same file, same length: still a hit
    assert render(longer) == new and counted == []


@needs_ffmpeg
def test_grouped_render_matches_a_single_xfade_chain_frame_for_frame(synthetic, tmp_path):
    segs, tr, tmp = synthetic
    c = I.select()
    ref = tmp / "ref.mov"
    _render_chain(segs, tr, ref, 0.0, 2.0, c.encode_args(), c.pix_fmt, I.TAG_FILTER)
    groups = J.build_groups(segs, tr, fade_out=2.0, min_group=3)
    paths = J.render_groups(groups, tmp / "groups", size=SIZE, render_version=4)
    joined = J.concat_copy(paths, tmp / "joined.mov")
    _, total = compute_layout(segs, tr)
    assert probe_frames(ref) == probe_frames(joined) == round(total * 30) == sum(g.frames for g in groups)
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-i", str(ref), "-i", str(joined), "-lavfi", "psnr", "-f", "null", "-"],
                       capture_output=True, text=True)
    avg = [ln for ln in r.stderr.splitlines() if "average:" in ln][-1]
    value = avg.split("average:")[1].split()[0]
    assert value == "inf" or float(value) > 40, avg                            # same pixels; only encoder noise may differ


def frame_rgb(path: Path, n: int, size=SIZE):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path), "-vf", f"select=eq(n\\,{n})",
                        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
    return np.frombuffer(r.stdout, dtype=np.uint8).reshape(size[1], size[0], 3)[size[1] // 2, size[0] // 2].astype(int)


@needs_ffmpeg
def test_a_lower_third_lands_on_its_exact_frames_inside_the_group(tmp_path):
    base = make_source(tmp_path / "base.mov", "green", 3.0)
    c = I.select()
    lt = tmp_path / "lt.mov"                                                    # 10 opaque red frames, qtrle argb like the real clips
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                    f"color=c=red@1.0:s={SIZE[0]}x{SIZE[1]}:r=30,format=argb", "-frames:v", "10", "-c:v", "qtrle", "-pix_fmt", "argb", str(lt)],
                   check=True)
    seg = [Segment(base, 3.0, "shot")]
    g = J.build_groups(seg, [], [J.Overlay(lt, 20, 10)])[0]
    out = J.render_group(g, tmp_path / "g.mov", c, finishing=None)
    assert probe_frames(out) == 90
    red = [frame_rgb(out, n)[0] > 200 and frame_rgb(out, n)[1] < 80 for n in (18, 19, 20, 21, 29, 30, 31)]
    assert red == [False, False, True, True, True, False, False]               # frames 20 to 29, no earlier, no later


def test_read_members_inverts_write_concat_list(tmp_path):
    from src.render import joins
    paths = [tmp_path / "group_a.mov", tmp_path / "it's b.mov"]
    lst = joins.write_concat_list(paths, tmp_path / "picture.concat.txt", header=["lower-thirds x"])
    assert joins.read_members(lst) == [p.resolve() for p in paths]
