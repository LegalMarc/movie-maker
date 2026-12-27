"""Offset math, totals, starts and graph shape for src/render/transitions.py."""
import pytest

from src.render.transitions import (
    Segment, Transition, apply_policy, build_xfade_graph, compute_layout, plan_groups,
)


def segs(*specs):
    return [Segment(f"/x/{i}.mp4", d, k, c) for i, (d, k, c) in enumerate(specs)]


def test_all_cuts_are_plain_sums():
    s = segs((4, "map", None), (4, "map", None), (3, "map", None))
    starts, total = compute_layout(s, [Transition("cut"), Transition("cut")])
    assert starts == [0, 4, 8] and total == 11


def test_dissolve_overlaps_by_duration():
    s = segs((5, "shot", "a"), (5, "shot", "a"), (5, "shot", "a"))
    d = Transition("dissolve", 0.6)
    starts, total = compute_layout(s, [d, d])
    assert starts == pytest.approx([0, 4.4, 8.8])
    assert total == pytest.approx(13.8)


def test_mixed_cut_dissolve_dip():
    s = segs((5, "shot", "a"), (5, "shot", "a"), (4, "map", None), (5, "shot", "b"), (5, "shot", "b"))
    tr = [Transition("dissolve", 0.6), Transition("cut"), Transition("dip_black", 0.4), Transition("dissolve", 0.6)]
    starts, total = compute_layout(s, tr)
    assert starts == pytest.approx([0, 4.4, 9.4, 13.0, 17.4])
    assert total == pytest.approx(sum(x.duration_sec for x in s) - 0.6 - 0.4 - 0.6)


def test_policy_d5():
    s = segs((5, "shot", "a"), (5, "shot", "a"), (4, "map", None), (5, "shot", "b"), (4, "map", None), (4, "map", None))
    tr = apply_policy(s)
    assert [(t.type, t.duration_sec) for t in tr] == [
        ("dissolve", 0.6), ("cut", 0.0), ("dip_black", 0.4), ("cut", 0.0), ("cut", 0.0)]


def test_graph_offsets_match_layout_and_cut_uses_concat():
    s = segs((5, "shot", "a"), (5, "shot", "a"), (4, "map", None), (5, "shot", "b"))
    tr = apply_policy(s)
    args, graph, total, starts = build_xfade_graph(s, tr, fade_in=1.0, fade_out=2.0)
    assert args.count("-i") == 4
    assert "xfade=transition=fade:duration=0.600000:offset=4.400000" in graph
    assert "concat=n=2" in graph
    # after dissolve (9.4 s) + cut (+4) = 13.4 s accumulated; dip offset = 13.4 - 0.4
    assert "xfade=transition=fadeblack:duration=0.400000:offset=13.000000" in graph
    assert total == pytest.approx(5 + 5 + 4 + 5 - 0.6 - 0.4)
    assert starts == pytest.approx([0, 4.4, 9.4, 13.0])
    assert "fade=t=in:st=0:d=1.000000" in graph
    assert f"fade=t=out:st={total - 2.0:.6f}:d=2.000000" in graph
    assert graph.endswith("[vout]")


def test_durations_snap_to_frames():
    s = segs((4.7, "shot", "a"), (4.7, "shot", "a"))
    _, total = compute_layout(s, [Transition("dissolve", 0.6)])
    assert total * 30 == pytest.approx(round(total * 30))


def test_validation_errors():
    s = segs((5, "shot", "a"), (5, "shot", "a"))
    with pytest.raises(ValueError):
        compute_layout(s, [])
    with pytest.raises(ValueError):
        compute_layout(segs((1, "shot", "a"), (0.5, "shot", "a"), (1, "shot", "a")),
                       [Transition("dissolve", 0.6), Transition("dissolve", 0.6)])
    with pytest.raises(ValueError):
        Transition("wipe", 1)


def test_plan_groups_splits_at_cuts_and_max():
    spec = [(5, "shot", "a")] * 6 + [(4, "map", None)] + [(5, "shot", "b")] * 20
    s = segs(*spec)
    groups = plan_groups(s, apply_policy(s), max_group=12)
    assert groups[0] == (0, 6) and groups[1][0] == 6
    assert all(b - a <= 12 for a, b in groups)
    assert groups[0][0] == 0 and groups[-1][1] == len(s)
    assert all(g1[1] == g2[0] for g1, g2 in zip(groups, groups[1:]))


def test_graph_pixel_format_and_tail_are_parameters():
    s = segs((5, "shot", "a"), (5, "shot", "a"))
    tr = [Transition("dissolve", 0.6)]
    _, default, _, _ = build_xfade_graph(s, tr)
    assert "format=yuv420p" in default and "yuv422p10le" not in default and default.endswith("null[vout]")
    _, g, _, _ = build_xfade_graph(s, tr, fade_out=2.0, pix_fmt="yuv422p10le", tail="setparams=range=tv")
    assert "yuv420p" not in g and g.count("format=yuv422p10le") == 3          # two inputs and the xfade output
    assert g.endswith(",setparams=range=tv[vout]") and "fade=t=out" in g      # the tail follows the fades
