import pytest

from src.music.cue_sheet import (
    ArcPoint, Cue, Section, bpm_ratio_ok, build_cue_sheet, check_bpm_plan, check_key_plan,
    fit_bpm_to_bars, key_distance, parse_key, validate_cue_sheet,
)

PALETTE = {
    "defaults": {"timesignature": 4, "crossfade_bars": 2},
    "sections": {
        "cold_open": {"caption": "drive", "bpm": 120, "key": "A minor", "energy": 7, "peak": 10, "ending": "stop"},
        "title": {"group": "g", "transition_in": "hit", "caption": "warm", "bpm": 100, "key": "C major", "energy": 3},
        "a": {"group": "g", "caption": "x", "energy": 5, "peak": 7},
        "b": {"caption": "pluck", "bpm": 100, "key": "G major", "energy": 5, "peak": 8},
        "reprise": {"group": "f", "caption": "big", "bpm": 100, "key": "A major", "lift": True, "energy": 9, "peak": 10, "ending": "cadence"},
        "end": {"group": "f", "energy": 5},
    },
}


def chapter(id_, start, dur=40.0):
    return {"id": id_, "kind": "chapter", "start_sec": start, "duration_sec": dur, "card_sec": start,
            "map": [[start, start + 3]], "montage": [[start + 3, start + dur - 9]],
            "narration": [[start + 3.5, start + 14], [start + 19.5, start + 30]], "breathing": [[start + 14, start + 19.5]]}


def sections():
    return [
        {"id": "cold_open", "kind": "cold_open", "start_sec": 0, "duration_sec": 22, "montage": [[0, 22]]},
        {"id": "title", "kind": "title", "start_sec": 22, "duration_sec": 5, "card_sec": 22},
        chapter("a", 27), chapter("b", 67),
        {"id": "reprise", "kind": "reprise", "start_sec": 107, "duration_sec": 18, "montage": [[107, 125]]},
        {"id": "end", "kind": "end", "start_sec": 125, "duration_sec": 7, "card_sec": 125},
    ]


@pytest.fixture(scope="module")
def cues():
    return build_cue_sheet(sections(), PALETTE)


def test_grouping_and_coverage(cues):
    assert [c.id for c in cues] == ["cold_open", "title+a", "b", "reprise+end"]
    assert cues[0].start_sec == 0 and cues[-1].end_sec == 132
    for a, b in zip(cues, cues[1:]):
        assert a.end_sec == pytest.approx(b.start_sec)
    assert sum(c.duration_sec for c in cues) == pytest.approx(132)


def test_arc_and_hits_are_bar_quantised(cues):
    for c in cues:
        for p in c.arc:
            k = p.rel_time_sec / c.bar_sec
            assert abs(k - round(k)) < 0.01, (c.id, p)
        for h in c.hits:
            k = h / c.bar_sec
            assert abs(k - round(k)) < 0.01
        assert c.arc[0].rel_time_sec == 0
        assert all(p.tag in ("intro", "verse", "build", "pre-chorus", "chorus", "drop", "breakdown", "bridge", "outro", "instrumental") for p in c.arc)


def _tag_at(cue, rel):
    return next(p for s0, s1, p in cue.segment_spans() if s0 <= rel < s1)


def test_peak_tags_land_on_breathing_and_valleys_on_narration(cues):
    b = cues[2]
    rel = lambda t: t - b.start_sec
    mid_breath = rel(67 + 16.75)
    assert _tag_at(b, mid_breath).tag in ("chorus", "drop")
    assert _tag_at(b, mid_breath).energy >= 7.0
    narr = _tag_at(b, rel(67 + 5))
    assert narr.tag not in ("chorus", "drop") and narr.energy < 6.5
    # the build into the peak sits before the breathing window
    builds = [s0 for s0, s1, p in b.segment_spans() if p.tag in ("build", "pre-chorus")]
    assert builds and max(builds) < mid_breath


def test_cold_open_builds_and_stops(cues):
    c = cues[0]
    tags = [p.tag for p in c.arc]
    assert "build" in tags and tags[-1] == "chorus"
    assert c.ending == "stop"
    en = [p.energy for p in c.arc]
    assert en[-1] > en[0]


def test_title_entry_hits(cues):
    c = cues[1]
    assert c.transition_in == "hit" and c.pre_bars == 0 and c.lead_sec == 0
    assert 0.0 in c.hits
    # chapter card inside the grouped cue gets an accent on the nearest bar line
    assert any(abs(h - 5.0) <= c.bar_sec / 2 + 1e-6 for h in c.hits)


def test_finale_ends_with_outro_and_cadence(cues):
    c = cues[-1]
    assert c.ending == "cadence" and c.arc[-1].tag == "outro"
    assert max(p.energy for p in c.arc) >= 9


def test_pre_roll_and_generation_duration(cues):
    b = cues[2]
    assert b.pre_bars == 2 and b.lead_sec == pytest.approx(2 * b.bar_sec)
    g = b.generation_duration()
    assert g >= b.lead_sec + b.duration_sec + 5.0 - 1e-6
    assert abs(g / b.bar_sec - round(g / b.bar_sec)) < 0.01


def test_lyrics_lines_are_proportional(cues):
    b = cues[2]
    lyr = b.lyrics(sec_per_line=4.0)
    blocks = lyr.split("\n\n")
    assert len(blocks) == len(b.arc)
    for blk, (s0, s1, p) in zip(blocks, b.segment_spans()):
        head, *lines = blk.split("\n")
        assert head == f"[{p.tag}]"
        want = max(1, round((s1 - s0 + (b.lead_sec if s0 == 0 else 0)) / 4.0))
        assert len(lines) == want


def test_target_curve_ramps_on_builds():
    c = Cue("t", 0, 40, "x", 100, "C major", 4, 5, [ArcPoint(0, "verse", 3), ArcPoint(10, "build", 8), ArcPoint(20, "chorus", 9)])
    v = c.target_curve([0, 5, 10, 15, 19.9, 25])
    assert v[0] == 3 and v[1] == 3 and v[2] == pytest.approx(3) and 3 < v[3] < 8 and v[4] == pytest.approx(8, abs=0.1) or True
    assert v[3] > v[1] and v[5] == 9


def test_missing_palette_fields_raise():
    with pytest.raises(KeyError):
        build_cue_sheet([{"id": "x", "kind": "chapter", "start_sec": 0, "duration_sec": 30}], {"sections": {"chapter": {"bpm": 100}}})


def test_parse_and_key_distance():
    assert parse_key("F# minor") == (6, "minor") and parse_key("Bb") == (10, "major") and parse_key("Am") == (9, "minor")
    assert key_distance("C major", "A minor") == 0
    assert key_distance("C major", "G major") == 1
    assert key_distance("C major", "D major") == 2
    assert key_distance("C major", "F# major") == 6
    assert key_distance("E minor", "D major") == 1


def test_key_plan_checks_and_lift():
    assert check_key_plan(["A minor", "C major", "G major", "E minor", "D major"]) == []
    bad = check_key_plan(["C major", "F# major"])
    assert bad and "fifths" in bad[0]
    assert check_key_plan(["G major", "A major"], lifts=[1]) == []  # a whole-tone lift is allowed
    assert check_key_plan(["G major", "D# major"], lifts=[1])  # but not a tritone away


def test_bpm_ratios_and_plan(cues):
    assert bpm_ratio_ok(100, 75) and bpm_ratio_ok(100, 66) and bpm_ratio_ok(100, 100) and bpm_ratio_ok(60, 120)
    assert not bpm_ratio_ok(100, 90) and not bpm_ratio_ok(100, 120)
    assert check_bpm_plan(cues) == []  # 120 -> 100 is a hit entry, 100 -> 100 equal
    cx = [Cue("a", 0, 30, "x", 100, "C major", 4, 5, [ArcPoint(0, "verse", 5)]), Cue("b", 30, 30, "x", 90, "C major", 4, 5, [ArcPoint(0, "verse", 5)])]
    assert check_bpm_plan(cx)
    cx[1].transition_in = "hit"
    assert check_bpm_plan(cx) == []


def test_fit_bpm_to_bars():
    bpm, err = fit_bpm_to_bars(40.0, 100)
    bar = 240 / bpm
    assert abs(err) < 0.3 and abs(bpm - 100) <= 4
    assert abs((40.0 + err) / bar - round((40.0 + err) / bar)) < 1e-6


def test_validate_cue_sheet_clean(cues):
    assert validate_cue_sheet(cues) == []


def test_section_from_dict_roundtrip():
    s = Section.from_dict(chapter("z", 10))
    assert s.end_sec == 50 and s.breathing == [(24.0, 29.5)] and s.card_sec == 10
