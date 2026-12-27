"""Q5: the review page's film player (proxy of the master, shot seek and highlight, lanes) and what export adds for it."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from test_editorial_fixtures import fake_transcriber, make_project

from src.editorial import build as B
from src.editorial import lanes as LN
from src.editorial.export import APP_FILE, export_review

PAGE = APP_FILE
HAS_FFMPEG = bool(shutil.which("ffmpeg"))
VO = [(0.0, 0.4, "We"), (0.4, 0.9, "landed"), (0.9, 1.1, "on"), (1.1, 1.6, "Elya"), (1.6, 2.1, "Verde")]


@pytest.fixture(autouse=True)
def fast_curation(monkeypatch):
    from src.curate import dedupe
    monkeypatch.setattr(dedupe, "filter_assets", lambda assets, **k: (list(assets), dedupe.CurationReport(total=len(assets), kept=len(assets))))


def _master(path: Path, seconds: int = 3, size: str = "1280x720") -> None:
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size={size}:rate=30", "-f", "lavfi", "-i", f"sine=frequency=330:duration={seconds}",
                    "-t", str(seconds), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], check=True)


def _built(tmp_path, master: bool):
    paths = make_project(tmp_path, with_media=True)
    if master:
        _master(paths["root"] / "out" / "demo.mp4")
    B.build_project(paths["project"], storyboard=paths["storyboard"], render=paths["render"], transcribe_fn=fake_transcriber({"vo_ch1_00000000.wav": VO}),
                    scan_manifest=tmp_path / "none.json", read_ratings=False, say=lambda m: None)
    return paths


def _probe(p: Path) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,height,channels:format=duration", "-of", "json", str(p)],
                       capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


# ------------------------------------------------------------------ export: the film proxy

@pytest.mark.skipif(not HAS_FFMPEG, reason="needs ffmpeg")
def test_export_makes_a_540p_film_proxy_and_the_lanes(tmp_path):
    paths = _built(tmp_path, master=True)
    export_review(paths["project"], say=lambda m: None)
    out = paths["project"] / "review"
    snap = json.loads((out / "snapshot.json").read_text())
    assert snap["film"]["src"].startswith("media/film/") and snap["film"]["duration"] == 19.0
    info = _probe(out / snap["film"]["src"])
    assert [s["height"] for s in info["streams"] if s["codec_name"] == "h264"] == [540]
    assert any(s["codec_name"] == "aac" and s["channels"] == 2 for s in info["streams"])
    assert float(info["format"]["duration"]) == pytest.approx(3.0, abs=0.3)
    # no render JSON breathing list in the fixture: the breathing shot (11.5 to 16.5) stands in; no palette, so no music lane
    assert snap["lanes"]["breathing"] == [{"s": 11.5, "e": 16.5, "chapter": "ch1"}] and snap["lanes"]["music"] == []
    assert "film" in json.loads((out / "snapshot.js").read_text().split("window.REVIEW_SNAPSHOTS = ")[1].split(";\nwindow.REVIEW_CURRENT")[0])[snap["run"]["run_id"]]


@pytest.mark.skipif(not HAS_FFMPEG, reason="needs ffmpeg")
def test_film_proxy_is_cached_by_size_and_mtime_and_stale_ones_are_pruned(tmp_path):
    paths = _built(tmp_path, master=True)
    export_review(paths["project"], say=lambda m: None)
    film = paths["project"] / "review" / "media" / "film"
    first = {p.name: p.stat().st_mtime_ns for p in film.iterdir()}
    assert len(first) == 1
    export_review(paths["project"], say=lambda m: None)
    assert first == {p.name: p.stat().st_mtime_ns for p in film.iterdir()}, "an unchanged master is not encoded again"
    _master(paths["root"] / "out" / "demo.mp4", seconds=4)                      # a new render of the same name
    export_review(paths["project"], say=lambda m: None)
    now = {p.name for p in film.iterdir()}
    assert len(now) == 1 and now != set(first), "the old proxy is pruned, the new one is keyed by the new size and mtime"


@pytest.mark.skipif(not HAS_FFMPEG, reason="needs ffmpeg")
def test_no_master_means_no_film_and_nothing_breaks(tmp_path):
    paths = _built(tmp_path, master=False)
    export_review(paths["project"], say=lambda m: None)
    out = paths["project"] / "review"
    snap = json.loads((out / "snapshot.json").read_text())
    assert "film" not in snap and "lanes" not in snap
    assert list((out / "media" / "film").iterdir()) == []


@pytest.mark.skipif(not HAS_FFMPEG, reason="needs ffmpeg")
def test_film_flag_off_skips_the_proxy(tmp_path):
    paths = _built(tmp_path, master=True)
    export_review(paths["project"], film=False, say=lambda m: None)
    snap = json.loads((paths["project"] / "review" / "snapshot.json").read_text())
    assert "film" not in snap


# ------------------------------------------------------------------ lanes (Python side)

def test_breathing_comes_from_the_render_json_first():
    doc = {"audio": {"breathing": [{"chapter": "b", "start": 20.0, "end": 25.0}, {"chapter": "a", "start": 5.0, "end": 9.5}]}}
    assert LN.breathing_lane(doc, []) == [{"s": 5.0, "e": 9.5, "chapter": "a"}, {"s": 20.0, "e": 25.0, "chapter": "b"}]


def test_breathing_falls_back_to_the_breathing_shots_and_merges_neighbours():
    shots = [{"tl_in": 1.0, "tl_out": 3.0, "group": "a", "breathing": True}, {"tl_in": 3.0, "tl_out": 4.0, "group": "a", "breathing": True},
             {"tl_in": 4.0, "tl_out": 6.0, "group": "a", "breathing": False}, {"tl_in": 9.0, "tl_out": 10.0, "group": "b", "breathing": True}]
    assert LN.breathing_lane(None, shots) == [{"s": 1.0, "e": 4.0, "chapter": "a"}, {"s": 9.0, "e": 10.0, "chapter": "b"}]


def test_music_lane_is_the_cue_sheet_of_the_saved_storyboard(tmp_path):
    paths = make_project(tmp_path)
    sb = json.loads(paths["storyboard"].read_text())
    sb["chapters"][0]["map_scene"] = {"scene_id": "m1", "title": "One", "from_lat": 0.0, "from_lon": 0.0, "to_lat": 1.0, "to_lon": 1.0, "duration_sec": 4.0, "pin_label": "One"}
    palette = {"defaults": {"timesignature": 4}, "sections": {
        "cold_open": {"caption": "strings", "bpm": 120, "key": "A minor", "energy": 7},
        "chapter": {"caption": "guitar", "bpm": 90, "key": "C major", "energy": 4},
        "reprise": {"caption": "reprise", "bpm": 90, "key": "C major", "energy": 5}}}
    cues = LN.music_lane(sb, palette)
    assert [c["id"] for c in cues] == ["cold_open", "ch1", "reprise"]
    assert cues[0]["s"] == 0.0 and all(a["e"] == pytest.approx(b["s"]) for a, b in zip(cues, cues[1:])), "the cues tile the film"
    assert (cues[1]["bpm"], cues[1]["key"]) == (90, "C major") and cues[1]["sections"] == ["ch1"]
    assert LN.music_lane(sb, None) == [] and LN.music_lane(None, palette) == []


def test_run_lanes_survives_a_bad_storyboard_and_says_so(tmp_path):
    paths = make_project(tmp_path)
    bad = tmp_path / "bad.storyboard.json"
    bad.write_text('{"chapters": "nope"}')
    r = LN.run_lanes({"run_id": "x", "storyboard_path": str(bad), "render_path": str(paths["render"])}, paths["project"], {"sections": {}}, [])
    assert r["music"] == [] and r["warnings"] and "music lane" in r["warnings"][0]


def test_resolve_path_tries_cwd_then_the_repository_of_the_project(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "data" / "outputs").mkdir(parents=True)
    (repo / "projects" / "p").mkdir(parents=True)
    f = repo / "data" / "outputs" / "x.render.json"
    f.write_text("{}")
    monkeypatch.chdir(tmp_path)
    assert LN.resolve_path("data/outputs/x.render.json", repo / "projects" / "p") == f
    assert LN.resolve_path("data/outputs/missing.json", repo / "projects" / "p") is None and LN.resolve_path(None, repo) is None
    assert LN.resolve_path(str(f), repo) == f


# ------------------------------------------------------------------ the page: static wiring

def test_page_wires_the_film_into_rows_strip_keys_and_help():
    s = PAGE.read_text(encoding="utf-8")
    assert 'id="film"' in s and 'id="filmVid"' in s and 'id="filmPlot"' in s
    assert "filmSeekShot(id)" in s[s.index('$("#rows").addEventListener("click"'):s.index("function doAct(")]   # a row click seeks the film
    assert 'e.key === "f"' in s and 'e.key === "p"' in s and "<kbd>f</kbd>" in s                             # the shortcuts and their help
    assert 'if (withSound) filmPause();' in s and "function playAudio(src) { filmPause();" in s              # one sound source at a time
    assert "timeupdate" in s and "requestAnimationFrame(tick)" in s and "filmIndexAt(film.tb, t)" in s
    follow = s[s.index("function followScroll"):s.index("function setFollow")]
    assert ".focus(" not in follow, "following the playhead must never take focus"
    assert "const FILM = (S && S.film) || null" in s and "if (!FILM) return;" in s                                  # a plan run: no film, nothing wired


# ------------------------------------------------------------------ the page: pure logic under node

NODE_HARNESS = r"""
const out = {};
const tb = filmTable([{ id: "c", tl_in: 10, tl_out: 14 }, { id: "a", tl_in: 0, tl_out: 4 }, { id: "b", tl_in: 4, tl_out: 10 }, { id: "z", tl_in: 20, tl_out: 20 }]);
out.table = tb;
out.at = [-1, 0, 3.99, 4, 9.99, 10, 13.9, 14.2, 14.31, 100].map(t => filmIndexAt(tb, t));
// a card between shots: 14 to 20 is a gap, so nothing is under the playhead there; a gap under the tolerance does not flicker
const tb2 = filmTable([{ id: "a", tl_in: 0, tl_out: 4 }, { id: "b", tl_in: 4.2, tl_out: 8 }, { id: "c", tl_in: 12, tl_out: 15 }]);
out.gap = [3.9, 4.1, 4.2, 8.2, 9, 11.99, 12].map(t => filmIndexAt(tb2, t));
out.tol0 = [4.1, 4.19].map(t => filmIndexAt(tb2, t, 0));
out.empty = filmIndexAt(filmTable([]), 5);
// overlapping shots (a dissolve): the later start wins
out.overlap = filmIndexAt(filmTable([{ id: "a", tl_in: 0, tl_out: 5 }, { id: "b", tl_in: 4.5, tl_out: 9 }]), 4.7);
// large tables stay correct: 5000 shots of 0.1 s
const big = filmTable(Array.from({ length: 5000 }, (_, i) => ({ id: "s" + i, tl_in: i * 0.1, tl_out: (i + 1) * 0.1 })));
out.big = [0, 123.45, 499.99, 500.4].map(t => filmIndexAt(big, t));
out.seek = [shotSeekTime({ tl_in: 10, tl_out: 12 }), shotSeekTime({ tl_in: 10, tl_out: 10.02 })];
out.box = [laneBox(10, 20, 100), laneBox(50, 50.01, 100), laneBox(99.99, 100, 100), laneBox(-5, 3, 100), laneBox(0, 5, 0), laneBox(120, 130, 100)];
out.tx = [timeAtX(0, 500, 100), timeAtX(250, 500, 100), timeAtX(600, 500, 100), timeAtX(-10, 500, 100), timeAtX(5, 0, 100)];
const chs = [{ id: "a", tl_start: 0, tl_end: 20 }, { id: "b", tl_start: 20, tl_end: 50 }];
out.chap = [chapterAt(chs, 0).id, chapterAt(chs, 19.99).id, chapterAt(chs, 20).id, chapterAt(chs, 50)];
const R = (top, height) => ({ top, bottom: top + height, height });
out.scroll = [scrollDelta(R(200, 250), 100, 700), scrollDelta(R(50, 250), 100, 700), scrollDelta(R(600, 250), 100, 700), scrollDelta(R(900, 250), 100, 700), scrollDelta(R(300, 900), 100, 700)];
const snap = {
  chapters: [{ id: "c1", sentences: [{ start: 30, end: 32, text: "Forty years old." }, { start: 20, end: 20, text: "empty" }, { start: 12, end: 15, text: "Earlier." }] }],
  shots: [
    { id: "s1", group: "c1", tl_in: 40, tl_out: 44, src_in: 10, src_out: 14, breathing: false, extra: {}, dialogue: [
      { start: 9, end: 11, text: "cut off at the start", used: true }, { start: 12, end: 12.5, text: "ignored", used: false }, { start: 13.5, end: 16, text: "cut off at the end", used: true }, { start: 20, end: 22, text: "outside", used: true }] },
    { id: "s2", group: "c1", tl_in: 50, tl_out: 56, src_in: 0, src_out: 3, breathing: true, extra: { speed: 0.5, dialogue_feature: true }, dialogue: [{ start: 1, end: 2, text: "slow", used: true }] },
    { id: "s3", group: "c1", tl_in: 56, tl_out: 60, src_in: 0, src_out: 4, breathing: true, extra: {}, dialogue: [] },
    { id: "s4", group: "c2", tl_in: 70, tl_out: 72, src_in: 0, src_out: 2, breathing: true, extra: {}, dialogue: [] }]
};
out.lanes = buildLanes(snap);
out.lanes2 = buildLanes({ ...snap, lanes: { breathing: [{ s: 1, e: 2, chapter: "c1" }], music: [{ s: 9, e: 19, id: "m2", bpm: 90, key: "C major", energy: 4, caption: "x" }, { s: 0, e: 9, id: "m1", bpm: 120, key: "A minor", energy: 7, caption: "y" }] } });
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_film_sync_helpers_behave_under_node(tmp_path):
    s = PAGE.read_text(encoding="utf-8")
    block = s[s.index("/* ---- Film sync: pure helpers"):s.index("/* ---- end film sync */")]
    f = tmp_path / "t.js"
    f.write_text(block + NODE_HARNESS)
    run = subprocess.run(["node", str(f)], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    r = json.loads(run.stdout.strip().splitlines()[-1])
    # the table is sorted by start and drops empty shots; the index finds the last start at or before the time (binary search)
    assert r["table"]["id"] == ["a", "b", "c"] and r["table"]["s"] == [0, 4, 10]
    assert r["at"] == [-1, 0, 0, 1, 1, 2, 2, 2, -1, -1], "14.2 is inside the 0.3 s tolerance after the last shot, 14.31 is not"
    assert r["gap"] == [0, 0, 1, 1, -1, -1, 2], "a card between shots has no shot under it, a 0.2 s gap does not flicker"
    assert r["tol0"] == [-1, -1]
    assert r["empty"] == -1 and r["overlap"] == 1
    assert r["big"] == [0, 1234, 4999, -1]
    assert r["seek"][0] == pytest.approx(10.04) and r["seek"][1] == pytest.approx(10.019), "the lead never passes the shot's end"
    b = r["box"]
    assert b[0] == {"left": 10, "width": 10} and b[1]["width"] == 0.2 and b[2]["left"] + b[2]["width"] <= 100.0000001
    assert b[3] == {"left": 0, "width": 3} and b[4] == {"left": 0, "width": 0} and b[5]["left"] + b[5]["width"] <= 100.0000001
    assert r["tx"] == [0, 50, 100, 0, 0]
    assert r["chap"] == ["a", "a", "b", None]
    assert r["scroll"][0] == 0 and r["scroll"][1] < 0 and r["scroll"][2] > 0 and r["scroll"][3] > 0 and r["scroll"][4] == 200
    L = r["lanes"]
    assert [x["text"] for x in L["narration"]] == ["Earlier.", "Forty years old."], "sorted by start, zero-length sentences dropped"
    # dialogue: only lines the cut keeps (used), clipped to the slice, mapped onto the shot's timeline, slow motion stretched by 1/speed
    assert [(x["text"], x["s"], x["e"]) for x in L["dialogue"]] == [("cut off at the start", 40, 41), ("cut off at the end", 43.5, 44), ("slow", 52, 54)]
    assert [x["feature"] for x in L["dialogue"]] == [False, False, True]
    assert L["music"] == [] and L["breathing"] == [{"s": 50, "e": 60, "ref": "c1"}, {"s": 70, "e": 72, "ref": "c2"}], "no lanes block: breathing from the breathing shots"
    L2 = r["lanes2"]
    assert [m["text"] for m in L2["music"]] == ["m1", "m2"] and L2["breathing"] == [{"s": 1, "e": 2, "ref": "c1"}]


def test_the_tab_bar_and_actions_wrap_so_the_page_never_scrolls_sideways():
    """At tablet width the tab row and the action buttons were wider than the window (1041 px in 768): the whole page
    scrolled sideways and a tab click moved its content out of view. Both rows must wrap."""
    import re
    from pathlib import Path
    html = (Path(__file__).resolve().parents[1] / "src" / "editorial" / "app" / "index.html").read_text()
    for sel in (".tabs", ".actions"):
        rule = re.search(r"^" + re.escape(sel) + r"\{([^}]*)\}", html, re.M).group(1)
        assert "flex-wrap:wrap" in rule and "max-width:100%" in rule, sel
