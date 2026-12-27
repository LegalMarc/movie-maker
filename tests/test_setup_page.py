"""Q9: the setup mode of the review page. The state logic between its markers runs under node (no browser), on the same data
the exporter writes, and its output is checked against the Python reference (ranges_to_setup, estimate_runtime) and fed to
the real apply: a chapter cut in the page must come out of `movie-maker init --apply-setup` as the chapters the clusterer finds."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from test_setup_apply import CAM_A, CAM_B, make_assets, world  # noqa: E402,F401  (the `world` fixture is reused)

from src.core.manifest import ProjectManifest  # noqa: E402
from src.director.draft import draft_manifest  # noqa: E402
from src.editorial import setup as SU  # noqa: E402
from src.geo.clusterer import GeoClusterer  # noqa: E402

PAGE = Path(__file__).resolve().parents[1] / "src" / "editorial" / "app" / "index.html"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")

VOICE_FILES = [
    {"name": "a.wav", "duration_sec": 30.0, "usable": True, "flags": [{"code": "noisy", "level": "warn", "text": "Some noise"}],
     "windows": [{"start": 0.0, "end": 10.0, "ok": True, "flags": []},
                 {"start": 5.0, "end": 15.0, "ok": False, "flags": [{"code": "clipped", "level": "error", "text": "Clipped"}]}]},
    {"name": "b.wav", "duration_sec": 4.0, "usable": False, "flags": [{"code": "too_short", "level": "error", "text": "Too short"}], "windows": []},
]


def run_js(tmp_path, data, body):
    """Run ``body`` (JS with D = the setup data, ROWS and ``emit(name, value)``) against the page's setup logic; returns what was emitted."""
    s = PAGE.read_text(encoding="utf-8")
    block = s[s.index("/* ---- Setup state:"):s.index("/* ---- end Setup state ---- */")]
    f = tmp_path / "su.js"
    f.write_text(block + "\nconst D = " + json.dumps(data) + ";\nconst ROWS = D.assets;\nconst OUT = {};\nconst emit = (k, v) => { OUT[k] = v; };\n" + body
                 + "\nconsole.log(JSON.stringify(OUT));\n")
    out = subprocess.run(["node", str(f)], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


def same(a, b, tol=1e-5):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k], tol) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return abs(a - b) <= tol
    return a == b


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    assets = make_assets()
    root = tmp_path_factory.mktemp("proj") / "projects" / "trial"
    root.mkdir(parents=True)
    (root / "story.yaml").write_text(draft_manifest(GeoClusterer().cluster(assets, None), assets, "Trial", "trial", "/media").dump_yaml())
    man = ProjectManifest.load(root)
    return SU.build_setup_data(root, man, assets, GeoClusterer().cluster(assets, man), {}, VOICE_FILES, Path("/voice"))


def py_out(rows, items):
    ch, dr = SU.ranges_to_setup(rows, items)
    return {"chapters": ch, "dropped": dr}


# ------------------------------------------------------------------------------------------------ chapter operations

SCENARIO = """
let it = suClone(D.chapters.items);
emit("start", suChaptersOut(ROWS, it));
let merged = suMerge(it, "cluster_1", 1);
emit("merged_items", merged.map(x => [x.id, x.lo, x.hi, x.origin, x.kind]));
emit("merged", suChaptersOut(ROWS, merged));
let split = suSplit(ROWS, it, "cluster_3", 18);
emit("split_items", split.map(x => [x.id, x.name, x.lo, x.hi, x.origin]));
emit("split", suChaptersOut(ROWS, split));
emit("dropped", suChaptersOut(ROWS, suDrop(it, "cluster_2")));
emit("moved", suChaptersOut(ROWS, suMove(it, "cluster_1", 1)));
let combo = suRename(suMove(suDrop(suSplit(ROWS, suMerge(it, "cluster_1", 1), "cluster_3", 18), "cluster_4"), "cluster_3", -1), "cluster_1", "Day one");
emit("combo_items", combo.map(x => [x.id, x.name, x.lo, x.hi, x.kind]));
emit("combo", suChaptersOut(ROWS, combo));
"""


@pytest.fixture(scope="module")
def scenario(tmp_path_factory, data):
    return run_js(tmp_path_factory.mktemp("su"), data, SCENARIO)


def test_the_pages_chapter_output_equals_the_python_reference(scenario, data):
    rows, items = data["assets"], data["chapters"]["items"]
    assert same(scenario["start"], py_out(rows, items))
    merged = [dict(items[0], hi=items[1]["hi"], origin=["cluster_1", "cluster_2"]), items[2], items[3]]
    assert same(scenario["merged"], py_out(rows, merged))
    assert scenario["merged_items"][0] == ["cluster_1", 0, 15, ["cluster_1", "cluster_2"], "chapter"] and len(scenario["merged_items"]) == 3
    second = {"id": "cluster_3_b", "name": items[2]["name"] + " (2)", "lo": 18, "hi": 23, "kind": "chapter", "kicker": "", "origin": ["cluster_3"], "orig": None}
    assert same(scenario["split"], py_out(rows, [items[0], items[1], dict(items[2], hi=18), second, items[3]]))
    assert [x[0] for x in scenario["split_items"]] == ["cluster_1", "cluster_2", "cluster_3", "cluster_3_b", "cluster_4"]
    assert [d["assets"] for d in scenario["dropped"]["dropped"]] == [[f"b{i}.jpg" for i in range(6)]]
    assert same(scenario["dropped"], py_out(rows, [items[0], dict(items[1], kind="dropped"), items[2], items[3]]))
    assert same(scenario["moved"], py_out(rows, [items[1], items[0], items[2], items[3]]))


def test_a_combination_of_edits_covers_every_asset_exactly_once(scenario, data):
    rows = data["assets"]
    c = scenario["combo_items"]
    assert [(x[0], x[1] if x[0] == "cluster_1" else None, x[4]) for x in c] == [("cluster_3", None, "chapter"), ("cluster_1", "Day one", "chapter"), ("cluster_3_b", None, "chapter"), ("cluster_4", None, "dropped")]
    ranges = sorted((x[2], x[3]) for x in c)
    assert ranges[0][0] == 0 and ranges[-1][1] == len(rows) and all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
    assert scenario["combo"]["dropped"][0]["assets"] == [r["id"] for r in rows[23:]]
    assert [x["id"] for x in scenario["combo"]["chapters"]] == ["cluster_3", "cluster_1", "cluster_3_b"]


def test_merge_follows_time_not_film_order_and_refuses_dropped_or_missing_neighbours(tmp_path, data):
    body = """
let it = suClone(D.chapters.items);
emit("first_earlier", suMergeCheck(it, "cluster_1", -1));
emit("last_later", suMergeCheck(it, "cluster_4", 1));
let moved = suMove(suMove(it, "cluster_2", 1), "cluster_2", 1);          // film order 1 3 4 2: cluster_2 is still the time neighbour of 1 and 3
emit("order", moved.map(x => x.id));
emit("check_after_move", suMergeCheck(moved, "cluster_1", 1));
emit("merged_order", suMerge(moved, "cluster_3", -1).map(x => [x.id, x.lo, x.hi]));
emit("next_dropped", suMergeCheck(suDrop(it, "cluster_2"), "cluster_1", 1));
emit("drop_last", suDropCheck(suDrop(suDrop(suDrop(it, "cluster_1"), "cluster_2"), "cluster_3"), "cluster_4"));
emit("gap", suMergeCheck(it.concat([{ id: "gap_x", name: "x", lo: 28, hi: 29, kind: "gap", origin: [] }]), "cluster_4", 1));
emit("restore", suRestore(suDrop(it, "cluster_2"), "cluster_2").map(x => x.kind));
emit("no_move", [suMoveCheck(it, "cluster_1", -1), suMoveCheck(it, "cluster_4", 1)]);
"""
    r = run_js(tmp_path, data, body)
    assert r["first_earlier"]["ok"] is False and "nothing comes before" in r["first_earlier"]["why"]
    assert r["last_later"]["ok"] is False
    assert r["order"] == ["cluster_1", "cluster_3", "cluster_4", "cluster_2"]
    assert r["check_after_move"] == {"ok": True, "other": "cluster_2"}
    assert r["merged_order"] == [["cluster_1", 0, 9], ["cluster_4", 23, 28], ["cluster_2", 9, 23]]      # the earlier one keeps its id and its place in the film
    assert r["next_dropped"]["ok"] is False and "restore it first" in r["next_dropped"]["why"]
    assert r["drop_last"]["ok"] is False and "at least one chapter" in r["drop_last"]["why"]
    assert r["gap"]["ok"] is False and "no chapter" in r["gap"]["why"]
    assert r["restore"] == ["chapter"] * 4
    assert [x["ok"] for x in r["no_move"]] == [False, False]


def test_split_snaps_to_the_first_asset_of_the_same_second_and_refuses_the_chapter_edges(tmp_path, data):
    rows = [dict(r) for r in data["assets"]]
    rows[5]["t"] = rows[4]["t"]                           # two assets taken in the same second
    body = """
let it = suClone(D.chapters.items);
emit("snap", [suSnap(ROWS, 5), suSnap(ROWS, 4), suSnap(ROWS, 6)]);
emit("at5", suSplitCheck(ROWS, it, "cluster_1", 5));
emit("at_lo", suSplitCheck(ROWS, it, "cluster_1", 0));
emit("at_hi", suSplitCheck(ROWS, it, "cluster_1", 9));
emit("other", suSplitCheck(ROWS, it, "cluster_1", 12));
let s = suSplit(ROWS, it, "cluster_1", 5);
emit("items", s.map(x => [x.id, x.lo, x.hi]));
emit("ids", suSplit(ROWS, s, "cluster_1", 2).map(x => x.id));
let dup = suClone(it); dup[0].lo = 4; dup[0].hi = 6;
emit("same_second_edge", suSplitCheck(ROWS, dup, "cluster_1", 5));
"""
    r = run_js(tmp_path, dict(data, assets=rows), body)
    assert r["snap"] == [4, 4, 6]
    assert r["at5"] == {"ok": True, "k": 4}
    assert r["at_lo"]["ok"] is False and r["at_hi"]["ok"] is False and r["other"]["ok"] is False
    assert r["items"][:3] == [["cluster_1", 0, 4], ["cluster_1_b", 4, 9], ["cluster_2", 9, 15]]
    assert r["ids"][:3] == ["cluster_1", "cluster_1_c", "cluster_1_b"]
    assert r["same_second_edge"]["ok"] is False and "same second" in r["same_second_edge"]["why"]


def test_a_chapter_nobody_cut_keeps_its_drafted_range_and_a_split_then_merge_restores_it(tmp_path, data):
    body = """
let it = suClone(D.chapters.items);
let back = suMerge(suSplit(ROWS, it, "cluster_1", 4), "cluster_1", 1);
emit("same", [suSpan(ROWS, it[0]), suSpan(ROWS, back[0])]);
emit("cut", suSpan(ROWS, suSplit(ROWS, it, "cluster_1", 4)[0]));
emit("edges", [suSpan(ROWS, { lo: 0, hi: 3, orig: null }), suSpan(ROWS, { lo: 20, hi: ROWS.length, orig: null })]);
"""
    r = run_js(tmp_path, data, body)
    o = data["chapters"]["items"][0]["orig"]
    assert r["same"][0] == r["same"][1] == {"start": o["start"], "end": o["end"]}
    rows = data["assets"]
    assert r["cut"]["start"] == o["start"] == SU.add_seconds(rows[0]["t"], -60)       # the draft pads the first asset by a minute, as the page does
    assert r["edges"][0] == {"start": SU.add_seconds(rows[0]["t"], -60), "end": rows[3]["t"]}
    assert r["edges"][1] == {"start": rows[20]["t"], "end": SU.add_seconds(rows[-1]["t"], 60)}


# ------------------------------------------------------------------------------------------------ the saved document against the real apply

def test_a_document_from_the_page_applies_and_the_clusterer_finds_the_chapters_the_page_drew(tmp_path, world, data):
    body = """
let it = suClone(D.chapters.items);
it = suRename(suMerge(it, "cluster_1", 1), "cluster_1", "The first day");
it = suSplit(ROWS, it, "cluster_3", 18, "Evening");
it = suDrop(it, "cluster_4");
it = suMove(it, "cluster_3", -1);
let st = suInitialState(D);
st.items = it; st.cameras[D.cameras[0].model] = "Jon"; st.cameras[D.cameras[1].model] = "Elin";
st.voice = { file: "a.wav", start: 0, end: 10 }; st.target = 330;
emit("doc", suDoc(st, D, "final", "2026-10-07T12:00:00Z"));
emit("problems", suProblems(st, D));
"""
    r = run_js(tmp_path, data, body)
    d = r["doc"]
    assert d["schema"] == SU.SCHEMA and d["state"] == "final" and d["page_state"]["items"]
    assert [c["id"] for c in d["chapters"]] == ["cluster_3", "cluster_1", "cluster_3_b"]
    assert [c["name"] for c in d["chapters"]][1:] == ["The first day", "Evening"]
    f = world["proj"] / "review" / "setup.json"
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(d))
    (world["voice"] / "a.wav").write_bytes((world["voice"] / "ref.wav").read_bytes())
    rep = SU.apply_setup(world["proj"], voice_dir=world["voice"])
    assert rep.applied, rep.summary()
    m = ProjectManifest.load(world["proj"])
    cl = GeoClusterer().cluster(make_assets(), m)
    by = {c.cluster_id: c.media_ids for c in cl}
    assert [c.cluster_id for c in cl] == ["cluster_3", "cluster_1", "cluster_3_b"]
    assert set(by["cluster_1"]) == {a.id for a in make_assets() if a.id[0] in "ab" or a.id == "av.mov"}
    assert by["cluster_3"] == ["c0.jpg", "c1.jpg", "c2.jpg"] and by["cluster_3_b"] == ["c3.jpg", "c4.jpg", "c5.jpg", "c6.jpg", "cv.mov"]
    assert not any(x.startswith("d") for ids in by.values() for x in ids)                      # the dropped chapter is out of every chapter and the film
    assert all(m.is_excluded(f"d{i}.jpg") for i in range(5))
    assert m.people == {CAM_A: "Jon", CAM_B: "Elin"} and m.cast == ["Jon", "Elin"] and m.target_duration_sec == 330.0
    assert m.voice["reference"] == "a.wav" and m.editorial.runtime_range == (330.0, 840.0)
    s = yaml.safe_load((world["proj"] / "story.yaml").read_text())
    assert [c["name"] for c in s["chapters"]][1:] == ["The first day", "Evening"]
    assert [c["card"]["kicker"] for c in s["chapters"]] == ["CHAPTER 1", "CHAPTER 2", "CHAPTER 3"]
    assert [p for p in r["problems"] if p["level"] == "error"] == []


def test_saved_state_comes_back_exactly_and_a_document_for_other_data_is_ignored(tmp_path, data):
    body = """
let st = suInitialState(D);
st.items = suSplit(ROWS, suDrop(st.items, "cluster_2"), "cluster_1", 4);
st.cameras[D.cameras[0].model] = "  Jon ";
st.voice = { file: "a.wav", start: 5, end: 15 }; st.target = 612; st.step = 2; st.touched.chapters = true;
const doc = suDoc(st, D, "draft", "t");
const back = suRestoreState(JSON.parse(JSON.stringify(doc)), D);
emit("same", JSON.stringify([back.items, back.voice, back.target, back.step, back.touched]) === JSON.stringify([st.items, st.voice, st.target, st.step, st.touched]));
emit("cam", back.cameras[D.cameras[0].model]);
const bad = JSON.parse(JSON.stringify(doc)); bad.page_state.items = [{ id: "x", lo: 0, hi: 9999, kind: "chapter" }];
emit("bad_items", suRestoreState(bad, D).items.length);
emit("no_state", suRestoreState({ schema: "movie-maker.setup" }, D).items.length);
emit("cam_doc", doc.cameras);
const other = JSON.parse(JSON.stringify(doc)); other.voice = { reference: "gone.wav", ref_start: 0, ref_end: 10 };
emit("gone_voice", suRestoreState(other, D).voice);
const none = JSON.parse(JSON.stringify(doc)); none.voice = null;
emit("no_voice", suRestoreState(none, D).voice);
"""
    r = run_js(tmp_path, data, body)
    assert r["same"] is True and r["cam"] == "Jon"
    assert r["bad_items"] == 4 and r["no_state"] == 4                                    # the drafted chapters
    assert r["cam_doc"][CAM_A] == "Jon" and r["cam_doc"][CAM_B] == ""                 # trimmed; an empty name is sent as "" (it removes a mapping)
    assert r["gone_voice"] is None and r["no_voice"] is None


# ------------------------------------------------------------------------------------------------ runtime, voice, problems

def test_the_pages_estimate_equals_the_python_estimate(tmp_path, data):
    c, parts = data["runtime"]["constants"], data["runtime"]["parts"]
    cases = [[{"id": "a", "n": 30, "shot": 78.0, "cap": 90.0}, {"id": "b", "n": 40, "shot": 104.0, "cap": 120.0}, {"id": "c", "n": 50, "shot": 130.0, "cap": 150.0}],
             [{"id": "a", "n": 10, "shot": 26.0, "cap": 30.0}, {"id": "b", "n": 80, "shot": 208.0, "cap": 240.0}],
             [{"id": "a", "n": 4, "shot": 10.4, "cap": 12.0}, {"id": "b", "n": 40, "shot": 104.0, "cap": 120.0}],
             [{"id": "a", "n": 0, "shot": 0.0, "cap": 0.0}, {"id": "b", "n": 30, "shot": 78.0, "cap": 90.0}]]
    targets = [300.0, 400.0, 200.0, 70.0, 900.0]
    body = f"const out = []; const cases = {json.dumps(cases)}; const targets = {json.dumps(targets)};\nfor (const r of cases) for (const t of targets) out.push(suEstimate(r, t, D.runtime.parts, D.runtime.constants));\nemit('est', out);"
    js_est = run_js(tmp_path, data, body)["est"]
    seen = set()
    k = 0
    for rows in cases:
        for t in targets:
            py, j = SU.estimate_runtime(rows, t, parts, c), js_est[k]
            k += 1
            assert j["verdict"] == py["verdict"] and [r["status"] for r in j["chapters"]] == [r["status"] for r in py["chapters"]]
            seen |= {r["status"] for r in j["chapters"]}
            for key in ("fixed_sec", "material_sec", "min_total_sec", "max_total_sec", "planned_sec"):
                assert abs(j[key] - py[key]) <= 0.11, (key, j[key], py[key])
            for a, b in zip(j["chapters"], py["chapters"]):
                assert abs(a["budget_sec"] - b["budget_sec"]) <= 0.11 and abs(a["words"] - b["words"]) <= 1 and abs(a["narration_sec"] - b["narration_sec"]) <= 0.11
    assert {"ok", "capacity", "floor", "thin", "empty"} <= seen          # the cases exercise every status


def test_runtime_rows_count_usable_shots_and_the_initial_estimate_equals_the_exports(tmp_path, data):
    body = """
emit("rows", suRuntimeRows(ROWS, D.chapters.items));
emit("est", suEstimateFor(suInitialState(D), D));
emit("none", suEstimateFor(suInitialState(D), Object.assign({}, D, { chapters: { editable: false, items: [] } })));
"""
    r = run_js(tmp_path, data, body)
    assert [x["n"] for x in r["rows"]] == [9, 6, 8, 5]                         # every asset is a usable shot (the 2 s clip is over the planner's 1.6 s minimum)
    assert r["none"] is None
    py = data["runtime"]["estimate"]
    assert r["est"]["verdict"] == py["verdict"] and abs(r["est"]["planned_sec"] - py["planned_sec"]) <= 0.11


def test_target_parsing_and_formatting(tmp_path, data):
    body = """
emit("p", ["7:30", "450", "7", "7.5", "90s", "8m", "8 min", "0:59", "abc", "", "1:5", "7:30:00"].map(suParseDur));
emit("f", [450, 59, 3600, 7200, 61.4].map(suFmtDur));
"""
    r = run_js(tmp_path, data, body)
    assert r["p"] == [450, 450, 420, 450, 90, 480, 480, 59, None, None, 65, None]
    assert r["f"] == ["7:30", "0:59", "60:00", "120:00", "1:01"]


def test_voice_flags_follow_the_chosen_stretch_and_the_problem_list_says_what_to_fix(tmp_path, data):
    body = """
const st = suInitialState(D);
emit("start", suProblems(st, D).map(p => [p.step, p.level]));
emit("dots_start", suStepDots(st, D));
st.voice = { file: "a.wav", start: 5, end: 15 };
emit("bad_window", suChosenFlags(D, st.voice).map(f => f.code));
st.voice = { file: "a.wav", start: 0, end: 10 };
emit("default_window", suChosenFlags(D, st.voice).map(f => f.code));
st.voice = { file: "a.wav", start: 0, end: 7 };
emit("early_cut", suChosenFlags(D, st.voice).map(f => f.code));
st.voice = { file: "b.wav", start: 0, end: 4 };
emit("whole_file", suChosenFlags(D, st.voice).map(f => f.code));
emit("voice_problem", suProblems(st, D).filter(p => p.step === 2).map(p => p.text));
st.items = st.items.map(i => i.id === "cluster_1" ? Object.assign({}, i, { name: "  " }) : i);
st.target = 20;
emit("errors", suProblems(st, D).filter(p => p.level === "error").map(p => p.step));
emit("dots", suStepDots(st, D));
emit("all_dropped", suDropCheck(suDrop(suDrop(suDrop(st.items, "cluster_2"), "cluster_3"), "cluster_4"), "cluster_1").ok);
st.target = 450; st.items = suRename(st.items, "cluster_1", "Same"); st.items = suRename(st.items, "cluster_2", "same");
emit("dupes", suProblems(st, D).filter(p => p.step === 0).map(p => p.text));
"""
    r = run_js(tmp_path, data, body)
    assert r["start"] == [[1, "warn"], [2, "warn"], [3, "warn"]]        # no camera named, no voice chosen, the 28 assets cannot reach 7:30
    assert r["dots_start"] == ["", "warn", "warn", "warn", ""]
    assert r["bad_window"] == ["clipped"] and r["default_window"] == [] and r["early_cut"] == [] and r["whole_file"] == ["too_short"]
    assert r["voice_problem"] == ["Voice sample: Too short"]
    assert sorted(set(r["errors"])) == [0, 3]
    assert r["dots"][0] == "warn" and r["dots"][3] == "warn" and r["all_dropped"] is False
    assert r["dupes"] == ['Two chapters are called "same".']


def test_film_details_step_state_document_and_problems(tmp_path, data, world):
    body = """
const st = suInitialState(D);
emit("initial", st.film);
st.film = { title: "  Island Memoir ", description: " One paragraph. ", date: "2025-05-24" };
st.touched.film = true;
const doc = suDoc(st, D, "final", "t");
emit("doc", doc.film);
emit("clean", suProblems(st, D).filter(p => p.step === 4));
emit("dot", suStepDots(st, D)[4]);
const back = suRestoreState(JSON.parse(JSON.stringify(doc)), D);
emit("restored", back.film);
const bad = suClone(st); bad.film = { title: " ", description: "x".repeat(2001), date: "24 Sep" };
emit("bad", suProblems(bad, D).filter(p => p.step === 4).map(p => [p.level, p.text]));
emit("bad_dot", suStepDots(bad, D)[4]);
const two = suClone(st); two.film.title = "a\\nb"; two.film.date = "2026-02-30";
emit("two", suProblems(two, D).filter(p => p.step === 4).length);
"""
    r = run_js(tmp_path, data, body)
    assert r["initial"] == {"title": "Trial", "description": "", "date": ""}
    assert r["doc"] == {"title": "Island Memoir", "description": "One paragraph.", "date": "2025-05-24"}
    assert r["clean"] == [] and r["dot"] == "ok" and r["restored"] == r["doc"]
    assert [p[0] for p in r["bad"]] == ["error"] * 3 and "needs a title" in r["bad"][0][1] and r["bad_dot"] == "warn" and r["two"] == 2
    # the page's document applies: title, description and date land in story.yaml, the draft's opening card follows the title
    f = world["proj"] / "review" / "setup.json"
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps({"schema": SU.SCHEMA, "version": 1, "state": "final", "chapters": None, "dropped": [], "cameras": {}, "voice": None, "runtime": None, "film": r["doc"]}))
    rep = SU.apply_setup(world["proj"], voice_dir=world["voice"])
    s = yaml.safe_load((world["proj"] / "story.yaml").read_text())
    assert rep.applied and s["title"] == "Island Memoir" and s["description"] == "One paragraph." and s["date"] == "2025-05-24"
    assert s["opening_card"]["title"] == "Island Memoir"
    m = ProjectManifest.load(world["proj"])
    assert m.description == "One paragraph." and m.date == "2025-05-24"


def test_initial_state_reads_what_the_story_already_holds(tmp_path, data):
    d = json.loads(json.dumps(data))
    d["voice"]["reference"], d["voice"]["ref_start"], d["voice"]["ref_end"] = "a.wav", 5.0, 14.5
    d["cameras"][0]["person"] = "Jon"
    r = run_js(tmp_path, d, "const st = suInitialState(D); emit('v', st.voice); emit('c', st.cameras); emit('t', st.target); emit('items', st.items.length);")
    assert r["v"] == {"file": "a.wav", "start": 5.0, "end": 14.5} and r["c"][d["cameras"][0]["model"]] == "Jon" and r["t"] == d["runtime"]["target"] and r["items"] == 4
    d["voice"]["reference"], d["voice"]["ref_start"], d["voice"]["ref_end"] = "b.wav", None, None
    assert run_js(tmp_path, d, "emit('v', suInitialState(D).voice)")["v"] == {"file": "b.wav", "start": 0, "end": 4}      # the default stretch of a short file is all of it
    d["voice"]["reference"] = "gone.wav"
    assert run_js(tmp_path, d, "emit('v', suInitialState(D).voice)")["v"] is None


def test_place_and_time_text(tmp_path, data):
    body = """
emit("p", [suPlace({ lat: 32.741, lon: -16.676 }), suPlace({ lat: -33.9, lon: 151.2 }), suPlace(null)]);
emit("t", [suStamp("2025-05-24T08:05:00"), suDay("2026-12-01T00:00:00"), suHm("2025-05-24T08:05:00"), suAddSec("2025-05-30T23:59:30", 45), suAddSec("2026-01-01T00:00:10", -60)]);
"""
    r = run_js(tmp_path, data, body)
    assert r["p"] == ["32.74° N, 16.68° W", "33.90° S, 151.20° E", ""]
    assert r["t"] == ["24 May 08:05", "1 Dec", "08:05", "2025-05-31T00:00:15", "2025-12-31T23:59:10"]


# ------------------------------------------------------------------------------------------------ the page itself

def test_setup_section_scripts_and_markers_are_in_the_page_and_the_review_script_stands_down():
    s = PAGE.read_text(encoding="utf-8")
    assert '<section id="setup" hidden></section>' in s and '<script src="setup.js"></script>' in s
    assert s.index('<script src="setup.js">') < s.index("/* ---- Setup state:") < s.index("/* ---- end Setup state ---- */") < s.index("/* ============================================================ helpers */")
    assert "const S = window.SETUP_ACTIVE ? null :" in s and "const FILM = (S && S.film) || null" in s
    assert "window.SETUP_ACTIVE = !!window.SETUP_DATA" in s
    assert "body.su-mode > :not(#setup):not(#toast):not(script)" in s


def test_setup_script_declares_no_name_the_review_script_also_declares():
    s = PAGE.read_text(encoding="utf-8")
    setup = s[s.index("/* ============================================================ setup mode"):s.index("/* ============================================================ helpers */")]
    review = s[s.index("/* ============================================================ helpers */"):]
    top = set(re.findall(r"^(?:const|let|function|async function)\s+([A-Za-z_$][\w$]*)", setup, re.M))
    clash = {n for n in top if re.search(rf"^(?:const|let|function|async function)\s+{re.escape(n)}\b", review, re.M)}
    assert top and not clash, clash
    assert all(n.startswith(("su", "SU_")) for n in top), sorted(n for n in top if not n.startswith(("su", "SU_")))


def test_setup_script_writes_only_setup_json_and_reads_only_known_files():
    s = PAGE.read_text(encoding="utf-8")
    setup = s[s.index("/* ============================================================ setup mode"):s.index("/* ============================================================ helpers */")]
    assert re.findall(r'writeFile\("([^"]+)"', setup) == ["setup.json"]
    assert set(re.findall(r'(?:readJson|getFileHandle)\("([^"]+)"', setup)) == {"setup.json", "setup_applied.json", "snapshot.js", "setup.js"}
