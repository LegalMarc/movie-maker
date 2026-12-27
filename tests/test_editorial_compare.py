"""Q4: compare two runs of the edit database (matching, moves, reasons, CLI, snapshot) and the page's split-player maths."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from test_editorial_fixtures import fake_transcriber, make_project

from src.editorial import compare as CP
from src.editorial import db as DB
from src.editorial.export import APP_FILE, export_review

PAGE = APP_FILE
HAS_NODE = shutil.which("node") is not None


# ------------------------------------------------------------------ synthetic runs

def shot(clip, asset, group, ord_, src_in=0.0, src_out=None, dur=2.0, mtype="video", reasons=None, decision=True, extra=None, scores=None, tl_in=None):
    if src_out is None:
        src_out = src_in + dur if mtype == "video" else dur
    d = {"scores": scores or {}, "reasons": reasons or [], "matched_sentence": None, "moment_exempt": False, "pinned": False}
    ex = dict(extra or {})
    return {"clip_id": clip, "asset_id": asset, "group_id": group, "ord": ord_, "src_in": src_in, "src_out": src_out, "duration": dur, "media_type": mtype,
            "decision": d if decision else None, "extra": ex, "tl_in": float(ord_) * 3 if tl_in is None else tl_in, "scores": scores or {}, "reasons": reasons or []}


def add_run(conn, run_id, built_at, shots, chapters=None, kind="render", sentences=None, library=None, notes=None, duration=None, label=None):
    groups = []
    for s in shots:
        if s["group_id"] not in groups:
            groups.append(s["group_id"])
    conn.execute("INSERT INTO runs(run_id,label,kind,duration_sec,shot_count,created_at,built_at,is_current,notes_json) VALUES (?,?,?,?,?,?,?,0,?)",
                 (run_id, label or run_id, kind, duration if duration is not None else float(len(shots)) * 2, len(shots), built_at, built_at, DB.jdump(notes) if notes else None))
    for n, g in enumerate(chapters or groups):
        conn.execute("INSERT INTO chapters(run_id,chapter_id,ord,kind,title,tl_start,tl_end) VALUES (?,?,?,?,?,?,?)",
                     (run_id, g, n, "cold_open" if g == "cold_open" else "chapter", f"Title {g}", n * 100.0, n * 100.0 + 50.0))
    for s in shots:
        conn.execute("INSERT INTO shots(run_id,clip_id,ord,group_id,asset_id,media_type,src_in,src_out,tl_in,tl_out,duration,reasons,scores,decision_json,extra) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (run_id, s["clip_id"], s["ord"], s["group_id"], s["asset_id"], s["media_type"], s["src_in"], s["src_out"], s["tl_in"], s["tl_in"] + s["duration"], s["duration"],
                      DB.jdump(s["reasons"]), DB.jdump(s["scores"]), DB.jdump(s["decision"]) if s["decision"] else None, DB.jdump(s["extra"])))
    for g, texts in (sentences or {}).items():
        for i, t in enumerate(texts):
            conn.execute("INSERT INTO sentences(run_id,chapter_id,idx,text) VALUES (?,?,?,?)", (run_id, g, i, t))
    for aid, (status, reason) in (library or {}).items():
        conn.execute("INSERT INTO library(run_id,asset_id,status,reason) VALUES (?,?,?,?)", (run_id, aid, status, reason))


@pytest.fixture
def conn(tmp_path):
    c = DB.connect(tmp_path / "edit.sqlite")
    yield c
    c.close()


def by_asset(diff, kind=None):
    return {c["asset"]: c for c in diff["changes"] if kind is None or kind in c["kinds"]}


def chain(group, assets, start=0):
    return [shot(f"{group}_{a}", a, group, start + i, mtype="photo", dur=2.0) for i, a in enumerate(assets)]


T1, T2 = "2026-10-04T10:00:00+00:00", "2026-10-06T10:00:00+00:00"


# ------------------------------------------------------------------ matching and moves

def test_one_insertion_does_not_mark_everything_after_it_as_moved(conn):
    add_run(conn, "r1", T1, chain("ch1", ["a", "b", "c", "d", "e"]))
    add_run(conn, "r2", T2, chain("ch1", ["a", "b", "NEW", "c", "d", "e"]))
    d = CP.compare_runs(conn, "r1", "r2")
    assert d["totals"]["added"] == 1 and d["totals"]["moved"] == 0 and d["totals"]["removed"] == 0 and d["totals"]["unchanged"] == 5
    assert list(by_asset(d)) == ["NEW"]


def test_one_removal_does_not_cascade_either(conn):
    add_run(conn, "r1", T1, chain("ch1", list("abcdef")))
    add_run(conn, "r2", T2, chain("ch1", list("abdef")))
    d = CP.compare_runs(conn, "r1", "r2")
    assert (d["totals"]["removed"], d["totals"]["moved"], d["totals"]["added"]) == (1, 0, 0)


def test_only_the_shot_that_jumped_is_reported_as_moved(conn):
    add_run(conn, "r1", T1, chain("ch1", list("abcdef")))
    add_run(conn, "r2", T2, chain("ch1", list("acdefb")))     # b jumped to the end
    d = CP.compare_runs(conn, "r1", "r2")
    assert list(by_asset(d, "moved")) == ["b"] and d["totals"]["unchanged"] == 5
    assert "place 2 of 6 became 6 of 6" in by_asset(d)["b"]["detail"]


def test_a_chapter_change_is_a_move_and_counts_in_both_chapters(conn):
    add_run(conn, "r1", T1, chain("ch1", ["a", "b"]) + chain("ch2", ["x", "y"], 2))
    add_run(conn, "r2", T2, chain("ch1", ["a"]) + chain("ch2", ["b", "x", "y"], 1))
    d = CP.compare_runs(conn, "r1", "r2")
    ch = {c["id"]: c for c in d["chapters"]}
    assert list(by_asset(d, "moved")) == ["b"]
    assert by_asset(d)["b"]["a"]["chapter"] == "ch1" and by_asset(d)["b"]["b"]["chapter"] == "ch2"
    assert ch["ch2"]["moved"] == 1 and ch["ch1"]["moved_out"] == 1 and ch["ch1"]["moved"] == 0
    assert (ch["ch1"]["a_shots"], ch["ch1"]["b_shots"], ch["ch2"]["a_shots"], ch["ch2"]["b_shots"]) == (2, 1, 2, 3)


def test_a_duplicated_asset_is_matched_by_source_range_not_by_order(conn):
    a = [shot("a1", "X", "ch1", 0, src_in=0.0, dur=3.0), shot("a2", "Y", "ch1", 1), shot("a3", "X", "ch1", 2, src_in=10.0, dur=3.0)]
    b = [shot("b1", "X", "ch1", 0, src_in=10.0, dur=3.0), shot("b2", "Y", "ch1", 1), shot("b3", "X", "ch1", 2, src_in=0.0, dur=3.0)]   # the two uses traded places
    add_run(conn, "r1", T1, a)
    add_run(conn, "r2", T2, b)
    pairs, removed, added = CP.match_shots(CP.load_run(conn, "r1")["shots"], CP.load_run(conn, "r2")["shots"])
    assert sorted((i, j) for i, j, _ in pairs) == [(0, 2), (1, 1), (2, 0)] and not removed and not added
    d = CP.compare_runs(conn, "r1", "r2")
    assert d["totals"]["retrimmed"] == 0, "the matched uses have the same source range, only their places differ"
    assert d["totals"]["moved"] >= 1


def test_a_duplicated_photo_is_matched_inside_its_own_chapter(conn):
    add_run(conn, "r1", T1, chain("ch1", ["P", "q"]) + chain("ch2", ["P", "r"], 2))
    add_run(conn, "r2", T2, chain("ch1", ["P", "q"]) + chain("ch2", ["P", "r"], 2))
    d = CP.compare_runs(conn, "r1", "r2")
    assert d["totals"]["unchanged"] == 4 and not d["changes"]


def test_overlap_is_required_to_match_two_uses_of_one_clip(conn):
    # two uses on each side with disjoint ranges that pair up one to one are two retrims, not two removals plus two additions
    add_run(conn, "r1", T1, [shot("a1", "X", "ch1", 0, src_in=0.0, dur=2.0)])
    add_run(conn, "r2", T2, [shot("b1", "X", "ch1", 0, src_in=20.0, dur=2.0)])
    d = CP.compare_runs(conn, "r1", "r2")
    assert d["totals"]["retrimmed"] == 1 and d["totals"]["added"] == 0 and "different part of the same clip" in d["changes"][0]["detail"]
    # two leftovers on one side stay unmatched: it is not clear which belongs to which
    add_run(conn, "r3", "2026-10-07T10:00:00+00:00", [shot("c1", "X", "ch1", 0, src_in=20.0, dur=2.0), shot("c2", "X", "ch1", 1, src_in=40.0, dur=2.0)])
    d = CP.compare_runs(conn, "r1", "r3")
    assert d["totals"]["added"] == 2 and d["totals"]["removed"] == 1 and d["totals"]["retrimmed"] == 0


def test_retrim_tolerance_and_duration(conn):
    add_run(conn, "r1", T1, [shot("a", "A", "ch1", 0, src_in=1.0, dur=3.0), shot("b", "B", "ch1", 1, src_in=1.0, dur=3.0), shot("c", "C", "ch1", 2, mtype="photo", dur=3.0),
                             shot("d", "D", "ch1", 3, mtype="photo", dur=3.0)])
    add_run(conn, "r2", T2, [shot("a", "A", "ch1", 0, src_in=1.1, dur=3.1), shot("b", "B", "ch1", 1, src_in=2.0, dur=3.0), shot("c", "C", "ch1", 2, mtype="photo", dur=3.1),
                             shot("d", "D", "ch1", 3, mtype="photo", dur=4.5)])
    d = CP.compare_runs(conn, "r1", "r2")
    assert list(by_asset(d, "retrimmed")) == ["B", "D"], "0.1 s is inside the tolerance, a shifted source or a 1.5 s longer photo is not"
    assert "source 1.0 to 4.0 s became 2.0 to 5.0 s" in by_asset(d)["B"]["detail"] and "length 3.0 s became 4.5 s" in by_asset(d)["D"]["detail"]


def test_chapter_summary_counts_and_runtime(conn):
    add_run(conn, "r1", T1, chain("ch1", ["a", "b"]) + chain("ch2", ["x"], 2), duration=100.0)
    add_run(conn, "r2", T2, chain("ch1", ["a", "n1", "n2"]) + chain("ch2", ["x"], 3), duration=112.5)
    d = CP.compare_runs(conn, "r1", "r2")
    ch = {c["id"]: c for c in d["chapters"]}
    assert (ch["ch1"]["added"], ch["ch1"]["removed"], ch["ch1"]["unchanged"]) == (2, 1, 1) and ch["ch2"]["unchanged"] == 1
    assert d["totals"]["runtime_delta"] == pytest.approx(12.5) and ch["ch1"]["delta"] == 0 and [c["id"] for c in d["chapters"]] == ["ch1", "ch2"]
    assert "2 added, 1 removed, 0 moved, 0 retrimmed, 2 unchanged" in CP.render_text(d)


def test_lcs_align_is_a_longest_common_subsequence_with_a_fixed_tie_break():
    assert CP.lcs_align(list("abcde"), list("acbde")) == [(0, 0), (2, 1), (3, 3), (4, 4)]
    assert CP.lcs_align([], list("ab")) == [] and CP.lcs_keep(list("abc"), list("abc")) == set("abc")


# ------------------------------------------------------------------ reasons

def _decide(conn, aid, field, value, ts, by="owner"):
    conn.execute("INSERT OR REPLACE INTO decisions(target_kind,target_id,field,value,author,updated_at) VALUES ('asset',?,?,?,?,?)", (aid, field, DB.jdump(value), by, ts))


def test_removed_shot_gets_a_human_decision_then_the_library_status_then_no_recorded_reason(conn):
    add_run(conn, "r1", T1, chain("ch1", ["nev", "jun", "mom", "gone", "late", "keep"]))
    add_run(conn, "r2", T2, chain("ch1", ["keep"]), library={"nev": ("unused", "kept by every gate"), "jun": ("junk", "excluded as junk: a sign"), "mom": ("moment", "same moment as keep"),
                                                          "late": ("unused", "kept by every gate, but the planner chose other footage")})
    _decide(conn, "nev", "never", True, "2026-10-05T08:00:00+00:00")
    _decide(conn, "late", "never", True, "2026-10-09T08:00:00+00:00")     # after run r2 was built: cannot explain it
    d = CP.compare_runs(conn, "r1", "r2")
    c = by_asset(d)
    assert c["nev"]["reasons"][0] == {"source": "human", "code": "never", "text": "never use (owner, 2026-10-05)"}
    assert c["jun"]["reasons"][0]["source"] == "library" and c["jun"]["reasons"][0]["status"] == "junk" and "a sign" in c["jun"]["why"]
    assert c["mom"]["reasons"][0]["status"] == "moment"
    assert all(r["source"] != "human" for r in c["late"]["reasons"]), "a decision recorded after the newer run was built is not offered as its cause"
    assert c["gone"]["reasons"] == [{"source": "none", "code": "none", "text": "no recorded reason"}] and c["gone"]["why"] == "no recorded reason"


def test_a_rendered_run_borrows_the_focus_gate_of_the_plan_before_it(conn):
    add_run(conn, "r1", T1, chain("ch1", ["blur", "x"]))
    add_run(conn, "plan", "2026-10-05T10:00:00+00:00", chain("ch1", ["x"]), kind="plan", label="v6 plan", notes={"focus_out": ["blur"], "never": []})
    add_run(conn, "r2", T2, chain("ch1", ["x"]))
    d = CP.compare_runs(conn, "r1", "r2")
    r = by_asset(d)["blur"]["reasons"]
    assert r[0]["status"] == "out_of_focus" and "focus gate of the plan v6 plan" in r[0]["text"]


def test_added_shot_carries_the_planners_reasons_and_the_earlier_library_status(conn):
    add_run(conn, "r1", T1, chain("ch1", ["a"]), library={"n": ("near_duplicate", "near-duplicate of a")})
    add_run(conn, "r2", T2, chain("ch1", ["a"]) + [shot("c_n", "n", "ch1", 1, mtype="photo", reasons=["4.3 star rating", "in focus: 1.2 times its camera's median", "secondary camera, below its share band",
                                                                                                    "under “We landed.”: clouds: label cloudy"],
                                                 extra={"matched_sentence": "We landed."})],
            sentences={"ch1": ["We landed."]})
    d = CP.compare_runs(conn, "r1", "r2")
    r = by_asset(d)["n"]["reasons"]
    codes = [x["code"] for x in r]
    lib = next(x for x in r if x["source"] == "library")
    assert codes[:4] == ["rating", "focus", "camera_band", "sync"] and lib["status"] == "near_duplicate" and "in the earlier cut it was out" in lib["text"]
    assert any(x["code"] == "sentence_added" for x in r), "the sentence it sits under is new in this chapter"


def test_a_shot_without_a_planner_decision_has_no_reasons_made_up(conn):
    add_run(conn, "r1", T1, chain("ch1", ["a"]))
    add_run(conn, "r2", T2, chain("ch1", ["a"]) + [shot("c_n", "n", "ch1", 1, mtype="photo", decision=False, reasons=["derived text that is not a reason"])])
    assert by_asset(CP.compare_runs(conn, "r1", "r2"))["n"]["why"] == "no recorded reason"


def test_moved_and_retrimmed_reasons_use_human_decisions_and_the_plan(conn):
    add_run(conn, "r1", T1, chain("ch1", ["m"]) + [shot("v", "V", "ch2", 1, src_in=0.0, dur=4.0), shot("h", "H", "ch2", 2, mtype="photo", dur=2.0)])
    add_run(conn, "r2", T2, chain("ch2", ["m"], 0) + [shot("v", "V", "ch2", 1, src_in=1.0, dur=3.0), shot("h", "H", "ch2", 2, mtype="photo", dur=5.0, scores={"hold": 0.8},
                                                                                                         reasons=["held longer: it earned the time"])])
    _decide(conn, "m", "group", "ch2", "2026-10-05T08:00:00+00:00")
    _decide(conn, "V", "slice", [1.0, 4.0], "2026-10-05T08:00:00+00:00")
    d = CP.compare_runs(conn, "r1", "r2")
    c = by_asset(d)
    assert c["m"]["reasons"][0]["text"] == "you moved it to this chapter (owner, 2026-10-05)"
    assert c["V"]["reasons"][0]["text"] == "your trim 1.0 to 4.0 s (owner, 2026-10-05)"
    assert c["H"]["reasons"][0]["code"] == "pacing" and c["H"]["why"] == "held longer: it earned the time"


def test_narration_changes_per_chapter_and_the_removed_sentence_reason(conn):
    s1 = {"ch1": ["We landed.", "It rained.", "We left."]}
    s2 = {"ch1": ["We landed.", "It poured all day.", "We left.", "A new ending."]}
    a = chain("ch1", ["a"])
    gone = shot("c_g", "g", "ch1", 1, mtype="photo", extra={"matched_sentence": "It rained."})
    add_run(conn, "r1", T1, a + [gone], sentences=s1)
    add_run(conn, "r2", T2, a, sentences=s2)
    d = CP.compare_runs(conn, "r1", "r2")
    n = d["chapters"][0]["narration"]
    assert n["changed"] == [["It rained.", "It poured all day."]] and n["added"] == ["A new ending."] and n["removed"] == [] and n["same"] == 2
    assert by_asset(d)["g"]["reasons"][0]["code"] == "sentence_removed"
    assert "narration changes" in CP.render_text(d)


def test_script_is_split_into_sentences_when_the_run_has_no_sentence_rows(conn):
    add_run(conn, "r1", T1, chain("ch1", ["a"]))
    add_run(conn, "r2", T2, chain("ch1", ["a"]))
    conn.execute("UPDATE chapters SET script='One. Two [pause 1s] words! Three?' WHERE run_id='r1'")
    conn.execute("UPDATE chapters SET script='One. Two words! Four?' WHERE run_id='r2'")
    n = CP.compare_runs(conn, "r1", "r2")["chapters"][0]["narration"]
    assert n["changed"] == [["Three?", "Four?"]] and n["same"] == 2


def test_runs_resolve_by_id_label_or_suffix_and_previous_run_follows_build_order(conn):
    add_run(conn, "proj_v5", T1, chain("c", ["a"]), label="Forty")
    add_run(conn, "proj_v6_plan", "2026-10-05T10:00:00+00:00", chain("c", ["a"]), kind="plan", label="v6 plan")
    add_run(conn, "proj_v6", T2, chain("c", ["a"]), label="v6 render")
    assert CP.resolve_run(conn, "proj_v5") == "proj_v5" and CP.resolve_run(conn, "v6 plan") == "proj_v6_plan" and CP.resolve_run(conn, "v6") == "proj_v6"
    with pytest.raises(KeyError, match="unknown run"):
        CP.resolve_run(conn, "nope")
    assert CP.previous_run_id(conn, "proj_v6") == "proj_v5", "a render is compared with the render before it, not with the plan it was made from"
    assert CP.previous_run_id(conn, "proj_v6", same_kind=False) == "proj_v6_plan" and CP.previous_run_id(conn, "proj_v5") is None
    assert CP.previous_run_id(conn, "proj_v6_plan") == "proj_v5", "no earlier plan: the nearest earlier run of any kind"
    with pytest.raises(KeyError, match="unknown run"):
        CP.compare_runs(conn, "proj_v5", "nope")


# ------------------------------------------------------------------ CLI

def _cli_project(tmp_path):
    proj = tmp_path / "projects" / "demo"
    proj.mkdir(parents=True)
    c = DB.connect(DB.db_path(proj))
    add_run(c, "r1", T1, chain("ch1", ["a", "b"]), label="first")
    add_run(c, "r2", T2, chain("ch1", ["a", "z"]), label="second")
    c.execute("UPDATE runs SET is_current=1 WHERE run_id='r2'")
    c.close()
    return proj


def test_cli_prints_text_and_json_and_defaults_to_current_against_previous(tmp_path):
    from typer.testing import CliRunner

    from src.editorial.cli import review_app
    proj = _cli_project(tmp_path)
    out = CliRunner().invoke(review_app, ["compare", "--project", str(proj), "--a", "r1", "--b", "second"])
    assert out.exit_code == 0, out.output
    assert "first (render" in out.output and "1 added, 1 removed, 0 moved, 0 retrimmed, 1 unchanged" in out.output and "no recorded reason" in out.output
    js = CliRunner().invoke(review_app, ["compare", "--project", str(proj), "--json"])
    assert js.exit_code == 0, js.output
    doc = json.loads(js.output)
    assert doc["schema"] == "movie-maker.run-compare" and doc["a"]["id"] == "r1" and doc["b"]["id"] == "r2" and doc["totals"]["added"] == 1
    bad = CliRunner().invoke(review_app, ["compare", "--project", str(proj), "--a", "nope"])
    assert bad.exit_code != 0 and "unknown run" in bad.output
    first = CliRunner().invoke(review_app, ["compare", "--project", str(proj), "--b", "r1"])
    assert first.exit_code != 0 and "first run" in first.output


# ------------------------------------------------------------------ snapshot at export

@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_export_puts_the_previous_diff_and_the_run_list_in_the_snapshot(tmp_path, monkeypatch):
    from src.curate import dedupe
    from src.editorial import build as B
    monkeypatch.setattr(dedupe, "filter_assets", lambda assets, **k: (list(assets), dedupe.CurationReport(total=len(assets), kept=len(assets))))
    paths = make_project(tmp_path, with_media=True)
    for rid, label in (("demo_v1", "first cut"), ("demo_v2", "second cut")):
        B.build_project(paths["project"], storyboard=paths["storyboard"], render=paths["render"], run_id=rid, label=label,
                        transcribe_fn=fake_transcriber({"vo_ch1_00000000.wav": [(0.0, 0.4, "We")]}), scan_manifest=tmp_path / "none.json", read_ratings=False, say=lambda m: None)
    export_review(paths["project"], proxies=False, library=False, film=False, say=lambda m: None)
    out = paths["project"] / "review"
    snaps = json.loads((out / "snapshot.js").read_text().split("window.REVIEW_SNAPSHOTS = ")[1].split(";\nwindow.REVIEW_CURRENT")[0])
    first, second = snaps["demo_v1"], snaps["demo_v2"]
    assert "compare" not in first, "nothing before the first run"
    c = second["compare"]
    assert c["schema"] == "movie-maker.run-compare" and (c["a"]["id"], c["b"]["id"]) == ("demo_v1", "demo_v2") and c["totals"]["unchanged"] == 5 and not c["changes"]
    assert [r["id"] for r in second["runs"]] == ["demo_v1", "demo_v2"] and all(r["film"] is False for r in second["runs"])
    assert json.loads((out / "snapshot.json").read_text())["compare"]["b"]["id"] == "demo_v2", "snapshot.json is the current run's, with its diff"


# ------------------------------------------------------------------ the page

def test_page_has_the_compare_tab_and_keeps_its_code_apart():
    s = PAGE.read_text(encoding="utf-8")
    assert 'data-tab="compare"' in s and '<section id="viewCmp" hidden></section>' in s and "cmpShowTab(t)" in s and "cmpInit();" in s
    assert "/* ---- Compare: pure helpers" in s and "/* ---- end compare helpers */" in s
    ui = s[s.index("/* ---- end compare helpers */"):s.index("/* ============================================================ tabs + init */")]
    assert "muted = cmp.sound" in ui and 'cmp.sound = "a"' in ui, "one side has the sound, B is muted by default"
    assert "if (!fa || !fb)" in ui, "a plan (no film) gets the list only"
    assert "movie-maker review compare --project" in ui, "a pair the page cannot work out offers the command line"


def _node_block():
    s = PAGE.read_text(encoding="utf-8")
    return s[s.index("/* ---- Compare: pure helpers"):s.index("/* ---- end compare helpers */")]


def _run_node(tmp_path, body):
    f = tmp_path / "t.js"
    f.write_text(_node_block() + "\n" + body)
    run = subprocess.run(["node", str(f)], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(not HAS_NODE, reason="node not installed")
def test_split_player_seek_maths_under_node(tmp_path):
    r = _run_node(tmp_path, r"""
const ch = { a_start: 100, a_end: 140, b_start: 80, b_end: 130 };           // the chapter starts at a different time in each film, and is longer in B... or shorter
const w = cmpWindows(ch);
const out = { w, none: cmpWindows(null), noWin: cmpWindows({ a_start: 5, a_end: 5, b_start: null, b_end: 9 }) };
out.start = cmpSeekTargets(w, 0);
out.mid = cmpSeekTargets(w, 12.5);
out.past = cmpSeekTargets(w, 45);            // A's chapter is 40 s: it holds at its end while B (50 s) keeps going
out.neg = cmpSeekTargets(w, -3);
out.onlyB = cmpSeekTargets({ a: null, b: { start: 10, end: 20 } }, 4);
out.rel = [cmpRel(100, w.a), cmpRel(120, w.a), cmpRel(99, w.a), cmpRel(500, w.a), cmpRel(1, null)];
out.end = [cmpAtEnd(139.97, w.a), cmpAtEnd(139.9, w.a), cmpAtEnd(5, null)];
out.span = [cmpSpan(w), cmpSpan({ a: null, b: null }), cmpSpan({ a: { start: 0, end: 3 }, b: null })];
out.shot = [cmpShotTime({ tl_in: 10 }), cmpShotTime(null), cmpShotTime({ tl_in: null })];
console.log(JSON.stringify(out));
""")
    assert r["w"] == {"a": {"start": 100, "end": 140}, "b": {"start": 80, "end": 130}} and r["none"] == {"a": None, "b": None}
    assert r["noWin"] == {"a": None, "b": None}, "an empty or open ended window is not playable"
    assert r["start"] == {"a": 100, "b": 80}, "each film starts at its own chapter start"
    assert r["mid"] == {"a": 112.5, "b": 92.5}
    assert r["past"] == {"a": 140, "b": 125}, "the shorter chapter holds on its last frame"
    assert r["neg"] == {"a": 100, "b": 80} and r["onlyB"] == {"a": None, "b": 14}
    assert r["rel"] == [0, 20, 0, 40, 0] and r["end"] == [True, False, True] and r["span"] == [50, 0, 3]
    assert r["shot"][0] == pytest.approx(10.04) and r["shot"][1:] == [None, None]


def _snapshot_of(run: dict, library=None, decisions=None, notes=None) -> dict:
    """The part of a page snapshot the diff reads, built from the same synthetic rows the Python side uses."""
    shots = [{"id": s["clip_id"], "ord": s["ord"], "group": s["group_id"], "asset": s["asset_id"], "type": s["media_type"], "src_in": s["src_in"], "src_out": s["src_out"],
              "tl_in": s["tl_in"], "dur": s["duration"], "reasons": s["reasons"], "scores": s["scores"], "planner_decision": bool(s["decision"]), "extra": s["extra"]} for s in run["shots"]]
    chapters = [{"id": c["id"], "ord": c["ord"], "kind": "chapter", "title": c["title"], "tl_start": c["start"], "tl_end": c["end"],
                 "sentences": [{"text": t} for t in c["sentences"]]} for c in run["chapters"]]
    return {"run": {"run_id": run["id"], "label": run["id"], "kind": "render", "duration_sec": run["duration"], "shot_count": len(shots), "built_at": run["built_at"], "notes": notes or {}},
            "shots": shots, "chapters": chapters, "library": library or [], "decisions": decisions or {"assets": {}}}


@pytest.mark.skipif(not HAS_NODE, reason="node not installed")
def test_the_page_diff_agrees_with_the_python_diff(tmp_path, conn):
    a = [shot("a1", "X", "ch1", 0, src_in=0.0, dur=3.0), shot("a2", "Y", "ch1", 1, mtype="photo"), shot("a3", "X", "ch1", 2, src_in=10.0, dur=3.0), shot("a4", "Z", "ch1", 3, mtype="photo"),
         shot("a5", "W", "ch2", 4, src_in=1.0, dur=3.0), shot("a6", "G", "ch2", 5, mtype="photo")]
    b = [shot("b0", "NEW", "ch1", 0, mtype="photo", reasons=["4.0 star rating", "under “Hello there.”: sky"], extra={"matched_sentence": "Hello there."}),
         shot("b1", "X", "ch1", 1, src_in=10.0, dur=3.0), shot("b2", "Y", "ch1", 2, mtype="photo", dur=4.0), shot("b3", "X", "ch1", 3, src_in=0.0, dur=3.0),
         shot("b5", "W", "ch2", 4, src_in=2.0, dur=2.0), shot("b4", "Z", "ch2", 5, mtype="photo")]
    chapters = lambda: [{"id": "ch1", "ord": 0, "title": "Title ch1", "start": 0.0, "end": 50.0, "sentences": ["One.", "Two."]}, {"id": "ch2", "ord": 1, "title": "Title ch2", "start": 100.0, "end": 150.0, "sentences": ["Three."]}]
    cb = chapters()
    cb[0]["sentences"] = ["One.", "Hello there.", "Two."]
    add_run(conn, "r1", T1, a, sentences={c["id"]: c["sentences"] for c in chapters()}, duration=60.0)
    add_run(conn, "r2", T2, b, sentences={c["id"]: c["sentences"] for c in cb}, duration=64.0, library={"G": ("junk", "excluded as junk: a sign")})
    _decide(conn, "G", "never", True, "2026-10-05T08:00:00+00:00")
    py = CP.compare_runs(conn, "r1", "r2")
    lib = [{"id": "G", "status": "junk", "reason": "excluded as junk: a sign"}]
    snap_a = _snapshot_of({"id": "r1", "built_at": T1, "duration": 60.0, "shots": a, "chapters": chapters()})
    snap_b = _snapshot_of({"id": "r2", "built_at": T2, "duration": 64.0, "shots": b, "chapters": cb}, library=lib)
    state = {"assets": {"G": {"never": True, "ts": {"never": "2026-10-05T08:00:00+00:00"}}}}
    (tmp_path / "a.json").write_text(json.dumps(snap_a))
    (tmp_path / "b.json").write_text(json.dumps(snap_b))
    (tmp_path / "s.json").write_text(json.dumps(state))
    js = _run_node(tmp_path, f"""
const fs = require("fs"), rd = f => JSON.parse(fs.readFileSync(f, "utf8"));
const d = cmpDiff(rd({json.dumps(str(tmp_path / 'a.json'))}), rd({json.dumps(str(tmp_path / 'b.json'))}), {{ state: rd({json.dumps(str(tmp_path / 's.json'))}), asOf: Date.parse({json.dumps(T2)}) }});
console.log(JSON.stringify(d));
""")

    def view(d):
        return {"totals": d["totals"], "chapters": [{k: c[k] for k in ("id", "added", "removed", "moved", "retrimmed", "unchanged", "moved_out", "narration")} for c in d["chapters"]],
                "changes": [(c["asset"], c["kinds"], c["detail"], [(r["source"], r["text"].replace("owner, ", "")) for r in c["reasons"]]) for c in d["changes"]]}   # the page's decisions carry no author
    vj, vp = view(js), view(py)
    assert vj["totals"] == vp["totals"] and vj["chapters"] == vp["chapters"]
    assert len(vj["changes"]) == len(vp["changes"])
    for x, y in zip(vj["changes"], vp["changes"]):
        assert x == y
    assert py["totals"]["added"] == 1 and py["totals"]["removed"] == 1 and py["totals"]["retrimmed"] >= 2 and py["totals"]["moved"] >= 1
    assert any(r["source"] == "human" for c in py["changes"] for r in c["reasons"]), "the never decision explains the removed photo"


# ------------------------------------------------------------------ the tab under a stub DOM (no browser needed)

STUB_DOM = r"""
class El {
  constructor() { this.innerHTML = ""; this.textContent = ""; this.hidden = false; this.value = ""; this.currentTime = 0; this.paused = true; this.muted = false; this.src = ""; this.handlers = {}; this.dataset = {}; }
  get options() { return [...this.innerHTML.matchAll(/<option value="([^"]*)"/g)].map(m => ({ value: m[1] })); }
  addEventListener(t, f) { (this.handlers[t] = this.handlers[t] || []).push(f); }
  play() { this.paused = false; return Promise.resolve(); } pause() { this.paused = true; } scrollIntoView() {} setAttribute() {}
}
const els = {}, $ = sel => els[sel] || (els[sel] = new El()), $$ = () => [], document = { activeElement: null };
globalThis.requestAnimationFrame = () => 1; globalThis.cancelAnimationFrame = () => {};
const toasts = [], toast = m => toasts.push(m), film = { vid: null }, audioEl = new El(), filmPause = () => {}, stopPlaying = () => {};
"""


def _tab_block():
    s = PAGE.read_text(encoding="utf-8")
    helpers = "\n".join(line for line in s.splitlines() if line.startswith(("const esc =", "const fmtT =")))
    return helpers + "\n" + s[s.index("/* ---- Compare: pure helpers"):s.index("/* ============================================================ tabs + init */")]


def _page_snaps():
    """Three snapshots in the page's shape: two renders with a film (their chapters start at different times) and a plan without one."""
    a = [shot("a1", "X", "ch1", 0, src_in=0.0, dur=3.0), shot("a2", "Y", "ch1", 1, mtype="photo"), shot("a3", "Z", "ch2", 2, mtype="photo")]
    b = [shot("b0", "NEW", "ch1", 0, mtype="photo", reasons=["4.0 star rating"]), shot("b1", "X", "ch1", 1, src_in=0.5, dur=3.0), shot("b3", "Z", "ch2", 2, mtype="photo")]

    def chapters(s0, e0, s1, e1):
        return [{"id": "ch1", "ord": 0, "title": "Arrival", "start": s0, "end": e0, "sentences": ["One."]}, {"id": "ch2", "ord": 1, "title": "Town", "start": s1, "end": e1, "sentences": ["Two."]}]
    t_plan = "2026-10-05T10:00:00+00:00"
    sa = _snapshot_of({"id": "v1", "built_at": T1, "duration": 200.0, "shots": a, "chapters": chapters(0.0, 50.0, 100.0, 150.0)})
    sb = _snapshot_of({"id": "v2", "built_at": T2, "duration": 190.0, "shots": b, "chapters": chapters(12.0, 40.0, 90.0, 130.0)})
    sp = _snapshot_of({"id": "plan", "built_at": t_plan, "duration": 190.0, "shots": b, "chapters": chapters(12.0, 40.0, 90.0, 130.0)})
    sp["run"]["kind"] = "plan"
    sa["film"], sb["film"] = {"src": "media/film/v1.mp4", "duration": 200.0}, {"src": "media/film/v2.mp4", "duration": 190.0}
    runs = [{"id": "v1", "label": "first", "kind": "render", "film": True, "built_at": T1}, {"id": "plan", "label": "plan", "kind": "plan", "film": False, "built_at": t_plan},
            {"id": "v2", "label": "second", "kind": "render", "film": True, "built_at": T2}]
    for sn, thumb in ((sa, "media/thumbs/a.jpg"), (sb, "media/thumbs/b.jpg"), (sp, "media/thumbs/p.jpg")):
        sn["project"], sn["runs"] = {"id": "demo"}, runs
        for sh in sn["shots"]:
            sh["thumb"] = thumb
    return {"v1": sa, "plan": sp, "v2": sb}


def _run_node_source(tmp_path, source):
    f = tmp_path / "ui.js"
    f.write_text(source)
    run = subprocess.run(["node", str(f)], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(not HAS_NODE, reason="node not installed")
def test_compare_tab_renders_and_the_split_player_follows_the_chapter_under_a_stub_dom(tmp_path):
    (tmp_path / "snaps.json").write_text(json.dumps(_page_snaps()))
    out = _run_node_source(tmp_path, STUB_DOM + f"""
const fs = require("fs"); const ALL = JSON.parse(fs.readFileSync({json.dumps(str(tmp_path / "snaps.json"))}, "utf8")); const S = ALL.v2;
""" + _tab_block() + r"""
const out = {};
cmpInit(); out.defaults = [cmp.a, cmp.b];                       // no precomputed diff: the render before this render, skipping the plan
renderCompare(); $("#cmpChap").innerHTML = $("#cmpPlayer").innerHTML;   // the stub has no DOM tree: give the select its options
out.src = $("#cmpSrc").textContent; out.summary = $("#cmpSummary").innerHTML; out.list = $("#cmpListWrap").innerHTML; out.player = $("#cmpPlayer").innerHTML;
out.vsrc = [cmp.vA.src, cmp.vB.src]; out.muted = [cmp.vA.muted, cmp.vB.muted]; out.wins = cmp.wins;
cmp.vA.handlers.loadedmetadata[0](); cmp.vB.handlers.loadedmetadata[0]();   // metadata arrives: each film jumps to its own chapter start
out.start = [cmp.vA.currentTime, cmp.vB.currentTime];
cmpToggle(); out.playing = [cmp.playing, cmp.vA.paused, cmp.vB.paused, $("#cmpPlay").textContent];
cmp.vA.currentTime = 12.0; cmp.vB.currentTime = 24.0; cmpTick();         // 12 s in: both still go
out.mid = [cmp.vA.paused, cmp.vB.paused, $("#cmpTime").textContent];
cmp.vA.currentTime = 39.99; cmp.vB.currentTime = 39.99; cmpTick();       // B's chapter (28 s, ends at 40) is over; A's (50 s) is not
out.shorter = [cmp.vA.paused, cmp.vB.paused, cmp.playing];
cmp.vA.currentTime = 49.98; cmpTick();                                   // now A ends too
out.ended = [cmp.vA.paused, cmp.vB.paused, cmp.playing, $("#cmpPlay").textContent];
cmpToggle(); out.restart = [cmp.vA.currentTime, cmp.vB.currentTime, cmp.playing];   // both finished: play starts the chapter again
cmpPause(); out.paused = [cmp.vA.paused, cmp.vB.paused, cmp.playing];
$("#cmpSound").handlers.click[0](); out.sound = [cmp.vA.muted, cmp.vB.muted, $("#cmpSound").textContent];
$("#cmpChap").handlers.change[0]({ target: { value: "ch2" } }); out.ch2 = [cmp.vA.currentTime, cmp.vB.currentTime];
cmpSeekChange(cmp.got.diff.changes.find(c => c.kinds.includes("retrimmed"))); out.trimSeek = [cmp.vA.currentTime, cmp.vB.currentTime, $("#cmpChap").value];
cmpSeekChange(cmp.got.diff.changes.find(c => c.kinds.includes("added"))); out.addedSeek = [cmp.vA.currentTime, cmp.vB.currentTime, $("#cmpChap").value];
// a plan has no film: the list only
cmp.a = "v1"; cmp.b = "plan"; cmpChanged(); out.plan = $("#cmpPlayer").innerHTML; out.planList = $("#cmpListWrap").innerHTML.length > 100; out.planVids = cmp.vA;
cmp.a = "v1"; cmp.b = "v1"; cmpChanged(); out.same = $("#cmpSummary").innerHTML;
// a precomputed diff is used as it is, labelled as the full one
ALL.v2.compare = cmpDiff(ALL.v1, ALL.v2, {}); cmp.a = "v1"; cmp.b = "v2"; cmpChanged(); out.fullSrc = $("#cmpSrc").textContent;
console.log(JSON.stringify(out));
""")
    assert out["defaults"] == ["v1", "v2"]
    assert out["vsrc"] == ["media/film/v1.mp4", "media/film/v2.mp4"] and out["muted"] == [False, True], "B is muted by default"
    assert out["wins"] == {"a": {"start": 0, "end": 50}, "b": {"start": 12, "end": 40}}
    assert out["start"] == [0, 12], "each film starts at its own chapter start"
    assert out["playing"] == [True, False, False, "❚❚"] and out["mid"] == [False, False, "0:12.0 / 0:50.0"]
    assert out["shorter"] == [False, True, True], "the shorter chapter holds on its last frame, the other keeps playing"
    assert out["ended"] == [True, True, False, "▶"]
    assert out["restart"] == [0, 12, True] and out["paused"] == [True, True, False]
    assert out["sound"] == [True, False, "Sound: B"]
    assert out["ch2"] == [100, 90], "another chapter: both jump to that chapter's start in their own film"
    assert out["trimSeek"][2] == "ch1" and out["trimSeek"][0] == pytest.approx(0.04) and out["trimSeek"][1] == pytest.approx(3.04), "a change plays at its own place in each film"
    assert out["addedSeek"][2] == "ch1" and out["addedSeek"][:2] == [0, pytest.approx(0.04)], "an added shot has no place in A: that film goes to the chapter start"
    assert "There is no film to play for plan" in out["plan"] and out["planList"] is True and out["planVids"] is None
    assert "Pick two different runs" in out["same"]
    assert out["src"].startswith("Worked out in the page") and out["fullSrc"].startswith("Full reasons")
    assert "NEW" in out["list"] and "Arrival" in out["summary"] and "4.0 star rating" in out["list"] and 'src="media/thumbs/b.jpg"' in out["list"] and "not in this run" in out["list"]
