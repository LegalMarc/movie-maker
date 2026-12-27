"""v7 versions: a version name for every run, which plans are superseded, the page the review opens on, `review runs`
(list, rename, forget), the clean label stored at build time, and the page's Versions control (its grouping and default
selection run under node)."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from test_editorial_compare import add_run, chain
from typer.testing import CliRunner

from src.editorial import db as DB
from src.editorial import versions as V
from src.editorial.cli import review_app
from src.editorial.export import APP_FILE

PAGE = APP_FILE
HAS_NODE = shutil.which("node") is not None


# ------------------------------------------------------------------ the version of a run

@pytest.mark.parametrize("run_id,label,kind,version,name", [
    ("sample_trip_directors_cut_v6", "v6 render", "render", "v6", "v6 film"),
    ("sample_trip_directors_cut_v6_1_plan", "Forty plan (iterate 20261008T062714-daa2)", "plan", "v6.1", "v6.1 plan"),
    ("sample_trip_v6_plan", "v6 plan", "plan", "v6", "v6 plan"),
    ("sample_trip_directors_cut_v5", "Forty", "render", "v5", "v5 film"),               # nothing says 5.1: v5 is all the data supports
    ("sample_trip_directors_cut_v5", "v5.1 film", "render", "v5.1", "v5.1 film"),        # a label that says 5.1 is more specific than the stem
    ("sample_trip_directors_cut_v5", "Forty v5.1", "render", "v5", "Forty v5.1"),        # prose that mentions a version never changes it (it is shown as written)
    ("sample_trip_directors_cut_v6", "keep v5 ending", "render", "v6", "keep v5 ending"),
    ("sample_trip_directors_cut_v6", "Jon likes v2 better", "render", "v6", "Jon likes v2 better"),
    ("sample_trip_directors_cut_v6", "v5.1 film", "render", "v6", "v6 film"),             # a version name for another major is ignored
    ("sample_trip_directors_cut_v6_1", "v6.2 film", "render", "v6.1", "v6.1 film"),     # and a stem that already has a minor keeps it
    ("sample_trip_directors_cut_v5", "V5.1 Film", "render", "v5.1", "v5.1 film"),        # case does not matter
    ("sample_trip_directors_cut_v5_plan", "Forty plan (iterate 20261008T060659-5c4a)", "plan", "v5", "v5 plan"),
    ("sample_trip_v6_r10", None, "plan", "v6 r10", "v6 r10 plan"),                       # a round tag stays as a word
    ("movie", "Forty", "render", "", "Forty film"),                                        # no version in the stem: the title
    ("sample_trip_directors_cut_v7", "", "render", "v7", "v7 film"),
])
def test_version_and_name_from_the_stem_and_label(run_id, label, kind, version, name):
    got = V.classify([{"run_id": run_id, "label": label, "kind": kind, "created_at": "2026-10-05T00:00:00+00:00", "built_at": "2026-10-05T00:00:00+00:00"}],
                     "Forty", project_id="sample_trip", exists=lambda p: True)[0]
    assert (got["version"], got["name"]) == (version, name)


def test_a_label_that_only_says_the_major_keeps_the_more_specific_stem():
    assert V.run_version("proj_v6_1", "v6 film").text == "v6.1"
    assert V.run_version("proj_v6", "v6.2 film").text == "v6.2"
    assert V.run_version("proj_v6", "no version here").text == "v6"


def test_prose_in_a_label_never_re_versions_a_run():
    for label in ("keep v5 ending", "Jon likes v2 better", "v5 ending, v6.3 music", "see v5.1 notes", "v5.1 but louder"):
        assert V.run_version("sample_v6", label).text == "v6", label
    assert V.run_version("sample_v5", "v5.1").text == "v5.1" and V.run_version("sample_v5", " V5.1 film ").text == "v5.1"
    assert V.run_version("sample_v5", "v5.1 plan").text == "v5.1" and V.run_version("sample_v5", "v5.1 render").text == "v5.1"
    assert V.run_version("sample_v5", "v6.1").text == "v5", "another major is ignored"
    assert V.run_version("sample_v5_r2", "v5.1").text == "v5.1 r2", "the round tag stays"
    assert V.run_version("sample_cut", "v5.1") is None, "a stem with no version takes none from a label"


def test_the_clean_label_stored_at_build_time_never_carries_the_iterate_timestamp():
    assert V.default_label("sample_trip_directors_cut_v6_1_plan", "plan", "Forty") == "v6.1 plan"
    assert V.default_label("sample_trip_directors_cut_v6", "render", "Forty") == "v6 film"
    assert V.default_label("film_plan", "plan", "Demo") == "Demo plan"
    for label in ("Forty plan (iterate 20261008T062714-daa2)", "Forty (iterate 20261008T060659-5c4a)", "Forty", "forty plan", ""):
        assert V.is_auto_label(label, "Forty"), label
    for label in ("v6 plan", "v5.1 film", "Jon's pick"):
        assert not V.is_auto_label(label, "Forty"), label


# ------------------------------------------------------------------ which plans are superseded

def _rows():
    """The real project's five runs (ids, kinds and times as in its edit database)."""
    def r(rid, label, kind, created, out=None):
        return {"run_id": rid, "label": label, "kind": kind, "created_at": created, "built_at": created, "output_path": out, "duration_sec": 450.0,
                "is_current": 1 if rid.endswith("v6_1_plan") else 0}
    return [r("sample_trip_directors_cut_v5", "Forty", "render", "2026-10-04T04:21:26-04:00", "/x/v5.mp4"),
            r("sample_trip_v6_plan", "v6 plan", "plan", "2026-10-04T12:41:45-04:00"),
            r("sample_trip_directors_cut_v6", "v6 render", "render", "2026-10-05T02:47:16-04:00", "/x/v6.mp4"),
            r("sample_trip_directors_cut_v5_plan", "Forty plan (iterate 20261008T060659-5c4a)", "plan", "2026-10-08T06:12:51-04:00"),
            r("sample_trip_directors_cut_v6_1_plan", "Forty plan (iterate 20261008T062714-daa2)", "plan", "2026-10-08T06:27:24-04:00")]


def _by(cl):
    return {c["run_id"].replace("sample_trip_", "").replace("directors_cut_", ""): c for c in cl}


def test_the_real_projects_runs_are_named_and_the_superseded_plans_found():
    cl = _by(V.classify(_rows(), "Forty", project_id="sample_trip", exists=lambda p: True))
    assert {k: c["name"] for k, c in cl.items()} == {"v5": "v5 film", "v6_plan": "v6 plan", "v6": "v6 film", "v5_plan": "v5 plan", "v6_1_plan": "v6.1 plan"}
    assert [k for k, c in cl.items() if c["superseded"]] == ["v6_plan", "v5_plan"]
    assert "v6 film was rendered after it" in cl["v6_plan"]["superseded_why"]
    assert "newer plan" in cl["v5_plan"]["superseded_why"] and "v6.1 plan" in cl["v5_plan"]["superseded_why"]
    assert [k for k, c in cl.items() if c["current_film"]] == ["v6"] and [k for k, c in cl.items() if c["latest_plan"]] == ["v6_1_plan"]


def test_a_plan_is_superseded_by_a_later_render_a_newer_plan_of_the_same_or_later_version_or_an_older_version():
    def run(rid, kind, t, out=None):
        return {"run_id": rid, "label": None, "kind": kind, "created_at": f"2026-10-0{t}T00:00:00+00:00", "built_at": f"2026-10-0{t}T00:00:00+00:00", "output_path": out}
    ex = lambda p: True   # noqa: E731
    # the same version planned twice: the older plan is superseded, the newer is the latest
    cl = _by(V.classify([run("p_v6_plan", "plan", 1), run("p_v6_r2_plan", "plan", 2)], None, exists=ex))
    assert cl["p_v6_plan"]["superseded"] and not cl["p_v6_r2_plan"]["superseded"] and cl["p_v6_r2_plan"]["latest_plan"]
    # a later plan of a LOWER version does not supersede a higher one
    cl = _by(V.classify([run("p_v6_plan", "plan", 1), run("p_v5_plan", "plan", 2)], None, exists=ex))
    assert cl["p_v6_plan"]["superseded"] is False and cl["p_v5_plan"]["superseded"] is False and cl["p_v6_plan"]["latest_plan"] is False and cl["p_v5_plan"]["latest_plan"] is True
    # ... and a plan for a version below the newest film is behind it
    cl = _by(V.classify([run("p_v6", "render", 1, "/x"), run("p_v5_plan", "plan", 2)], None, exists=ex))
    assert cl["p_v5_plan"]["superseded"] and "older version" in cl["p_v5_plan"]["superseded_why"]
    # a plan made after its version was rendered is NOT superseded by that earlier render, one made before is
    cl = _by(V.classify([run("p_v6_plan", "plan", 1), run("p_v6", "render", 2, "/x"), run("p_v6_1_plan", "plan", 3)], None, exists=ex))
    assert cl["p_v6_plan"]["superseded"] and not cl["p_v6_1_plan"]["superseded"]


def test_the_current_film_is_the_newest_version_that_exists_as_a_file():
    rows = _rows()
    only_v5 = V.classify(rows, "Forty", project_id="sample_trip", exists=lambda p: p == "/x/v5.mp4")
    assert [c["run_id"] for c in only_v5 if c["current_film"]] == ["sample_trip_directors_cut_v5"], "the v6 master is gone from disk: v5 is the film you can watch"
    assert [c["file"] for c in only_v5 if c["kind"] == "film"] == [True, False]
    none = V.classify(rows, "Forty", project_id="sample_trip", exists=lambda p: False)
    assert [c["run_id"] for c in none if c["current_film"]] == ["sample_trip_directors_cut_v6"], "no file anywhere: the newest version is still named"


# ------------------------------------------------------------------ the page opens on

def test_the_default_is_the_latest_plan_when_it_is_newer_than_the_current_film_else_the_film():
    cl = V.classify(_rows(), "Forty", project_id="sample_trip", exists=lambda p: True)
    d = V.default_view(cl)
    assert d["run"] == "sample_trip_directors_cut_v6_1_plan" and "newer than the v6 film" in d["why"] and "review" in d["why"]
    rows = _rows() + [{"run_id": "sample_trip_directors_cut_v6_1", "label": "v6.1 film", "kind": "render", "created_at": "2026-10-09T00:00:00+00:00",
                       "built_at": "2026-10-09T00:00:00+00:00", "output_path": "/x/v61.mp4", "duration_sec": 450.0}]
    d = V.default_view(V.classify(rows, "Forty", project_id="sample_trip", exists=lambda p: True))
    assert d["run"] == "sample_trip_directors_cut_v6_1" and "no newer plan" in d["why"], "the plan was rendered: nothing waits for review"
    only_films = [r for r in _rows() if r["kind"] == "render"]
    assert V.default_view(V.classify(only_films, "Forty", project_id="sample_trip", exists=lambda p: True))["run"] == "sample_trip_directors_cut_v6"
    assert V.default_view([]) is None


def test_the_previous_film_is_the_nearest_earlier_film():
    cl = V.classify(_rows(), "Forty", project_id="sample_trip", exists=lambda p: True)
    pf = lambda rid: (V.previous_film(cl, rid) or {}).get("run_id")   # noqa: E731
    assert pf("sample_trip_directors_cut_v6_1_plan") == "sample_trip_directors_cut_v6" and pf("sample_trip_directors_cut_v6") == "sample_trip_directors_cut_v5"
    assert pf("sample_trip_directors_cut_v5") is None and pf("sample_trip_v6_plan") == "sample_trip_directors_cut_v5"


# ------------------------------------------------------------------ review runs (list, rename, forget)

T0 = "2026-10-04T10:00:00+00:00"


def _project(tmp_path, with_story=True):
    proj = tmp_path / "projects" / "demo"
    proj.mkdir(parents=True)
    if with_story:
        (proj / "story.yaml").write_text("title: Demo\nproject_id: demo\nchapters: []\n", encoding="utf-8")
    c = DB.connect(DB.db_path(proj))
    add_run(c, "demo_v1", T0, chain("ch1", ["a", "b"]), label="Demo", kind="render")
    add_run(c, "demo_v2_plan", "2026-10-05T10:00:00+00:00", chain("ch1", ["a", "z"]), label="Demo plan (iterate 20261008T062714-daa2)", kind="plan")
    add_run(c, "demo_v3_plan", "2026-10-06T10:00:00+00:00", chain("ch1", ["a", "y"]), label="Demo plan (iterate 20261009T062714-bbb2)", kind="plan")
    c.execute("UPDATE runs SET is_current=1 WHERE run_id='demo_v3_plan'")
    c.close()
    return proj


def _cli(*args):
    return CliRunner().invoke(review_app, ["runs", *args])


def test_review_runs_lists_films_plans_and_older_plans(tmp_path):
    proj = _project(tmp_path)
    out = _cli("--project", str(proj))
    assert out.exit_code == 0, out.output
    text = out.output
    assert "Films (rendered)" in text and "Plans (not rendered)" in text and "Older plans" in text
    assert "demo_v3_plan" in text and "v3 plan" in text and "latest plan" in text and "the page opens on the v3 plan" in text
    assert "iterate 2026" in text, "the stored label is shown next to the clean name, so the wrong one can be seen and fixed"
    doc = json.loads(_cli("--project", str(proj), "--json").output)
    assert [r["name"] for r in doc["runs"]] == ["v1 film", "v2 plan", "v3 plan"] and doc["default"]["run"] == "demo_v3_plan"
    assert [r["superseded"] for r in doc["runs"]] == [False, True, False]


def test_review_runs_rename_by_id_name_or_suffix_and_the_label_is_kept(tmp_path):
    proj = _project(tmp_path)
    out = _cli("--project", str(proj), "--rename", "demo_v1", "v1.1 film")
    assert out.exit_code == 0 and "'v1.1 film'" in out.output and "v1.1 film " in out.output.split("Films (rendered)")[1]
    out = _cli("--project", str(proj), "--rename", "v3 plan", "v3 plan, tighter")
    assert out.exit_code == 0 and "v3 plan, tighter" in out.output
    assert _cli("--project", str(proj), "--rename", "nope", "x").exit_code != 0
    assert _cli("--project", str(proj), "--rename", "demo_v1", "   ").exit_code == 1
    assert _cli("--project", str(proj), "--rename", "demo_v1", "x" * 61).exit_code == 1
    conn = DB.connect(DB.db_path(proj))
    assert conn.execute("SELECT label FROM runs WHERE run_id='demo_v1'").fetchone()[0] == "v1.1 film"
    conn.close()


def test_review_runs_tidy_replaces_only_labels_the_program_made_up(tmp_path):
    proj = _project(tmp_path)
    _cli("--project", str(proj), "--rename", "demo_v1", "Jon's cut")
    out = _cli("--project", str(proj), "--tidy")
    assert out.exit_code == 0 and "2 label(s) tidied" in out.output
    conn = DB.connect(DB.db_path(proj))
    assert {r[0]: r[1] for r in conn.execute("SELECT run_id, label FROM runs")} == {"demo_v1": "Jon's cut", "demo_v2_plan": "v2 plan", "demo_v3_plan": "v3 plan"}
    conn.close()


def test_forget_drops_the_runs_rows_from_the_database_only(tmp_path):
    proj = _project(tmp_path)
    keep = tmp_path / "out" / "demo_v2_plan.storyboard.json"
    keep.parent.mkdir()
    keep.write_text("{}")
    out = _cli("--project", str(proj), "--forget", "v2 plan")
    assert out.exit_code == 0 and "dropped from the edit database" in out.output
    conn = DB.connect(DB.db_path(proj))
    assert [r[0] for r in conn.execute("SELECT run_id FROM runs ORDER BY run_id")] == ["demo_v1", "demo_v3_plan"]
    assert conn.execute("SELECT COUNT(*) FROM shots WHERE run_id='demo_v2_plan'").fetchone()[0] == 0, "the run's own rows go with it"
    assert conn.execute("SELECT COUNT(*) FROM shots WHERE run_id='demo_v1'").fetchone()[0] == 2
    conn.close()
    assert keep.exists(), "files are never touched"


def test_forget_refuses_the_current_run_and_a_run_a_decision_names(tmp_path):
    proj = _project(tmp_path)
    cur = _cli("--project", str(proj), "--forget", "demo_v3_plan")
    assert cur.exit_code == 1 and "current run" in cur.output
    conn = DB.connect(DB.db_path(proj))
    conn.execute("INSERT INTO decisions(target_kind,target_id,field,value,author,updated_at) VALUES ('film','main','shot_order',?,?,?)",
                 (DB.jdump({"shots": ["a", "b"], "run_id": "demo_v1"}), "owner", T0))
    conn.close()
    named = _cli("--project", str(proj), "--forget", "demo_v1")
    assert named.exit_code == 1 and "named by a decision" in named.output and "shot order" in named.output
    # the decisions file the page saved names a run too
    (proj / "review").mkdir()
    (proj / "review" / "decisions.json").write_text(json.dumps({"schema": "x", "run_id": "demo_v2_plan", "order": None}), encoding="utf-8")
    filed = _cli("--project", str(proj), "--forget", "demo_v2_plan")
    assert filed.exit_code == 1 and "review/decisions.json" in filed.output
    conn = DB.connect(DB.db_path(proj))
    assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 3, "nothing was dropped by the refused attempts"
    conn.close()
    assert _cli("--project", str(proj), "--forget", "no_such_run").exit_code != 0


# ------------------------------------------------------------------ build and export

def test_a_built_run_stores_a_clean_label_and_a_rebuild_keeps_a_name_somebody_chose(tmp_path, monkeypatch):
    from test_editorial_fixtures import fake_transcriber, make_project

    from src.curate import dedupe
    from src.editorial import build as B
    monkeypatch.setattr(dedupe, "filter_assets", lambda assets, **k: (list(assets), dedupe.CurationReport(total=len(assets), kept=len(assets))))
    paths = make_project(tmp_path)
    plan_sb = paths["storyboard"].with_name("demo_v6_1_plan.storyboard.json")      # a plan: no render JSON beside it
    plan_sb.write_text(paths["storyboard"].read_text(encoding="utf-8"), encoding="utf-8")
    kw = dict(transcribe_fn=fake_transcriber({}), scan_manifest=tmp_path / "none.json", read_ratings=False, say=lambda m: None)
    B.build_project(paths["project"], storyboard=plan_sb, run_id="demo_v6_1_plan", **kw)
    kw["storyboard"] = paths["storyboard"]
    B.build_project(paths["project"], render=paths["render"], run_id="demo_v6_1", **kw)
    conn = DB.connect(DB.db_path(paths["project"]))
    labels = lambda: {r[0]: r[1] for r in conn.execute("SELECT run_id, label FROM runs")}   # noqa: E731
    assert labels() == {"demo_v6_1_plan": "v6.1 plan", "demo_v6_1": "v6.1 film"}
    V.rename_run(conn, "demo_v6_1", "v6.1 film, final")
    B.build_project(paths["project"], render=paths["render"], run_id="demo_v6_1", **kw)
    assert labels()["demo_v6_1"] == "v6.1 film, final", "a rebuild does not undo a rename"
    B.build_project(paths["project"], render=paths["render"], run_id="demo_v6_1", label="explicit", **kw)
    assert labels()["demo_v6_1"] == "explicit", "an explicit --label always wins"
    conn.close()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_export_puts_the_version_facts_the_summary_and_the_default_in_the_snapshot(tmp_path, monkeypatch):
    from test_editorial_fixtures import fake_transcriber, make_project

    from src.curate import dedupe
    from src.editorial import build as B
    from src.editorial.export import export_review
    monkeypatch.setattr(dedupe, "filter_assets", lambda assets, **k: (list(assets), dedupe.CurationReport(total=len(assets), kept=len(assets))))
    paths = make_project(tmp_path, with_media=True)
    plan_sb = paths["storyboard"].with_name("demo_v2_plan.storyboard.json")        # a plan: no render JSON beside it
    plan_sb.write_text(paths["storyboard"].read_text(encoding="utf-8"), encoding="utf-8")
    later = paths["storyboard"].stat().st_mtime + 120
    os.utime(plan_sb, (later, later))                    # a run's time is its storyboard's mtime, to the second
    kw = dict(transcribe_fn=fake_transcriber({"vo_ch1_00000000.wav": [(0.0, 0.4, "We")]}), scan_manifest=tmp_path / "none.json", read_ratings=False, say=lambda m: None)
    B.build_project(paths["project"], storyboard=paths["storyboard"], render=paths["render"], run_id="demo_v1", **kw)
    B.build_project(paths["project"], storyboard=plan_sb, run_id="demo_v2_plan", **kw)
    export_review(paths["project"], proxies=False, library=False, film=False, say=lambda m: None)
    js = (paths["project"] / "review" / "snapshot.js").read_text()
    snaps = json.loads(js.split("window.REVIEW_SNAPSHOTS = ")[1].split(";\nwindow.REVIEW_CURRENT")[0])
    dflt = json.loads(js.split("window.REVIEW_DEFAULT = ")[1].split(";\n")[0])
    runs = {r["id"]: r for r in snaps["demo_v2_plan"]["runs"]}
    assert runs["demo_v1"]["label"] == "v1 film" and runs["demo_v2_plan"]["label"] == "v2 plan" and runs["demo_v2_plan"]["latest_plan"] is True and runs["demo_v1"]["current_film"] is True
    assert dflt["run"] == "demo_v2_plan" and "newer than the v1 film" in dflt["why"]
    vs = snaps["demo_v2_plan"]["vs_film"]
    assert vs["against"] == "demo_v1" and vs["against_name"] == "v1 film" and {"added", "removed", "moved", "retrimmed", "runtime_delta"} <= set(vs)
    assert "vs_film" not in snaps["demo_v1"], "the first film has no film before it"
    assert snaps["demo_v2_plan"]["run"]["label"] == "v2 plan" and snaps["demo_v2_plan"]["compare"]["b"]["label"] == "v2 plan"
    export_review(paths["project"], run_id="demo_v1", proxies=False, library=False, film=False, say=lambda m: None)
    assert "window.REVIEW_DEFAULT = null" in (paths["project"] / "review" / "snapshot.js").read_text(), "an explicit run export opens on that run"


def test_the_compare_tab_opens_on_the_film_the_summary_names_not_the_plan_before(tmp_path, monkeypatch):
    from test_editorial_fixtures import fake_transcriber, make_project

    from src.curate import dedupe
    from src.editorial import build as B
    from src.editorial.export import export_review
    monkeypatch.setattr(dedupe, "filter_assets", lambda assets, **k: (list(assets), dedupe.CurationReport(total=len(assets), kept=len(assets))))
    paths = make_project(tmp_path, with_media=True)
    kw = dict(transcribe_fn=fake_transcriber({"vo_ch1_00000000.wav": [(0.0, 0.4, "We")]}), scan_manifest=tmp_path / "none.json", read_ratings=False, say=lambda m: None)
    B.build_project(paths["project"], storyboard=paths["storyboard"], render=paths["render"], run_id="demo_v1", **kw)
    for i, rid in enumerate(("demo_v2_plan", "demo_v3_plan"), 1):   # two plans after the film: a plan's previous run is the plan before it
        sb = paths["storyboard"].with_name(f"{rid}.storyboard.json")
        sb.write_text(paths["storyboard"].read_text(encoding="utf-8"), encoding="utf-8")
        later = paths["storyboard"].stat().st_mtime + 120 * i
        os.utime(sb, (later, later))
        B.build_project(paths["project"], storyboard=sb, run_id=rid, **kw)
    export_review(paths["project"], proxies=False, library=False, film=False, say=lambda m: None)
    js = (paths["project"] / "review" / "snapshot.js").read_text()
    snaps = json.loads(js.split("window.REVIEW_SNAPSHOTS = ")[1].split(";\nwindow.REVIEW_CURRENT")[0])
    v3 = snaps["demo_v3_plan"]
    assert v3["vs_film"]["against"] == "demo_v1"
    assert v3["compare"]["a"]["id"] == "demo_v1" and v3["compare"]["a"]["label"] == "v1 film" and v3["compare"]["b"]["label"] == "v3 plan"


# ------------------------------------------------------------------ the page

def _block():
    s = PAGE.read_text(encoding="utf-8")
    return re.search(r"^const esc = .*$", s, re.M).group(0) + "\n" + s[s.index("/* ---- Versions: pure helpers"):s.index("/* ---- end versions helpers */")]


def _node(tmp_path, body):
    f = tmp_path / "ver.js"
    f.write_text(_block() + "\n" + body)
    run = subprocess.run(["node", str(f)], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout.strip().splitlines()[-1])


RUNS_JS = r"""
const run = (id, label, kind, created, o) => Object.assign({ id, label, kind, duration: 450, shots: 154, built_at: created, created_at: created, file: kind !== "plan", superseded: false, superseded_why: "", current_film: false, latest_plan: false }, o || {});
const RUNS = [
  run("v5", "v5 film", "render", "2026-10-04T04:21:26-04:00"),
  run("v6p", "v6 plan", "plan", "2026-10-04T12:41:45-04:00", { duration: 512.067, superseded: true, superseded_why: "v6 film was rendered after it" }),
  run("v6", "v6 film", "render", "2026-10-05T02:47:16-04:00", { current_film: true }),
  run("v5p", "v5 plan", "plan", "2026-10-08T06:12:51-04:00", { superseded: true, superseded_why: "a newer plan exists: v6.1 plan" }),
  run("v61p", "v6.1 plan", "plan", "2026-10-08T06:27:24-04:00", { latest_plan: true }),
];
"""


@pytest.mark.skipif(not HAS_NODE, reason="node not installed")
def test_the_picker_groups_films_plans_and_older_plans_newest_first(tmp_path):
    r = _node(tmp_path, RUNS_JS + r"""
const g = verGroups(RUNS);
console.log(JSON.stringify({ films: g.films.map(x => x.id), plans: g.plans.map(x => x.id), older: g.older.map(x => x.id), none: verGroups(null) }));
""")
    assert r["films"] == ["v6", "v5"] and r["plans"] == ["v61p"] and r["older"] == ["v5p", "v6p"]
    assert r["none"] == {"films": [], "plans": [], "older": []}


@pytest.mark.skipif(not HAS_NODE, reason="node not installed")
def test_rows_say_current_film_latest_plan_and_viewing_in_words_and_what_the_file_is(tmp_path):
    r = _node(tmp_path, RUNS_JS + r"""
const by = id => RUNS.find(x => x.id === id);
const rows = Object.fromEntries(RUNS.map(x => [x.id, verRow(x, "v61p")]));
rows.gone = verRow(Object.assign({}, by("v5"), { file: false }), "v6");
console.log(JSON.stringify(rows));
""")
    assert [m["text"] for m in r["v6"]["marks"]] == ["current film"] and r["v6"]["meta"] == "Oct 5 · 7:30 · the file you can watch"
    assert [m["text"] for m in r["v61p"]["marks"]] == ["viewing", "latest plan"] and r["v61p"]["meta"] == "Oct 8 · 7:30 · not rendered yet"
    assert r["v5"]["marks"] == [] and r["v6p"]["meta"].startswith("Oct 4 · 8:32") and r["v6p"]["why"] == "v6 film was rendered after it"
    assert "no longer on disk" in r["gone"]["meta"]


@pytest.mark.skipif(not HAS_NODE, reason="node not installed")
def test_the_one_line_summary_says_what_changed_against_the_previous_film(tmp_path):
    r = _node(tmp_path, r"""
const vs = (o) => Object.assign({ against: "v6", against_name: "v6 film", added: 29, removed: 1, moved: 23, retrimmed: 0, unchanged: 100, runtime_delta: -0.367 }, o);
console.log(JSON.stringify({ a: verSummary(vs(), "v6.1 plan"), b: verSummary(vs({ added: 1, removed: 0, moved: 0, runtime_delta: 64.134 }), "v6 plan"),
  c: verSummary(vs({ added: 0, removed: 0, moved: 0, runtime_delta: 0 }), "v6.1 plan"), d: verSummary(vs({ runtime_delta: 12.4, added: 0, removed: 0, moved: 0 }), "x"), none: verSummary(null, "x") }));
""")
    assert r["a"] == "v6.1 plan against v6 film: 29 shots added, 1 removed, 23 moved; 0.4 s shorter."
    assert r["b"] == "v6 plan against v6 film: 1 shot added; 1:04 longer."
    assert r["c"] == "v6.1 plan against v6 film: no change to the shots or the length."
    assert r["d"] == "x against v6 film: 12 s longer." and r["none"] == ""


@pytest.mark.skipif(not HAS_NODE, reason="node not installed")
def test_the_page_opens_on_a_hash_choice_else_the_exports_default_else_the_current_run(tmp_path):
    r = _node(tmp_path, r"""
const ids = ["v5", "v6p", "v6", "v5p", "v61p"], dflt = { run: "v61p", why: "x" };
console.log(JSON.stringify({ hash: verPick(ids, "v5", dflt, "v6"), dflt: verPick(ids, "", dflt, "v6"), stale: verPick(ids, "gone", dflt, "v6"),
  current: verPick(ids, "", null, "v6"), first: verPick(ids, "", null, "nope"), badDefault: verPick(ids, "", { run: "gone" }, "v6") }));
""")
    assert r == {"hash": "v5", "dflt": "v61p", "stale": "v61p", "current": "v6", "first": "v5", "badDefault": "v6"}


@pytest.mark.skipif(not HAS_NODE, reason="node not installed")
def test_the_default_matches_what_python_works_out_for_the_real_runs(tmp_path):
    """Python decides the default and the superseded plans; the page only reads them: feed the page the Python result."""
    cl = V.classify(_rows(), "Forty", project_id="sample_trip", exists=lambda p: True)
    runs = [{"id": c["run_id"], "label": c["name"], "kind": "plan" if c["kind"] == "plan" else "render", "duration": c["duration"], "created_at": c["created_at"], "built_at": c["created_at"],
             "file": c["file"], "superseded": c["superseded"], "superseded_why": c["superseded_why"], "current_film": c["current_film"], "latest_plan": c["latest_plan"]} for c in cl]
    dflt = V.default_view(cl)
    r = _node(tmp_path, f"const RUNS = {json.dumps(runs)}, D = {json.dumps(dflt)};\n" + r"""
const g = verGroups(RUNS);
console.log(JSON.stringify({ films: g.films.map(x => x.label), plans: g.plans.map(x => x.label), older: g.older.map(x => x.label), open: verPick(RUNS.map(x => x.id), "", D, "sample_trip_directors_cut_v6") }));
""")
    assert r["films"] == ["v6 film", "v5 film"] and r["plans"] == ["v6.1 plan"] and r["older"] == ["v5 plan", "v6 plan"] and r["open"] == "sample_trip_directors_cut_v6_1_plan"


def test_the_page_has_the_versions_control_and_no_bare_run_dropdown():
    s = PAGE.read_text(encoding="utf-8")
    assert 'id="runSel"' not in s and "#runSel" not in s, "the bare dropdown is gone"
    assert 'id="verBtn"' in s and 'id="verPanel"' in s and 'id="verSum"' in s and 'id="verNote"' in s
    assert "<h3>Films <small>rendered</small></h3>" in s and "<h3>Plans <small>not rendered</small></h3>" in s and "Older plans (" in s
    assert 'id="verCmp"' in s and 'showTab("compare")' in s, "the summary links to the Compare tab"
    assert "window.REVIEW_DEFAULT" in s and "OPENED_BY_DEFAULT" in s
    assert "run.run_id}`" not in s.split("function renderHeader")[1].split("renderVersions();")[0], "the header no longer prints the run id"


# ------------------------------------------------------------------ lineages (different cuts in one database)

def _two_cuts(current):
    def r(rid, kind, day, out=None):
        return {"run_id": rid, "label": None, "kind": kind, "created_at": f"2026-10-{day:02d}T00:00:00+00:00", "built_at": f"2026-10-{day:02d}T00:00:00+00:00",
                "output_path": out, "duration_sec": 60.0, "is_current": 1 if rid == current else 0}
    return [r("sample_v7", "render", 1, "/x/v7.mp4"), r("sample_v8_plan", "plan", 2),
            r("sample_short_v1", "render", 5, "/x/short1.mp4"), r("sample_short_v2_plan", "plan", 6)]


def _cl(rows, title="Madeira", project_id="sample"):
    return V.classify(rows, title, project_id=project_id, exists=lambda p: True)


def test_different_cuts_are_ranked_apart_and_each_has_its_current_film_and_latest_plan():
    cl = _by(_cl(_two_cuts("sample_short_v2_plan")))
    assert {k: c["lineage"] for k, c in cl.items()} == {"sample_v7": "main", "sample_v8_plan": "main", "sample_short_v1": "short", "sample_short_v2_plan": "short"}
    assert [k for k, c in cl.items() if c["current_film"]] == ["sample_v7", "sample_short_v1"], "the short film made last does not displace the main film, and vice versa"
    assert [k for k, c in cl.items() if c["latest_plan"]] == ["sample_v8_plan", "sample_short_v2_plan"]
    assert not any(c["superseded"] for c in cl.values()), "a newer plan of another cut hides nothing"
    classified = _cl(_two_cuts("sample_short_v2_plan"))
    pf = lambda rid: (V.previous_film(classified, rid) or {}).get("run_id")   # noqa: E731
    assert pf("sample_short_v2_plan") == "sample_short_v1" and pf("sample_v8_plan") == "sample_v7" and pf("sample_short_v1") is None


def test_the_default_view_is_in_the_lineage_of_the_database_current_run_and_names_it():
    short = V.default_view(_cl(_two_cuts("sample_short_v2_plan")))
    assert short["run"] == "sample_short_v2_plan" and "of the short cut" in short["why"]
    main = V.default_view(_cl(_two_cuts("sample_v8_plan")))
    assert main["run"] == "sample_v8_plan" and "of the main cut" in main["why"]
    one = V.default_view(_cl([r for r in _two_cuts("sample_v8_plan") if "short" not in r["run_id"]]))
    assert " cut " not in one["why"].replace("cut to review", ""), "one lineage: no lineage name"
    assert V.default_view(_cl(_two_cuts("")))["run"] == "sample_short_v2_plan", "no run marked current: the last one built decides"


def test_a_bare_project_plan_with_no_film_joins_the_current_lineage_but_a_bare_film_is_its_own():
    cl = _by(V.classify(_rows(), "Forty", project_id="sample_trip", exists=lambda p: True))
    assert {c["lineage"] for c in cl.values()} == {"directors cut"}, "sample_trip_v6_plan is a plan of the directors cut"
    assert cl["v6_plan"]["superseded"]
    assert _by(_cl(_two_cuts("sample_short_v2_plan")))["sample_v7"]["lineage"] == "main"


def test_review_runs_names_the_cuts_when_there_are_several(tmp_path):
    proj = tmp_path / "projects" / "demo"
    proj.mkdir(parents=True)
    c = DB.connect(DB.db_path(proj))
    add_run(c, "demo_v1", T0, chain("ch1", ["a"]), kind="render")
    add_run(c, "demo_short_v1", "2026-10-05T10:00:00+00:00", chain("ch1", ["a"]), kind="render")
    c.execute("UPDATE runs SET is_current=1 WHERE run_id='demo_short_v1'")
    c.close()
    out = _cli("--project", str(proj)).output
    assert "2 cuts (main, short)" in out and "[short]" in out and "[main]" in out
    doc = json.loads(_cli("--project", str(proj), "--json").output)
    assert [r["current_film"] for r in doc["runs"]] == [True, True] and doc["default"]["run"] == "demo_short_v1"


# ------------------------------------------------------------------ rename, forget, tidy details

def test_forget_needs_the_exact_run_id_or_exact_version_name_and_says_what_it_resolved_to(tmp_path):
    proj = _project(tmp_path)
    for fuzzy in ("v2", "demo_v2", "2_plan", "V2 PLAN", "Demo plan"):
        out = _cli("--project", str(proj), "--forget", fuzzy)
        assert out.exit_code == 1 and "exact" in out.output, fuzzy
    conn = DB.connect(DB.db_path(proj))
    assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 3, "nothing was dropped by a fuzzy reference"
    conn.close()
    by_name = _cli("--project", str(proj), "--forget", "v2 plan")
    assert by_name.exit_code == 0 and "'v2 plan' is run demo_v2_plan (v2 plan)" in by_name.output
    by_id = _cli("--project", str(proj), "--forget", "demo_v1")
    assert by_id.exit_code == 0 and "is run demo_v1 (v1 film)" in by_id.output
    assert _cli("--project", str(proj), "--rename", "v3 plan", "v3 plan, tighter").exit_code == 0, "rename may stay fuzzy"


def test_an_ambiguous_version_name_is_refused_by_forget(tmp_path):
    proj = tmp_path / "projects" / "demo"
    proj.mkdir(parents=True)
    c = DB.connect(DB.db_path(proj))
    add_run(c, "demo_v1", T0, chain("ch1", ["a"]), kind="render", label="v1 film")
    add_run(c, "demo_x_v1", "2026-10-05T10:00:00+00:00", chain("ch1", ["a"]), kind="render", label="v1 film")
    add_run(c, "demo_v2_plan", "2026-10-06T10:00:00+00:00", chain("ch1", ["a"]), kind="plan")
    c.execute("UPDATE runs SET is_current=1 WHERE run_id='demo_v2_plan'")
    c.close()
    out = _cli("--project", str(proj), "--forget", "v1 film")
    assert out.exit_code == 1 and "more than one run" in out.output


def test_rename_of_a_run_that_vanished_is_an_error(tmp_path):
    proj = _project(tmp_path)
    conn = DB.connect(DB.db_path(proj))
    with pytest.raises(V.RunsError, match="no longer in the database"):
        V.rename_run(conn, "demo_gone", "v9 film")
    assert V.rename_run(conn, "demo_v1", "  v1.1   film ") == "v1.1 film"
    conn.close()


def test_forget_checks_inside_one_write_transaction(tmp_path):
    proj = _project(tmp_path)
    conn = DB.connect(DB.db_path(proj))
    seen = []
    conn.set_trace_callback(lambda sql: seen.append(sql.strip().split("\n")[0][:60]))
    V.forget_run(conn, "demo_v2_plan", proj)
    begin = seen.index("BEGIN IMMEDIATE")
    checks = [i for i, q in enumerate(seen) if "is_current FROM runs" in q or "FROM decisions" in q]
    assert checks and min(checks) > begin, "the current-run and decision checks come after the transaction began"
    assert max(i for i, q in enumerate(seen) if q.startswith("DELETE FROM runs")) > max(checks) and seen[-1] == "COMMIT"
    seen.clear()
    with pytest.raises(V.RunsError):
        V.forget_run(conn, "demo_v3_plan", proj)       # the current run: refused, and the transaction is rolled back
    assert seen[-1] == "ROLLBACK" and not conn.in_transaction
    conn.close()


def test_the_rename_then_tidy_sequence_on_the_real_projects_labels(tmp_path):
    """What will be run on the real project: rename the v5 film to v5.1, then tidy."""
    proj = tmp_path / "projects" / "sample_trip"
    proj.mkdir(parents=True)
    (proj / "story.yaml").write_text("title: Forty\nproject_id: sample_trip\noutput_filename: sample_trip_directors_cut_v6_1.mp4\nchapters: []\n", encoding="utf-8")
    c = DB.connect(DB.db_path(proj))
    for r in _rows():
        add_run(c, r["run_id"], r["created_at"], chain("ch1", ["a"]), kind=r["kind"], label=r["label"])
    c.execute("UPDATE runs SET is_current=1 WHERE run_id='sample_trip_directors_cut_v6_1_plan'")
    c.close()
    assert _cli("--project", str(proj), "--rename", "sample_trip_directors_cut_v5", "v5.1 film").exit_code == 0
    out = _cli("--project", str(proj), "--tidy")
    assert out.exit_code == 0 and "3 label(s) tidied" in out.output
    conn = DB.connect(DB.db_path(proj))
    labels = {r[0].replace("sample_trip_", "").replace("directors_cut_", ""): r[1] for r in conn.execute("SELECT run_id, label FROM runs")}
    conn.close()
    assert labels == {"v5": "v5.1 film", "v6_plan": "v6 plan", "v6": "v6 film", "v5_plan": "v5 plan", "v6_1_plan": "v6.1 plan"}
    doc = json.loads(_cli("--project", str(proj), "--json").output)
    assert [r["name"] for r in doc["runs"]] == ["v5.1 film", "v6 plan", "v6 film", "v5 plan", "v6.1 plan"]
    assert doc["default"]["run"] == "sample_trip_directors_cut_v6_1_plan"
    assert [r["superseded"] for r in doc["runs"]] == [False, True, False, True, False]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_the_run_the_page_opens_on_gets_its_grade_block_too(tmp_path, monkeypatch):
    from test_editorial_fixtures import fake_transcriber, make_project

    from src.curate import dedupe
    from src.editorial import build as B
    from src.editorial import export as EX
    monkeypatch.setattr(dedupe, "filter_assets", lambda assets, **k: (list(assets), dedupe.CurationReport(total=len(assets), kept=len(assets))))
    paths = make_project(tmp_path, with_media=True)
    plan_sb = paths["storyboard"].with_name("demo_v2_plan.storyboard.json")
    plan_sb.write_text(paths["storyboard"].read_text(encoding="utf-8"), encoding="utf-8")
    later = paths["storyboard"].stat().st_mtime + 120
    os.utime(plan_sb, (later, later))
    kw = dict(transcribe_fn=fake_transcriber({}), scan_manifest=tmp_path / "none.json", read_ratings=False, say=lambda m: None)
    B.build_project(paths["project"], storyboard=plan_sb, run_id="demo_v2_plan", **kw)
    B.build_project(paths["project"], storyboard=paths["storyboard"], render=paths["render"], run_id="demo_v1", **kw)   # built last: the database's current run
    asked = []
    shared = []

    def fake_grade(conn, root, out, cur, say, cache, measure=True, keep=None, prune=True):
        asked.append(cur["run_id"])
        shared.append((id(keep), prune))
        return {"shots": {}, "for": cur["run_id"]}
    monkeypatch.setattr(EX, "_export_grade", fake_grade)
    EX.export_review(paths["project"], proxies=False, library=False, film=False, grade=True, cache_dir=tmp_path / "cache", say=lambda m: None)
    js = (paths["project"] / "review" / "snapshot.js").read_text()
    snaps = json.loads(js.split("window.REVIEW_SNAPSHOTS = ")[1].split(";\nwindow.REVIEW_CURRENT")[0])
    dflt = json.loads(js.split("window.REVIEW_DEFAULT = ")[1].split(";\n")[0])
    assert asked == ["demo_v1", "demo_v2_plan"] and dflt["run"] == "demo_v2_plan", "the default is the plan, the database's current run is the film"
    assert len({k for k, _ in shared}) == 1 and all(p is False for _, p in shared), "one shared keep set, and no run prunes on its own (the export prunes once at the end)"
    assert snaps["demo_v1"]["grade"]["for"] == "demo_v1" and snaps["demo_v2_plan"]["grade"]["for"] == "demo_v2_plan", "the run on screen has a Grade tab"
    assert json.loads((paths["project"] / "review" / "snapshot.json").read_text())["grade"]["for"] == "demo_v1"


@pytest.mark.skipif(not HAS_NODE, reason="node not installed")
def test_rows_name_the_cut_only_when_there_is_more_than_one(tmp_path):
    r = _node(tmp_path, RUNS_JS + r"""
const a = Object.assign({}, RUNS[2], { lineage: "short" });
console.log(JSON.stringify({ one: verRow(a, "x", false).meta, many: verRow(a, "x", true).meta }));
""")
    assert r["one"] == "Oct 5 · 7:30 · the file you can watch" and r["many"] == "short cut · Oct 5 · 7:30 · the file you can watch"


def test_a_bare_plan_belongs_to_the_main_cut_named_by_the_manifest_whatever_run_is_current():
    rows = _rows()
    for r in rows:
        r["is_current"] = 0
    rows.append({"run_id": "sample_trip_short_v1", "label": None, "kind": "render", "created_at": "2026-10-09T00:00:00+00:00", "built_at": "2026-10-09T00:00:00+00:00",
                 "output_path": "/x/s.mp4", "duration_sec": 60.0, "is_current": 1})
    main = _by(V.classify(rows, "Forty", project_id="sample_trip", main_stem="sample_trip_directors_cut_v6_1", exists=lambda p: True))
    assert main["v6_plan"]["lineage"] == "directors cut" and main["v6_plan"]["superseded"], "the short cut being current does not pull the bare plan into it"
    assert main["short_v1"]["lineage"] == "short"
    fallback = V.classify(rows, "Forty", project_id="sample_trip", exists=lambda p: True)
    assert {c["run_id"]: c["lineage"] for c in fallback}["sample_trip_v6_plan"] == "short", "no manifest: the current run's cut"
    elsewhere = V.classify(rows, "Forty", project_id="sample_trip", main_stem="sample_trip_nothing_v1", exists=lambda p: True)
    assert {c["run_id"]: c["lineage"] for c in elsewhere}["sample_trip_v6_plan"] == "short", "a main cut with no run in the database falls back too"


def test_the_main_stem_is_read_from_the_manifest_next_to_the_database(tmp_path):
    proj = tmp_path / "projects" / "sample_trip"
    proj.mkdir(parents=True)
    (proj / "story.yaml").write_text("title: Forty\nproject_id: sample_trip\noutput_filename: sample_trip_directors_cut_v6_1.mp4\nchapters: []\n", encoding="utf-8")
    c = DB.connect(DB.db_path(proj))
    assert V.project_main_stem(c) == "sample_trip_directors_cut_v6_1"
    c.close()
    bare = tmp_path / "other" / "x"
    bare.mkdir(parents=True)
    c = DB.connect(DB.db_path(bare))
    assert V.project_main_stem(c) is None
    c.close()


def test_rename_says_when_a_version_name_label_does_not_change_the_version(tmp_path):
    proj = tmp_path / "projects" / "demo"
    proj.mkdir(parents=True)
    c = DB.connect(DB.db_path(proj))
    add_run(c, "demo_v4_1", T0, chain("ch1", ["a"]), kind="render", label="v4.1 film")
    add_run(c, "demo_v6", "2026-10-05T10:00:00+00:00", chain("ch1", ["a"]), kind="render", label="v6 film")
    add_run(c, "demo_v7_plan", "2026-10-06T10:00:00+00:00", chain("ch1", ["a"]), kind="plan")
    c.execute("UPDATE runs SET is_current=1 WHERE run_id='demo_v7_plan'")
    c.close()
    minor = _cli("--project", str(proj), "--rename", "demo_v4_1", "v4.2")
    assert minor.exit_code == 0 and "is now 'v4.2'" in minor.output and "does not change the version" in minor.output and "already says v4.1" in minor.output
    major = _cli("--project", str(proj), "--rename", "demo_v6", "v5.1 film")
    assert "does not change the version" in major.output and "cannot change the major number" in major.output and "stays v6" in major.output
    ok = _cli("--project", str(proj), "--rename", "demo_v6", "v6.1 film")
    assert ok.exit_code == 0 and "does not change" not in ok.output, "v6 to v6.1 is honoured"
    prose = _cli("--project", str(proj), "--rename", "demo_v6", "keep the v5 ending")
    assert prose.exit_code == 0 and "does not change" not in prose.output, "prose is just a name"
    assert V.ignored_version_reason("demo_cut", "v2") == "the run id has no version, so the label v2 does not set one"
    assert V.ignored_version_reason("demo_v6", "v6") is None
