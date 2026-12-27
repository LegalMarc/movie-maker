"""Q1: `movie-maker iterate`: ordered, checkpointed steps in one run, skipping unchanged steps, resume, --plan-only never renders.

The render stages are the fakes of tests/test_render_resume.py; the iterate-only steps (ingest, replan, qa, page build and
export) are replaced by fakes that count their calls, so no model, ffmpeg or media is touched."""
import json
import shutil
import subprocess
import time
import types
from contextlib import contextmanager

import pytest
from typer.testing import CliRunner

import src.render.checkpoint as C
import src.render.iterate as IT
import src.render.render_run as rr
from test_render_resume import Rig

FULL = ["ingest", "replan", "prepare", "plan", "score", "snap", "picture", "audio", "encode", "film_qa", "delivery", "qa", "page_build", "page_export"]
RENDER = ["prepare", "plan", "score", "snap", "picture", "audio", "encode"]


class IRig(Rig):
    def __init__(self, tmp, mp):
        super().__init__(tmp, mp)
        (self.project / "review").mkdir()
        self.ingest_result = {"sha": "s1", "changes": 0}
        self.qa_passed = True
        self.page_args: list = []
        mp.setattr(IT, "OUTPUT_DIR", self.out)
        mp.setattr(IT, "step_ingest", self._ingest)
        mp.setattr(IT, "step_replan", self._replan)
        mp.setattr(IT, "step_qa", self._qa)
        mp.setattr(IT, "step_page_build", self._build)
        mp.setattr(IT, "step_page_export", self._export)

    def _ingest(self, project_dir, say):
        self.hit("ingest")
        return dict(self.ingest_result)

    def _replan(self, manifest, media_dir, paths, voice_sample, keep_lock, say):
        self.hit("replan")
        paths["plan_storyboard"].write_text("{}")
        paths["plan_notes"].write_text("{}")
        return {"duration_sec": 3.0, "target_sec": 420.0, "shots": 1}

    def _qa(self, project_dir, master, out_dir, run_id, say):
        self.hit("qa")
        out_dir.mkdir(parents=True, exist_ok=True)
        rep = out_dir / "validate_master.md"
        rep.write_text("report")
        return {"passed": self.qa_passed, "hooks": {"validate_master": {"passed": self.qa_passed, "summary": "ok", "report": str(rep)}}}

    def _build(self, project_dir, storyboard, render_json, label, asr, say):
        self.hit("page_build")
        self.page_args.append({"storyboard": storyboard, "render": render_json, "label": label, "asr": asr})
        return {"run_id": storyboard.name.replace(".storyboard.json", ""), "shots": 1, "warnings": 0, "built_ts": time.time()}

    def _export(self, project_dir, say, measure=True):
        self.hit("page_export")
        self.export_measure = getattr(self, "export_measure", []) + [measure]
        (project_dir / "review" / "index.html").write_text("<html>")
        (project_dir / "review" / "snapshot.js").write_text("window.X=1;")
        return {"page": str(project_dir / "review" / "index.html")}

    def iterate(self, resume=None, plan_only=False, **kw):
        ck = C.checkpoint_scope("proj", resume=resume, say=self.logs.append, command="iterate")
        console = types.SimpleNamespace(print=lambda msg, **k: self.logs.append(msg))
        with ck:
            res = IT.run_iterate(self.manifest(), self.media, "film.mp4", voice_sample=self.voice, plan_only=plan_only,
                                 cue_sheet=True, allow_fallbacks=["say_voice"], console=console, **kw)
            ck.finish({"output": res.get("output")})
        return res, ck


@pytest.fixture
def rig(tmp_path, monkeypatch):
    return IRig(tmp_path, monkeypatch)


def stages_of(ck):
    return [(s["name"], s["status"]) for s in json.loads(ck.state_path.read_text())["stages"]]


# ------------------------------------------------------------------------------------------------ a full run

def test_a_full_iterate_runs_every_step_in_order_as_one_run(rig):
    res, ck = rig.iterate()
    assert rig.calls == [n for n in FULL if n not in ("film_qa", "delivery")]   # stub QA, no delivery presets: no calls
    st = json.loads(ck.state_path.read_text())
    assert [s["name"] for s in st["stages"]] == FULL and st["command"] == "iterate" and st["status"] == "done"
    assert all(s["status"] == "done" for s in st["stages"])
    assert [s["stage"] for s in res["steps"]] == FULL and {s["action"] for s in res["steps"]} == {"ran"}
    assert res["output"] == str(rig.out / "film.mp4") and res["qa"]["passed"] is True
    # the render stages belong to this run: render.json carries the iterate run's id
    assert json.loads((rig.out / "film.render.json").read_text())["run_id"] == ck.run_id
    assert st["options"]["command"] == "iterate" and st["options"]["output_filename"] == "film.mp4" and st["options"]["cue_sheet"] is True
    # the page is built from the new storyboard and the render JSON, then exported
    a = rig.page_args[0]
    assert a["storyboard"] == rig.out / "film.storyboard.json" and a["render"] == rig.out / "film.render.json" and a["label"] is None, "no label: the page build names the run from its stem, never the iterate timestamp"
    assert (rig.project / "review" / "index.html").is_file()


def test_the_replan_writes_the_plan_storyboard_under_its_own_name(rig):
    rig.iterate()
    assert (rig.out / "film_plan.storyboard.json").is_file() and (rig.out / "film_plan.notes.json").is_file()


def test_a_failed_qa_is_reported_but_the_page_is_still_rebuilt(rig):
    rig.qa_passed = False
    res, ck = rig.iterate()
    assert res["qa"]["passed"] is False
    assert rig.export_measure == [True], "a full iterate measures what the render has not"
    assert rig.calls[-3:] == ["qa", "page_build", "page_export"]
    assert json.loads(ck.state_path.read_text())["status"] == "done"


# ---------------------------------------------------------------------------------------------- plan only

def test_plan_only_never_renders_and_builds_the_page_from_the_plan(rig, monkeypatch):
    def no_render(*a, **k):
        raise AssertionError("--plan-only called render")
    monkeypatch.setattr(IT, "step_render", no_render)
    monkeypatch.setattr(rr, "run_render", no_render)
    res, ck = rig.iterate(plan_only=True)
    assert rig.calls == ["ingest", "replan", "page_build", "page_export"]
    assert [n for n, _ in stages_of(ck)] == ["ingest", "replan", "page_build", "page_export"]
    a = rig.page_args[0]
    assert a["storyboard"] == rig.out / "film_plan.storyboard.json" and a["render"] is None and a["label"] is None
    assert res["output"] is None and res["render"] is None and res["qa"] is None and res["plan_only"] is True
    assert rig.export_measure == [False], "a plan-only round renders nothing and must not measure every shot for the Grade tab"
    assert not (rig.out / "film.render.json").exists() and not (rig.out / "film.mp4").exists()
    assert json.loads(ck.state_path.read_text())["options"]["plan_only"] is True


# ----------------------------------------------------------------------------------- resume and skipping

def test_an_interrupted_iterate_resumes_where_it_stopped_and_says_why_steps_are_skipped(rig):
    rig.fail["picture"] = RuntimeError("ffmpeg died")
    with pytest.raises(RuntimeError):
        rig.iterate()
    assert rig.calls[-1] == "picture"
    rig.calls.clear()
    rig.fail.clear()
    rig.logs.clear()
    res, ck2 = rig.iterate(resume="latest")
    # prepare always runs; ingest, replan, plan, score and snap are reused; picture re-runs and everything after it runs
    assert rig.calls == ["prepare", "picture", "audio", "encode", "qa", "page_build", "page_export"]
    log = "\n".join(map(str, rig.logs))
    assert "resume: stage ingest: reused (fingerprint" in log and "resume: stage replan: reused" in log
    assert "resume: stage picture: re-run (earlier attempt failed" in log
    by = {s["stage"]: s for s in res["steps"]}
    assert by["ingest"]["action"] == "skipped" and "fingerprint" in by["ingest"]["reason"]
    assert by["replan"]["action"] == "skipped" and by["plan"]["action"] == "skipped"
    assert by["picture"]["action"] == "ran" and by["page_export"]["action"] == "ran"
    assert ck2.run_id == json.loads((rig.out / "film.render.json").read_text())["run_id"]


def test_a_failure_in_the_page_build_resumes_there_with_the_render_and_qa_reused(rig):
    rig.fail["page_build"] = RuntimeError("database locked")
    with pytest.raises(RuntimeError):
        rig.iterate()
    rig.calls.clear()
    rig.fail.clear()
    rig.logs.clear()
    res, ck = rig.iterate(resume="latest")
    assert rig.calls == ["prepare", "page_build", "page_export"]
    log = "\n".join(map(str, rig.logs))
    assert "resume: stage qa: reused" in log and "resume: stage encode: reused" in log
    assert res["qa"]["passed"] is True and res["output"] == str(rig.out / "film.mp4")


def test_resuming_a_finished_run_by_id_skips_everything_that_is_unchanged(rig):
    _, ck = rig.iterate()
    rig.calls.clear()
    rig.logs.clear()
    res, ck2 = rig.iterate(resume=ck.run_id)
    assert rig.calls == ["prepare"]                       # the only stage that always runs
    assert {s["action"] for s in res["steps"] if s["stage"] != "prepare"} == {"skipped"}
    assert ck2.run_id == ck.run_id


def test_a_changed_input_re_runs_that_step_and_those_after_it(rig):
    _, ck = rig.iterate()
    rig.calls.clear()
    rig.code = "code-2"                                   # a new code version changes every fingerprint that records it
    res, _ = rig.iterate(resume=ck.run_id)
    assert "replan" in rig.calls and "page_build" in rig.calls and "page_export" in rig.calls and "ingest" not in rig.calls
    rig.calls.clear()
    (rig.media / "b.jpg").write_bytes(b"new photo")       # the media folder changed: re-plan and the render stages that read it
    rig.iterate(resume=ck.run_id)
    assert "replan" in rig.calls and "plan" in rig.calls


def test_ingest_changes_reload_the_manifest_before_planning(rig, monkeypatch):
    reloaded = []
    monkeypatch.setattr(IT, "reload_manifest", lambda m: (reloaded.append(1), m)[1])
    rig.iterate()
    assert reloaded == []                                  # nothing was merged: story.yaml cannot have changed
    rig.ingest_result = {"sha": "s2", "changes": 3}
    rig.iterate()
    assert reloaded == [1]


def test_a_failed_ingest_stops_the_round_before_anything_is_planned(rig):
    rig.fail["ingest"] = IT.IterateError("ingest failed: story edit invalid")
    with pytest.raises(IT.IterateError):
        rig.iterate()
    assert rig.calls == ["ingest"]


def test_runs_of_the_two_commands_are_not_mixed_up(rig, tmp_path):
    rig.fail["picture"] = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        rig.iterate()
    rig.fail.clear()
    # `render --resume` does not pick up the unfinished iterate run: it starts its own
    ck = C.checkpoint_scope("proj", resume="latest", say=rig.logs.append)
    assert not ck.resuming and any("no unfinished render run" in str(m) for m in rig.logs)
    # naming the iterate run for a render resume is refused, with the right command in the message
    iterate_id = next(r["run_id"] for r in C.list_runs("proj") if r.get("command") == "iterate")
    with pytest.raises(C.ResumeError, match="movie-maker iterate --resume"):
        C.checkpoint_scope("proj", resume=iterate_id)
    # and the other way round
    _, render_ck = rig.run()
    with pytest.raises(C.ResumeError, match="movie-maker render --resume"):
        C.checkpoint_scope("proj", resume=render_ck.run_id, command="iterate")


# ------------------------------------------------------------------------------------- the real ingest step

@pytest.fixture
def edit_project(tmp_path):
    from test_editorial_fixtures import fake_transcriber, make_project
    from src.editorial import build as B
    paths = make_project(tmp_path)
    B.build_project(paths["project"], storyboard=paths["storyboard"], render=paths["render"], transcribe_fn=fake_transcriber(),
                    scan_manifest=tmp_path / "none.json", read_ratings=False, say=lambda m: None)
    (paths["project"] / "review").mkdir(exist_ok=True)
    return paths["project"]


def decisions(stars, ts):
    from src.editorial import decisions as D
    d = D.empty_doc("demo")
    d.update(run_id="demo", saved_at=ts, assets={"a.jpg": {"stars": stars, "ts": {"stars": ts}}})
    return json.dumps(d)


def test_ingest_step_without_a_decisions_file_does_nothing(edit_project):
    r = IT.step_ingest(edit_project, lambda m: None)
    assert "no review/decisions.json" in r["skipped"]


def test_ingest_step_runs_once_per_decisions_file_and_skips_when_unchanged(edit_project):
    said = []
    jp = edit_project / "review" / "decisions.json"
    jp.write_text(decisions(3, "2026-10-04T10:00:00+00:00"))
    first = IT.step_ingest(edit_project, said.append)
    assert "skipped" not in first and first["changes"] >= 1 and said                  # merged: the summary was printed
    sha = IT.decisions_sha(edit_project)
    assert IT.last_ingested_sha(edit_project) == sha
    again = IT.step_ingest(edit_project, said.append)
    assert "unchanged since the last ingest" in again["skipped"] and sha[:8] in again["skipped"]
    jp.write_text(decisions(5, "2026-10-04T11:00:00+00:00"))                           # the page saved again
    third = IT.step_ingest(edit_project, said.append)
    assert "skipped" not in third and third["sha"] == IT.decisions_sha(edit_project)


def test_ingest_step_raises_when_the_story_edits_are_invalid(edit_project, monkeypatch):
    (edit_project / "review" / "decisions.json").write_text(decisions(3, "2026-10-04T10:00:00+00:00"))
    import src.editorial.ingest as ING
    bad = types.SimpleNamespace(failed=True, total=0, summary=lambda: "x.json: 0 decision change(s)\n  story edit story.script: invalid")
    monkeypatch.setattr(ING, "ingest", lambda root: bad)
    with pytest.raises(IT.IterateError, match="ingest failed"):
        IT.step_ingest(edit_project, lambda m: None)


# ----------------------------------------------------------------------------------------------- QA hooks

@pytest.fixture
def hooks(monkeypatch):
    monkeypatch.setattr(IT, "QA_HOOKS", {})
    monkeypatch.setattr(IT, "QA_ORDER", [])
    return IT


def test_qa_hooks_run_in_registered_order_and_a_crash_is_a_finding(hooks, tmp_path):
    seen = []
    IT.register_qa_hook("a", lambda ctx: seen.append(("a", ctx.spec)) or {"passed": True, "summary": "fine"})
    IT.register_qa_hook("boom", lambda ctx: (_ for _ in ()).throw(RuntimeError("tool crashed")))
    IT.register_qa_hook("first", lambda ctx: {"passed": True, "summary": "ok"}, position=0)
    assert IT.QA_ORDER == ["first", "a", "boom"]
    proj = tmp_path / "p"
    proj.mkdir()
    (proj / IT.SPEC_FILE).write_text("{}")
    said = []
    res = IT.step_qa(proj, tmp_path / "m.mp4", tmp_path / "qa", "r1", said.append)
    assert res["passed"] is False and list(res["hooks"]) == ["first", "a", "boom"]
    assert seen == [("a", proj / IT.SPEC_FILE)]                                         # the project's validation spec is handed over
    assert "RuntimeError: tool crashed" in res["hooks"]["boom"]["summary"]
    assert any("qa boom: FAIL" in m for m in said)
    # no spec file: None, and the same hook name replaced keeps its place
    (proj / IT.SPEC_FILE).unlink()
    IT.register_qa_hook("a", lambda ctx: seen.append(("a2", ctx.spec)) or {"passed": True, "summary": "v2"})
    assert IT.QA_ORDER == ["first", "a", "boom"]
    IT.step_qa(proj, tmp_path / "m.mp4", tmp_path / "qa", "r1", said.append, hooks=["a"])
    assert seen[-1] == ("a2", None)


def test_the_default_qa_slot_is_the_master_validator():
    assert IT.QA_ORDER[:1] == ["film_qa"] and IT.QA_HOOKS["film_qa"] is IT.film_qa_hook


def test_validator_hook_reports_failed_checks_and_a_tool_that_did_not_run(tmp_path, monkeypatch):
    out = tmp_path / "qa"
    out.mkdir()
    ctx = IT.QAContext(tmp_path, tmp_path / "m.mp4", tmp_path / "spec.json", out)

    def fake(rc, report):
        def run(cmd, capture_output, text):
            assert str(IT.VALIDATE_SCRIPT) in cmd and "--spec" in cmd and str(tmp_path / "spec.json") in cmd
            if report is not None:
                (out / "validate_master.json").write_text(json.dumps(report))
            return types.SimpleNamespace(returncode=rc, stdout="", stderr="trace")
        return run
    monkeypatch.setattr(subprocess, "run", fake(1, {"pass": False, "checks": [{"name": "loudness", "pass": False}, {"name": "black", "pass": True}]}))
    r = IT.validate_master_hook(ctx)
    assert r["passed"] is False and r["summary"] == "failed: loudness" and r["report"].endswith("validate_master.md")
    monkeypatch.setattr(subprocess, "run", fake(0, {"pass": True, "checks": []}))
    assert IT.validate_master_hook(ctx)["passed"] is True
    (out / "validate_master.json").unlink()
    monkeypatch.setattr(subprocess, "run", fake(2, None))
    r = IT.validate_master_hook(ctx)
    assert r["passed"] is False and "did not run (exit 2)" in r["summary"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_validator_hook_runs_the_real_validator_on_a_tiny_video(tmp_path):
    video = tmp_path / "m.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=1920x1080:rate=30", "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
                    "-t", "3", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", str(video)], check=True)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"duration": {"target_sec": 3, "tolerance_pct": 20.0}}))
    r = IT.validate_master_hook(IT.QAContext(tmp_path, video, spec, tmp_path / "qa"))
    assert isinstance(r["passed"], bool) and (tmp_path / "qa" / "validate_master.json").is_file() and (tmp_path / "qa" / "validate_master.md").is_file()
    assert r["passed"] is False and r["summary"].startswith("failed: ")                 # a 3 s test pattern misses the loudness target


# ------------------------------------------------------------------------------------------------- the CLI

@pytest.fixture
def cli_rig(tmp_path, monkeypatch):
    from src import cli
    monkeypatch.setenv("MOVIE_MAKER_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("MOVIE_MAKER_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr(C, "code_fingerprint", lambda root=None: "code-1")
    proj = tmp_path / "proj"
    (proj / "review").mkdir(parents=True)
    from src.core.manifest import ProjectManifest
    m = ProjectManifest(title="Forty", project_id="proj")
    m.root = proj
    monkeypatch.setattr(cli, "_manifest", lambda p: m)
    monkeypatch.setattr(cli, "resolve_media_dir", lambda m, d: tmp_path / "media")
    monkeypatch.setattr(cli, "_voice_sample", lambda m=None: None)
    registered = []

    @contextmanager
    def fake_register(name, command=None):
        registered.append(name)
        yield None
    import src.core.jobs as jobs
    monkeypatch.setattr(jobs, "register_run", fake_register)
    calls = []

    def fake_run(manifest, media_dir, output_filename, **kw):
        calls.append(kw)
        ck = C.current_checkpoint()
        ck.declare(IT.iterate_stages(kw["plan_only"]), options={"plan_only": kw["plan_only"]})
        with ck.stage("ingest", {"a": 1}) as st:
            st.complete(data={"skipped": "nothing saved"})
        return {"run_id": ck.run_id, "plan_only": kw["plan_only"], "steps": [{"stage": "ingest", "action": "skipped", "reason": "nothing saved"}],
                "qa": None, "page": str(proj / "review" / "index.html"), "output": None}
    monkeypatch.setattr(IT, "run_iterate", fake_run)
    return types.SimpleNamespace(cli=cli, calls=calls, registered=registered, proj=proj)


def test_cli_iterate_plan_only_registers_the_run_and_writes_the_status_file(cli_rig):
    r = CliRunner().invoke(cli_rig.cli.app, ["iterate", "--project", "x", "--plan-only"])
    assert r.exit_code == 0, r.output
    assert cli_rig.registered == ["iterate"]                      # `movie-maker jobs stop` can find it
    assert cli_rig.calls[0]["plan_only"] is True and cli_rig.calls[0]["asr"] is True
    st = json.loads((cli_rig.proj / "review" / "status.json").read_text())
    assert st["command"] == "iterate" and st["state"] == "done" and st["plan_only"] is True
    assert "review page:" in r.output and "ingest: skipped" in r.output


def test_cli_bare_resume_means_the_newest_unfinished_iterate_run(cli_rig):
    r = CliRunner().invoke(cli_rig.cli.app, ["iterate", "--project", "x", "--resume"])
    assert r.exit_code == 0, r.output
    assert "no unfinished iterate run for this project, starting a new one" in r.output
    r = CliRunner().invoke(cli_rig.cli.app, ["iterate", "--project", "x", "--resume", "20250101T000000-zzzz"])
    assert r.exit_code != 0 and "no run" in r.output


def test_cli_a_stopped_round_exits_with_one_and_marks_the_run(cli_rig, monkeypatch):
    def stop(*a, **k):
        raise IT.IterateError("ingest failed: bad edit")
    monkeypatch.setattr(IT, "run_iterate", stop)
    r = CliRunner().invoke(cli_rig.cli.app, ["iterate", "--project", "x"])
    assert r.exit_code == 1 and "iterate stopped: ingest failed: bad edit" in r.output
    st = json.loads((cli_rig.proj / "review" / "status.json").read_text())
    assert st["state"] == "failed" and "ingest failed" in st["error"]["message"]


def test_cli_render_writes_the_status_file_too(cli_rig, monkeypatch):
    import src.render.render_run as render_run

    def fake_render(manifest, media_dir, output_filename, **kw):
        ck = C.current_checkpoint()
        ck.declare(["prepare"])
        with ck.stage("prepare", reusable=False) as st:
            st.complete()
        return {"output": "o.mp4", "duration_sec": 1.0, "shots": 1, "master": {}}
    monkeypatch.setattr(render_run, "run_render", fake_render)
    r = CliRunner().invoke(cli_rig.cli.app, ["render", "--project", "x"])
    assert r.exit_code == 0, r.output
    st = json.loads((cli_rig.proj / "review" / "status.json").read_text())
    assert st["command"] == "render" and st["state"] == "done" and st["stages"][0]["status"] == "done"


# ------------------------------------------------------------------------------------------- the dry run

def test_dry_run_writes_storyboard_and_notes_and_leaves_the_manifest_lock_alone(tmp_path, monkeypatch):
    import src.director.dry_run as DR
    from src.core.manifest import ProjectManifest
    from src.core.models import Chapter, MediaType, NarrativeStoryboard, TimelineClip

    seen = {}

    class Planner:
        notes = {"c1": {"why": "x"}}

        def __init__(self, target):
            pass

        def plan_storyboard(self, title, clusters, kept, manifest=None, synthesizer=None, voice_sample_path=None, lineage=None):
            seen.update(lock=manifest.plan_lock, lineage=lineage, synth=synthesizer)
            clip = TimelineClip(clip_id="c1_0", asset_id="a", source_path="/x/a.jpg", media_type=MediaType.PHOTO, duration_sec=3.0)
            return NarrativeStoryboard(title=title, theme="t", user_prompt="p", actual_duration_sec=3.0, target_duration_sec=420.0,
                                       chapters=[Chapter(chapter_id="c1", title="One", location_name="X", clips=[clip])])
    monkeypatch.setattr(DR, "StoryPlanner", Planner)
    monkeypatch.setattr(DR, "prepare_assets", lambda media_dir, m: ([], None))
    monkeypatch.setattr(DR, "resolve_media_dir", lambda m, d: tmp_path)
    monkeypatch.setattr(DR, "GeoClusterer", lambda: types.SimpleNamespace(cluster=lambda kept, m: []))
    m = ProjectManifest(title="Forty", project_id="proj", plan_lock="plan.lock.json")
    out = tmp_path / "out" / "film_plan.storyboard.json"
    res = DR.plan_dry_run(m, out, lineage=["film"])
    assert seen["lock"] is None and m.plan_lock == "plan.lock.json"          # the dry run ignores the lock on a copy
    assert seen["lineage"] == ["film_plan", "film"] and seen["synth"] is None
    assert out.is_file() and (tmp_path / "out" / "film_plan.notes.json").is_file()
    assert res.shots == 1 and res.duration_sec == 3.0 and "film_plan.storyboard.json" in res.summary()
    DR.plan_dry_run(m, out, keep_lock=True)
    assert seen["lock"] == "plan.lock.json"


# ------------------------------------------------------------------------------- the page steps (wrappers)

def test_page_steps_call_review_build_and_export_with_the_run_inputs(tmp_path, monkeypatch):
    import src.editorial.build as B
    import src.editorial.export as E
    got = {}

    def build(project, storyboard=None, render=None, label=None, asr=True, say=print, **kw):
        got["build"] = (project, storyboard, render, label, asr)
        return types.SimpleNamespace(run_id="film_plan", shots=4, warnings=["w1"])
    monkeypatch.setattr(B, "build_project", build)
    monkeypatch.setattr(E, "export_review", lambda project, say=print, **kw: tmp_path / "review" / "index.html")
    said = []
    r = IT.step_page_build(tmp_path, tmp_path / "film_plan.storyboard.json", None, "Forty plan", False, said.append)
    assert got["build"] == (tmp_path, tmp_path / "film_plan.storyboard.json", None, "Forty plan", False)
    assert r["run_id"] == "film_plan" and r["shots"] == 4 and r["warnings"] == 1 and r["built_ts"] > 0 and said == ["warning: w1"]
    assert IT.step_page_export(tmp_path, said.append) == {"page": str(tmp_path / "review" / "index.html")}


def test_film_qa_hook_reuses_the_report_the_render_wrote(tmp_path):
    """The render's last stage writes <stem>.qa.json; iterate's qa step reads it instead of running the QA again."""
    import json, os, time
    master = tmp_path / "film.mp4"
    master.write_bytes(b"x")
    rep = {"status": "WARN", "counts": {"PASS": 3, "WARN": 1, "FAIL": 0},
           "checks": [{"name": "clicks", "status": "WARN"}, {"name": "sideways frames", "status": "PASS"}]}
    (tmp_path / "film.qa.json").write_text(json.dumps(rep))
    os.utime(master, (time.time() - 60, time.time() - 60))
    r = IT.film_qa_hook(IT.QAContext(tmp_path, master, None, tmp_path / "qa"))
    assert r["passed"] is True and r["summary"] == "3 pass, 1 warn" and r["report"].endswith("film.qa.json")
    rep["status"], rep["checks"][1]["status"] = "FAIL", "FAIL"
    (tmp_path / "film.qa.json").write_text(json.dumps(rep))
    r = IT.film_qa_hook(IT.QAContext(tmp_path, master, None, tmp_path / "qa"))
    assert r["passed"] is False and r["summary"] == "failed: sideways frames"
