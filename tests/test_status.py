"""Q2: review/status.json written by the checkpoint layer on stage transitions, atomically, with an ETA from earlier runs."""
import json
import os
import threading
import time
from pathlib import Path

import pytest

import src.core.status as ST
import src.render.checkpoint as C


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("MOVIE_MAKER_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(C, "code_fingerprint", lambda root=None: "code-1")
    review = tmp_path / "proj" / "review"
    return tmp_path, review


class Clock:
    def __init__(self, t=None):
        self.t = time.time() if t is None else t       # the same epoch as the checkpoint's stage times

    def __call__(self):
        return self.t


def doc(review):
    return json.loads((review / "status.json").read_text())


def open_run(env, command="render", heartbeat=0.0, clock=None, stages=("prepare", "plan", "picture")):
    tmp, review = env
    ck = C.checkpoint_scope("proj", base=tmp / "runs" / "proj", command=command)
    w = ST.StatusWriter(review, "proj", command, history_base=tmp / "runs" / "proj", heartbeat=heartbeat, clock=clock or time.time)
    w.attach(ck)
    ck.declare(list(stages), options={"plan_only": False})
    return ck, w


def seed_history(tmp, durations_by_run, project="proj"):
    """Fake earlier runs: [{stage: seconds}, ...] oldest first, each stage done and really run."""
    base = tmp / "runs" / project
    for i, durs in enumerate(durations_by_run):
        rid = f"2026100{i + 1}T100000-aaaa"
        stages, t = [], 1000.0
        for name, d in durs.items():
            reused = isinstance(d, tuple)
            stages.append({"name": name, "status": "done", "started_ts": t, "finished_ts": t + (0 if reused else d), "reused": reused})
            t += 5
        (base / rid).mkdir(parents=True)
        (base / rid / "state.json").write_text(json.dumps({"schema": 1, "run_id": rid, "created_at": f"2026-10-0{i + 1}T10:00:00", "stages": stages}))


# ------------------------------------------------------------------------------------------- transitions

def test_the_file_is_written_at_every_stage_transition(env):
    tmp, review = env
    ck, w = open_run(env)
    d = doc(review)
    assert d["schema"] == 1 and d["state"] == "running" and d["command"] == "render" and d["run_id"] == ck.run_id
    assert [s["status"] for s in d["stages"]] == ["pending"] * 3 and d["step"] is None
    seen = []
    with ck:
        with ck.stage("prepare", reusable=False) as st:
            seen.append(doc(review))
            st.complete()
        with ck.stage("plan") as st:
            seen.append(doc(review))
            st.complete(data={"n": 1})
        seen.append(doc(review))
        with ck.stage("picture") as st:
            seen.append(doc(review))
            st.complete()
        ck.finish({"output": "x"})
    assert [(x["step"], x["step_index"]) for x in seen] == [("prepare", 1), ("plan", 2), (None, None), ("picture", 3)]
    assert [s["status"] for s in seen[1]["stages"]] == ["done", "running", "pending"]
    last = doc(review)
    assert last["state"] == "done" and last["finished_at"] and last["overall_fraction"] == 1.0
    assert [s["status"] for s in last["stages"]] == ["done"] * 3 and all(s["duration_sec"] is not None for s in last["stages"])


def test_a_failed_stage_records_the_error_with_its_stage(env):
    tmp, review = env
    ck, w = open_run(env)
    with pytest.raises(ValueError):
        with ck:
            with ck.stage("prepare", reusable=False) as st:
                st.complete()
            with ck.stage("plan"):
                raise ValueError("no narration")
    d = doc(review)
    assert d["state"] == "failed" and d["finished_at"]
    assert d["error"]["stage"] == "plan" and "ValueError: no narration" in d["error"]["message"]
    assert [s["status"] for s in d["stages"]] == ["done", "failed", "pending"]


def test_an_interrupted_run_is_marked_interrupted(env):
    tmp, review = env
    ck, w = open_run(env)
    with pytest.raises(KeyboardInterrupt):
        with ck:
            with ck.stage("prepare", reusable=False):
                raise KeyboardInterrupt()
    d = doc(review)
    assert d["state"] == "interrupted" and d["error"]["stage"] == "prepare"


def test_reused_and_skipped_stages_are_named_as_such(env):
    tmp, review = env
    ck, w = open_run(env, command="iterate", stages=("ingest", "plan"))
    with ck:
        with ck.stage("ingest", {"a": 1}) as st:
            st.complete(data={"skipped": "decisions.json unchanged since the last ingest"})
        with ck.stage("plan", {"a": 1}) as st:
            st.complete()
        ck.finish()
    # resume the same run: both stages are reused
    ck2 = C.checkpoint_scope("proj", resume=ck.run_id, base=tmp / "runs" / "proj", command="iterate")
    w2 = ST.StatusWriter(review, "proj", "iterate", history_base=tmp / "runs" / "proj", heartbeat=0).attach(ck2)
    with ck2:
        ck2.declare(["ingest", "plan"])
        with ck2.stage("ingest", {"a": 1}) as st:
            assert st.reused
        with ck2.stage("plan", {"a": 1}) as st:
            assert st.reused
    d = doc(review)
    assert [s["status"] for s in d["stages"]] == ["reused", "reused"] and d["command"] == "iterate"
    # and the skipped marker shows in the first run's own document
    ck3, w3 = open_run(env, command="iterate", stages=("ingest",))
    with ck3:
        with ck3.stage("ingest", {"a": 2}) as st:
            st.complete(data={"skipped": "no review/decisions.json yet"})
        s = doc(review)["stages"][0]
        assert s["status"] == "skipped" and s["reason"] == "no review/decisions.json yet"


def test_plan_only_flag_and_step_count(env):
    tmp, review = env
    ck, w = open_run(env, command="iterate", stages=("ingest", "replan", "page_build", "page_export"))
    ck.declare([], options={"plan_only": True})
    w.write()
    d = doc(review)
    assert d["plan_only"] is True and d["step_count"] == 4


# ------------------------------------------------------------------------------------------------ atomic

def test_a_reader_never_sees_a_half_written_file(env):
    tmp, review = env
    ck, w = open_run(env)
    stop, bad, reads = threading.Event(), [], [0]

    def reader():
        while not stop.is_set():
            try:
                json.loads((review / "status.json").read_text())
                reads[0] += 1
            except FileNotFoundError:
                pass
            except ValueError as e:
                bad.append(str(e))
    t = threading.Thread(target=reader)
    t.start()
    for _ in range(300):
        w.write()
    stop.set()
    t.join()
    assert bad == [] and reads[0] > 0
    assert [p.name for p in review.iterdir()] == ["status.json"]              # no temporary files left behind


def test_a_failed_write_keeps_the_old_file_and_leaves_no_temporary(env, monkeypatch):
    tmp, review = env
    ck, w = open_run(env)
    before = (review / "status.json").read_text()

    def boom(a, b):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        w.write()
    monkeypatch.undo()
    assert (review / "status.json").read_text() == before
    assert [p.name for p in review.iterdir()] == ["status.json"]


def test_an_observer_that_raises_never_breaks_the_run(env, monkeypatch):
    tmp, review = env
    ck, w = open_run(env)
    monkeypatch.setattr(w, "write", lambda: (_ for _ in ()).throw(OSError("read-only folder")))
    with ck:
        with ck.stage("prepare", reusable=False) as st:
            st.complete()
        ck.finish()
    assert ck.state["status"] == "done"


# -------------------------------------------------------------------------------------------- progress

def test_progress_is_written_rate_limited_and_the_last_call_forces_a_write(env):
    tmp, review = env
    clock = Clock()
    ck, w = open_run(env, clock=clock)
    with ck:
        with ck.stage("prepare", reusable=False) as st:
            st.complete()
        with ck.stage("plan") as st:
            clock.t += 2
            ck.progress(1, 30, "shots")
            d = doc(review)
            assert d["progress"]["done"] == 1 and d["progress"]["fraction"] == round(1 / 30, 4) and d["progress"]["unit"] == "shots"
            assert d["stages"][1]["progress"] == {"done": 1.0, "total": 30.0, "unit": "shots"}
            ck.progress(2, 30, "shots")                         # same second: not written
            assert doc(review)["progress"]["done"] == 1
            clock.t += 2
            ck.progress(3, 30, "shots")
            assert doc(review)["progress"]["done"] == 3
            ck.progress(30, 30, "shots")                        # the end is always written
            assert doc(review)["progress"]["fraction"] == 1.0
            st.complete()
        assert doc(review)["progress"] is None                   # the stage ended


def test_heartbeat_rewrites_the_file_while_the_run_lives_and_stops_when_it_ends(env):
    tmp, review = env
    ck, w = open_run(env, heartbeat=0.05)
    n = {"n": 0}
    orig = w.write

    def counting():
        n["n"] += 1
        orig()
    w.write = counting
    try:
        time.sleep(0.5)
        assert n["n"] >= 3
        with ck:
            ck.finish()
        time.sleep(0.2)
        settled = n["n"]
        time.sleep(0.3)
        assert n["n"] == settled and doc(review)["state"] == "done"       # the run ended: the thread stopped
    finally:
        w.close()


# -------------------------------------------------------------------------------------------------- preview

def test_preview_inside_the_review_folder_is_stored_relative_and_outside_is_ignored(env):
    tmp, review = env
    ck, w = open_run(env)
    (review / "preview").mkdir(parents=True)
    ck.set_preview(review / "preview" / "family.mp4", "family preview")
    p = doc(review)["preview"]
    assert p["path"] == "preview/family.mp4" and p["label"] == "family preview" and p["updated_at"]
    ck.set_preview(tmp / "elsewhere" / "x.mp4", "outside")
    assert doc(review)["preview"]["path"] == "preview/family.mp4"          # the page cannot open it: unchanged
    ck.set_preview("preview/chapter3.mp4", "chapter 3")                    # already relative
    assert doc(review)["preview"]["path"] == "preview/chapter3.mp4"


# ------------------------------------------------------------------------------------------------- ETA

def test_eta_is_unknown_without_history(env):
    tmp, review = env
    ck2, w2 = open_run(env)
    d = doc(review)
    assert d["eta"] == {"seconds": None, "finish_at": None, "basis": "unknown", "history_runs": 0}


def test_eta_sums_the_median_of_earlier_durations_of_the_unfinished_stages(env):
    tmp, review = env
    seed_history(tmp, [{"prepare": 2, "plan": 10, "picture": 100}, {"prepare": 2, "plan": 20, "picture": 300}, {"prepare": 2, "plan": 30, "picture": 200}])
    clock = Clock()
    ck, w = open_run(env, clock=clock)
    assert doc(review)["eta"]["seconds"] == 2 + 20 + 200 and doc(review)["eta"]["basis"] == "history" and doc(review)["eta"]["history_runs"] == 3
    with ck:
        with ck.stage("prepare", reusable=False) as st:
            st.complete()
        assert doc(review)["eta"]["seconds"] == 220                       # prepare is done: only plan and picture left
        with ck.stage("plan") as st:
            clock.t += 5
            w.write()
            # plan: typical 20 minus the 5 s it has taken (stage starts are stamped by the real clock, so allow the test's own run time)
            assert doc(review)["eta"]["seconds"] == pytest.approx(15 + 200, abs=1.0)
            st.complete()


def test_eta_scales_the_running_stage_by_progress(env):
    tmp, review = env
    seed_history(tmp, [{"prepare": 1, "plan": 1, "picture": 100}])
    clock = Clock()
    ck, w = open_run(env, clock=clock)
    with ck:
        with ck.stage("prepare", reusable=False) as st:
            st.complete()
        with ck.stage("plan") as st:
            st.complete()
        with ck.stage("picture") as st:
            clock.t += 2
            ck.progress(25, 100, "shots")
            d = doc(review)
            assert d["eta"]["seconds"] == 75.0 and d["eta"]["finish_at"]
            assert 0 < d["overall_fraction"] < 1
            ck.progress(100, 100, "shots")
            st.complete()


def test_one_stage_without_history_makes_the_whole_eta_unknown(env):
    tmp, review = env
    seed_history(tmp, [{"prepare": 2, "picture": 100}])          # no "plan" ever ran
    ck, w = open_run(env)
    assert doc(review)["eta"]["seconds"] is None and doc(review)["eta"]["basis"] == "unknown"


def test_history_ignores_reused_failed_and_unfinished_stages_and_the_current_run(env):
    tmp, review = env
    seed_history(tmp, [{"prepare": 2, "plan": (0,), "picture": 100}])
    base = tmp / "runs" / "proj"
    rid = "20261009T100000-bbbb"
    (base / rid).mkdir()
    (base / rid / "state.json").write_text(json.dumps({"schema": 1, "run_id": rid, "created_at": "2026-10-09T10:00:00", "stages": [
        {"name": "plan", "status": "failed", "started_ts": 1.0, "finished_ts": 400.0, "reused": False},
        {"name": "picture", "status": "running", "started_ts": 1.0, "finished_ts": None, "reused": False}]}))
    h = ST.stage_history("proj", base=base)
    assert h == {"prepare": [2.0], "picture": [100.0]}
    assert ST.stage_history("proj", exclude_run_id=rid, base=base) == h
    assert ST.stage_history("proj", exclude_run_id="20261001T100000-aaaa", base=base) == {}      # the seeded run is the only one with finished stages


def test_history_uses_only_the_newest_runs(env):
    tmp, review = env
    seed_history(tmp, [{"picture": 1000}] + [{"picture": 10}] * ST.HISTORY_RUNS)
    h = ST.stage_history("proj", base=tmp / "runs" / "proj")
    assert h["picture"] == [10.0] * ST.HISTORY_RUNS


# ------------------------------------------------------------------------- render alone updates the file

def test_a_render_alone_updates_the_status_file_through_the_checkpoint_hook(tmp_path, monkeypatch):
    from test_render_resume import Rig
    rig = Rig(tmp_path, monkeypatch)
    review = rig.project / "review"
    ck = C.checkpoint_scope("proj", say=rig.logs.append)
    w = ST.attach(ck, review, "render", history_base=tmp_path / "runs" / "proj", heartbeat=0)
    snaps = []
    real_write = w.write
    monkeypatch.setattr(w, "write", lambda: (real_write(), snaps.append(doc(review)))[0])
    import src.render.render_run as rr
    with ck:
        result = rr.run_render(rig.manifest(), rig.media, "film.mp4", console=None, voice_sample=rig.voice, cue_sheet=True,
                               allow_fallbacks=["say_voice"])
        ck.finish({"output": result["output"]})
    steps = [s["step"] for s in snaps if s["step"]]
    assert [x for i, x in enumerate(steps) if i == 0 or x != steps[i - 1]] == ["prepare", "plan", "score", "snap", "picture", "audio", "encode", "film_qa", "delivery"]
    d = doc(review)
    assert d["state"] == "done" and d["command"] == "render" and d["run_id"] == ck.run_id
    assert [s["name"] for s in d["stages"]] == ["prepare", "plan", "score", "snap", "picture", "audio", "encode", "film_qa", "delivery"]
    assert all(s["status"] == "done" for s in d["stages"])


def test_assembler_reports_shots_rendered_of_total(tmp_path, monkeypatch):
    """render_segments reports progress through the checkpoint it was started under (worker threads do not inherit it)."""
    from src.core.models import NarrativeStoryboard
    from src.render.assembler import VideoAssembler
    from src.render.transitions import Segment

    asm = object.__new__(VideoAssembler)
    asm.jobs = 3
    asm.manifest, asm._clip_moods, asm._clip_corrections = None, {}, {}   # no chapter moods (C4), no corrections (C1)
    asm.width, asm.height = 1920, 1080
    asm.output, asm.hdr = "sdr709", False   # the SDR master (O2)
    asm.render_card = lambda kind, card, dur: Path(f"{kind}.mp4")
    sb = NarrativeStoryboard(title="t", theme="t", user_prompt="p", actual_duration_sec=1.0, chapters=[])
    segs = [Segment("title", 1.0, "card", None), Segment("end", 1.0, "card", None)] * 3
    ck = C.checkpoint_scope("proj", base=tmp_path / "runs")
    calls = []
    ck.add_listener(lambda ev, c, **i: calls.append((ev, i.get("done"), i.get("total"), i.get("unit"))) if ev == "progress" else None)
    with ck:
        out = asm.render_segments(sb, segs)
    assert len(out) == 6
    prog = [c for c in calls if c[0] == "progress"]
    assert prog[0][1:] == (0, 6, "shots") and prog[-1][1:] == (6, 6, "shots") and len(prog) == 7
    assert [c[1] for c in prog] == sorted(c[1] for c in prog)
