"""Resumable render (R1): checkpoints per stage in a run directory, reuse on --resume, invalidation, interruption, atomic state.

The stage functions are replaced by fakes that count their calls, so no model, ffmpeg or media is touched.
"""

import json
import os
import signal
import types
from pathlib import Path

import pytest

import src.render.checkpoint as C
import src.render.render_run as rr
from src.core.manifest import ProjectManifest
from src.core.models import Chapter, MediaType, NarrativeStoryboard, TimelineClip, VoiceoverSegment
from src.render.metadata import ChapterMark

ALL = ["prepare", "plan", "score", "snap", "picture", "audio", "encode", "film_qa", "delivery"]


class Rig:
    """A project in tmp, fake stage functions that count calls, and a ``run`` that opens a checkpoint scope."""

    # the function each stage runs, to make it fail
    HOOK = {"prepare": "prepare", "plan": "plan", "score": "score", "snap": "snap", "picture": "picture", "audio": "audio",
            "encode": "encode"}

    def __init__(self, tmp: Path, monkeypatch):
        self.tmp, self.mp = tmp, monkeypatch
        self.calls: list = []
        self.fail: dict = {}
        self.project = tmp / "proj"
        self.media = tmp / "media"
        self.out, self.cache, self.music = tmp / "out", tmp / "cache", tmp / "music"
        for d in (self.project, self.media, self.out, self.cache, self.music):
            d.mkdir(parents=True, exist_ok=True)
        (self.project / "story.yaml").write_text("title: Forty\n")
        (self.media / "a.jpg").write_bytes(b"jpg")
        self.voice = tmp / "voice.wav"
        self.voice.write_bytes(b"voice")
        self.code = "code-1"
        self.logs: list = []
        monkeypatch.setenv("MOVIE_MAKER_RUNS_DIR", str(tmp / "runs"))
        monkeypatch.setenv("MOVIE_MAKER_LOCK_DIR", str(tmp / "locks"))
        monkeypatch.setattr(C, "code_fingerprint", lambda root=None: self.code)
        for name, val in (("CACHE_DIR", self.cache), ("OUTPUT_DIR", self.out), ("MUSIC_DIR", self.music)):
            monkeypatch.setattr(rr, name, val)
        self._patch()

    # ---- fakes
    def hit(self, stage: str) -> None:
        self.calls.append(stage)
        exc = self.fail.get(stage)
        if exc is not None:
            raise exc

    def _patch(self) -> None:
        rig, mp = self, self.mp

        asset = types.SimpleNamespace(id="a", file_path=str(self.media / "a.jpg"), duration_sec=0.0)
        mp.setattr(rr, "prepare_assets", lambda media_dir, manifest: (rig.hit("prepare") or ([asset], types.SimpleNamespace(summary=lambda: "1 kept"))))
        mp.setattr(rr, "GeoClusterer", lambda: types.SimpleNamespace(
            cluster=lambda kept, manifest: [types.SimpleNamespace(cluster_id="c1", media_ids=["a"])]))

        class Synth:
            def __init__(self, cache, pronunciations=None, project_dir=None, allow_fallbacks=None):
                self.fallbacks = allow_fallbacks
        mp.setattr(rr, "VoiceSynthesizer", Synth)

        import src.qa.film_qa as fq   # the film QA stage: a stub here, the real checks are tested in tests/test_qa_*.py
        mp.setattr(fq, "qa_gate", lambda *a, **k: ({"status": "PASS", "counts": {}, "failed": [],
                                                                         "warnings": [], "blocked": False, "allowed_fail": False}))

        class Planner:
            policy = None

            def __init__(self, target):
                pass

            def plan_storyboard(self, title, clusters, kept, manifest=None, synthesizer=None, voice_sample_path=None, lineage=None):
                rig.hit("plan")
                if synthesizer.fallbacks.allows("say_voice"):
                    synthesizer.fallbacks.use("say_voice", "test", "no F5")
                wav = rig.cache / "vo_c1.wav"
                wav.write_bytes(b"narration")
                clip = TimelineClip(clip_id="c1_0", asset_id="a", source_path="/x/a.jpg", media_type=MediaType.PHOTO, duration_sec=3.0)
                vo = VoiceoverSegment(segment_id="v1", chapter_id="c1", timeline_start_sec=0.0, duration_sec=2.0, script_text="Hello.",
                                      audio_file_path=str(wav))
                return NarrativeStoryboard(title=title, theme="t", user_prompt="p", actual_duration_sec=3.0,
                                           chapters=[Chapter(chapter_id="c1", title="One", location_name="X", voiceover=vo, clips=[clip])])
        mp.setattr(rr, "StoryPlanner", Planner)

        # score (cue sheet mode) and its helpers, imported inside run_render at call time
        import src.director.sections as sections
        import src.music.ace_generator as ace
        import src.music.cue_sheet as cs
        mp.setattr(sections, "film_sections", lambda sb, policy: [{"id": "s1"}])
        mp.setattr(cs, "build_cue_sheet", lambda secs, palette: [types.SimpleNamespace(id="s1", seed=7)])
        mp.setattr(cs, "validate_cue_sheet", lambda cues: [])
        # types.SimpleNamespace is not a dataclass: give _score_inputs something asdict can take
        import dataclasses

        @dataclasses.dataclass
        class Cue:
            id: str
            seed: int
        mp.setattr(cs, "build_cue_sheet", lambda secs, palette: [Cue("s1", 7)])

        def compose(cues, path, cache_dir=None, n_candidates=3, workers=1, allow_stretch=True):
            rig.hit("score")
            Path(path).write_bytes(b"score-wav")
            return types.SimpleNamespace(path=path, hit_times=[(1.0, "entry"), (5.0, "hit")], boundaries=[10.0], cues=cues,
                                         stretched=[])
        mp.setattr(ace, "compose_score_from_cue_sheet", compose)

        import src.audio.beats as beats
        import src.director.beatsnap as bs
        mp.setattr(beats, "beat_grid", lambda score, sections=None: types.SimpleNamespace(tempo=120.0))

        def snap(sb, grid, durs, policy):
            rig.hit("snap")
            sb.actual_duration_sec += 0.5     # the snap mutates the storyboard
            return {"cuts": 3, "moved": 1}
        mp.setattr(bs, "snap_storyboard", snap)
        mp.setattr(bs, "align_title_to_hit", lambda sb, hit, durs, policy: 0.1)

        class Assembler:
            jobs = 1

            def __init__(self, cache_dir, out_dir, manifest=None, width=1920, height=1080, fps=30, fallbacks=None, **kw):
                self.metadata_mux_error = None

            def render_picture(self, sb, hit_times=()):
                from src.render import joins
                rig.hit("picture")
                g = rig.cache / "group_abc.mov"
                g.write_bytes(b"group")
                p = joins.write_concat_list([g], rig.cache / "picture_abc.concat.txt")
                return p, {"clip:c1_0": 0.0, "end": 3.0}, 6.0

            picture_members = staticmethod(__import__("src.render.assembler", fromlist=["VideoAssembler"]).VideoAssembler.picture_members)

            def final_encode(self, picture, wav, sb, starts, total, out, hit_times=None, metadata=None):
                rig.hit("encode")
                Path(out).write_bytes(b"master")
                return Path(out)
        mp.setattr(rr, "VideoAssembler", Assembler)

        def audio(sb, starts, total, synth, voice, work, score, cache_dir):
            rig.hit("audio")
            w = rig.cache / "mix.wav"
            w.write_bytes(b"mix")
            return w, {"master": {"lufs": -16.0}, "vo": []}
        mp.setattr(rr, "build_audio", audio)
        mp.setattr(rr, "_provenance_and_metadata",
                   lambda *a, **k: ({"schema": 1, "code": rig.code}, None, [ChapterMark("Opening", 0.0, 3.0)]))
        import src.render.metadata as md

        def yt(out_dir, stem, manifest, sb, marks):
            p = Path(out_dir) / f"{stem}.youtube.txt"
            p.write_text("0:00 Opening\n")
            return p, []
        mp.setattr(md, "write_youtube_file", yt)

    # ---- running
    def manifest(self, **kw) -> ProjectManifest:
        kw.setdefault("outputs", ["sdr709"])    # these tests are about the stage machinery of the SDR render; the HDR stages have their own (tests/test_hdr_review.py)
        m = ProjectManifest(title="Forty", project_id="proj", music={"palette": {"a": 1}}, **kw)
        m.root = self.project
        return m

    def run(self, resume=None, manifest=None, **kw):
        m = manifest or self.manifest()
        args = dict(voice_sample=self.voice, cue_sheet=True, allow_fallbacks=["say_voice"])
        args.update(kw)
        ck = C.checkpoint_scope("proj", resume=resume, say=self.logs.append)
        with ck:
            result = rr.run_render(m, self.media, "film.mp4", console=None, **args)
            ck.finish({"output": result["output"]})
        return result, ck

    def stages_called(self) -> list:
        return [c for c in self.calls]

    def state(self, ck) -> dict:
        return json.loads(ck.state_path.read_text())

    def stage_status(self, ck) -> dict:
        return {s["name"]: s["status"] for s in self.state(ck)["stages"]}


@pytest.fixture
def rig(tmp_path, monkeypatch):
    return Rig(tmp_path, monkeypatch)


# ------------------------------------------------------------------------------------------------ a full run

def test_full_run_records_every_stage_and_the_run_id(rig):
    result, ck = rig.run()
    assert rig.calls == ["prepare", "plan", "score", "snap", "picture", "audio", "encode"]
    st = rig.state(ck)
    assert [s["name"] for s in st["stages"]] == ALL
    assert all(s["status"] == "done" and s["fingerprint"] or s["name"] == "prepare" for s in st["stages"])
    assert st["status"] == "done"
    assert result["run_id"] == ck.run_id
    assert json.loads((rig.out / "film.render.json").read_text())["run_id"] == ck.run_id
    assert (ck.dir / "plan.storyboard.json").is_file() and (ck.dir / "snap.storyboard.json").is_file()
    # the snapped storyboard (not the plan) is what is stored for the picture stage to read
    assert NarrativeStoryboard.model_validate_json((ck.dir / "snap.storyboard.json").read_text()).actual_duration_sec == 3.5
    assert (rig.out / "film.render.json").is_file() and (rig.out / "film.storyboard.json").is_file()


def test_a_new_run_without_resume_redoes_everything(rig):
    r1, c1 = rig.run()
    rig.calls.clear()
    r2, c2 = rig.run()
    assert rig.calls == ["prepare", "plan", "score", "snap", "picture", "audio", "encode"]
    assert c1.run_id != c2.run_id and r2["resumed_stages"] == []


# ------------------------------------------------------------------------------------------ kill and resume

@pytest.mark.parametrize("k", ["plan", "score", "snap", "picture", "audio", "encode"])
def test_resume_after_a_crash_in_stage_k_redoes_only_k_onward(rig, k):
    rig.fail[k] = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        rig.run()
    assert rig.calls[-1] == k
    failed_run = C.list_runs("proj")[0]["run_id"]
    rig.calls.clear()
    del rig.fail[k]
    result, ck = rig.run(resume="latest")
    done_before = ALL[1:ALL.index(k)]            # prepare always runs; the stages between it and k were done
    redone = ALL[ALL.index(k):-2]                # film_qa is a stub and delivery has no presets here: no calls
    assert rig.calls == ["prepare"] + redone
    assert result["resumed_stages"] == done_before
    assert rig.stage_status(ck) == {n: "done" for n in ALL}
    assert result["run_id"] == ck.run_id == failed_run          # the resume continues the same run directory


def test_the_failed_stage_and_its_traceback_are_recorded(rig):
    rig.fail["picture"] = RuntimeError("boom in picture")
    with pytest.raises(RuntimeError):
        rig.run()
    runs = C.list_runs("proj")
    assert len(runs) == 1
    st = runs[0]
    by = {s["name"]: s for s in st["stages"]}
    assert st["status"] == "failed"
    assert [by[n]["status"] for n in ("prepare", "plan", "score", "snap")] == ["done"] * 4
    assert by["picture"]["status"] == "failed"
    assert "boom in picture" in by["picture"]["error"]["message"]
    assert any("RuntimeError" in line for line in by["picture"]["error"]["traceback_tail"])
    assert by["audio"]["status"] == "pending" and by["encode"]["status"] == "pending"


def test_keyboard_interrupt_and_sigterm_mark_the_stage_failed_with_the_reason(rig):
    rig.fail["audio"] = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        rig.run()
    st = C.list_runs("proj")[0]
    audio = next(s for s in st["stages"] if s["name"] == "audio")
    assert audio["status"] == "failed" and "KeyboardInterrupt" in audio["error"]["message"]
    assert st["status"] == "interrupted"

    rig.fail["audio"] = SystemExit(128 + int(signal.SIGTERM))
    with pytest.raises(SystemExit):
        rig.run(resume="latest")
    st = C.list_runs("proj")[0]
    audio = next(s for s in st["stages"] if s["name"] == "audio")
    assert audio["status"] == "failed" and "SIGTERM" in audio["error"]["message"]
    assert next(s for s in st["stages"] if s["name"] == "picture")["status"] == "done"


def test_a_real_sigterm_unwinds_the_stage(rig):
    prev = signal.signal(signal.SIGTERM, signal.SIG_DFL)   # the scope installs its handler only over the default one
    try:
        def term():
            os.kill(os.getpid(), signal.SIGTERM)
        rig.fail["picture"] = None
        orig = rig.hit

        def hit(stage):
            if stage == "picture":
                term()
            orig(stage)
        rig.hit = hit
        with pytest.raises(SystemExit) as ei:
            rig.run()
        assert ei.value.code == 128 + int(signal.SIGTERM)
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL   # handler restored
    finally:
        signal.signal(signal.SIGTERM, prev)
    st = C.list_runs("proj")[0]
    pic = next(s for s in st["stages"] if s["name"] == "picture")
    assert pic["status"] == "failed" and "SIGTERM" in pic["error"]["message"]


def test_a_resume_that_follows_a_kill_nine_treats_the_running_stage_as_unfinished(rig):
    rig.fail["picture"] = RuntimeError("x")
    with pytest.raises(RuntimeError):
        rig.run()
    path = C.list_runs("proj")[0]["run_id"]
    sp = Path(os.environ["MOVIE_MAKER_RUNS_DIR"]) / "proj" / path / "state.json"
    st = json.loads(sp.read_text())
    for s in st["stages"]:
        if s["name"] == "picture":
            s.update(status="running", error=None)       # what a SIGKILL leaves behind
    st["status"] = "running"
    st["pid"] = 999999999
    sp.write_text(json.dumps(st))
    rig.fail.clear()
    rig.calls.clear()
    result, ck = rig.run(resume="latest")
    assert rig.calls == ["prepare", "picture", "audio", "encode"]


def test_resume_prints_what_is_reused_and_why_the_first_rerun_stage_reruns(rig):
    rig.fail["audio"] = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        rig.run()
    rig.fail.clear()
    rig.logs.clear()
    rig.run(resume="latest")
    text = "\n".join(rig.logs)
    assert "resume: continuing run" in text
    for name in ("plan", "score", "snap", "picture"):
        assert f"resume: stage {name}: reused" in text
    assert "resume: stage audio: re-run (earlier attempt failed (RuntimeError: boom))" in text


# ------------------------------------------------------------------------------------------- invalidation

def _resume_after_clean_run(rig, mutate, **run_kw):
    """Finish a run, change an input, resume it; return (result, calls)."""
    rig.run()
    rig.calls.clear()
    # a run that completed is not resumable by "latest"; resume it by id
    run_id = C.list_runs("proj")[0]["run_id"]
    mutate()
    result, ck = rig.run(resume=run_id, **run_kw)
    return result, ck


def test_nothing_changed_reuses_every_stage_but_prepare(rig):
    result, ck = _resume_after_clean_run(rig, lambda: None)
    assert rig.calls == ["prepare"]
    assert result["resumed_stages"] == ["plan", "score", "snap", "picture", "audio", "encode", "film_qa", "delivery"]   # the last two are counted too
    assert result["output"] == str(rig.out / "film.mp4")
    assert result["chapters"] == [["Opening", 0.0, 3.0]] and result["youtube_file"].endswith("film.youtube.txt")
    assert result["provenance"] == {"schema": 1, "code": "code-1"}
    assert result["beat_snap"] == {"cuts": 3, "moved": 1}


def test_changing_story_yaml_reruns_the_plan_and_everything_after(rig):
    result, ck = _resume_after_clean_run(rig, lambda: (rig.project / "story.yaml").write_text("title: Forty, edited\n"))
    # the fake plan returns the same storyboard, so score and snap (which read only the plan's output) stay valid;
    # picture, audio and encode also read the project files and must run again
    assert rig.calls == ["prepare", "plan", "picture", "audio", "encode"]
    assert "story.yaml" in "\n".join(rig.logs)


def test_the_plan_stage_names_the_changed_input(rig):
    rig.run()
    run_id = C.list_runs("proj")[0]["run_id"]
    (rig.project / "story.yaml").write_text("title: Forty, edited\n")
    rig.logs.clear()
    rig.run(resume=run_id)
    line = next(x for x in rig.logs if "stage plan" in x)
    assert "re-run" in line and "inputs changed" in line and "story.yaml" in line and "manifest" not in line.split("changed:")[0]


@pytest.mark.parametrize("what", ["media", "voice", "code", "decisions"])
def test_other_inputs_invalidate_the_plan(rig, what):
    def mutate():
        if what == "media":
            (rig.media / "b.jpg").write_bytes(b"new photo")
        elif what == "voice":
            rig.voice.write_bytes(b"another sample")
        elif what == "code":
            rig.code = "code-2"
        else:
            (rig.project / "review").mkdir()
            (rig.project / "review" / "decisions.json").write_text(json.dumps({"version": 1, "assets": {"a": {"rating": 5}}}))
    _resume_after_clean_run(rig, mutate)
    assert "plan" in rig.calls and "audio" in rig.calls
    if what != "voice":                       # the voice sample does not change the picture
        assert "picture" in rig.calls


def test_ignore_code_lets_a_code_change_through(rig):
    rig.run()
    run_id = C.list_runs("proj")[0]["run_id"]
    rig.code = "code-2"
    rig.calls.clear()
    ck = C.checkpoint_scope("proj", resume=run_id, say=rig.logs.append, ignore_code=True)
    with ck:
        rr.run_render(rig.manifest(), rig.media, "film.mp4", voice_sample=rig.voice, cue_sheet=True, allow_fallbacks=["say_voice"])
    assert rig.calls == ["prepare"]


def test_changing_a_score_option_reruns_the_score_and_what_reads_it(rig):
    rig.run()
    run_id = C.list_runs("proj")[0]["run_id"]
    rig.calls.clear()
    # same run, now asked to skip the music: the plan stays, the score stage's fingerprint no longer matches
    result, ck = rig.run(resume=run_id, skip_music=True)
    action = {e["stage"]: e["action"] for e in ck.events}
    assert action == {"prepare": "run", "plan": "reused", "score": "run", "snap": "run", "picture": "run", "audio": "run", "encode": "run",
                      "film_qa": "reused", "delivery": "reused"}   # the fake encode wrote the same master, so its QA stands
    assert rig.calls == ["prepare", "picture", "audio", "encode"]     # no ACE call, nothing to snap to; picture follows the unsnapped plan
    assert result["beat_snap"] is None


def test_a_changed_palette_reruns_the_score(rig):
    rig.run()
    run_id = C.list_runs("proj")[0]["run_id"]
    rig.calls.clear()
    m = rig.manifest()
    m.music.palette = {"a": 2}
    rig.run(resume=run_id, manifest=m)
    assert "score" in rig.calls


def test_a_missing_output_file_invalidates_its_stage(rig):
    rig.run()
    run_id = C.list_runs("proj")[0]["run_id"]
    (rig.cache / "picture_abc.concat.txt").unlink()
    rig.calls.clear()
    result, ck = rig.run(resume=run_id)
    # picture is rebuilt; the fake rebuilds the same path and timeline, so the stages that read only those values stay valid
    assert rig.calls == ["prepare", "picture"]
    assert result["resumed_stages"] == ["plan", "score", "snap", "audio", "encode", "film_qa", "delivery"]


def test_a_missing_score_or_narration_file_invalidates_its_stage(rig):
    rig.run()
    run_id = C.list_runs("proj")[0]["run_id"]
    (rig.music / "score_cues_proj.wav").unlink()
    rig.calls.clear()
    rig.run(resume=run_id)
    assert rig.calls[:2] == ["prepare", "score"]
    run_id = C.list_runs("proj")[0]["run_id"]
    (rig.cache / "vo_c1.wav").unlink()
    rig.calls.clear()
    rig.run(resume=run_id)
    assert rig.calls[:2] == ["prepare", "plan"]


def test_a_file_changed_on_disk_is_not_trusted(rig):
    rig.run()
    run_id = C.list_runs("proj")[0]["run_id"]
    (rig.cache / "mix.wav").write_bytes(b"someone else wrote this")
    rig.calls.clear()
    rig.logs.clear()
    rig.run(resume=run_id)
    assert rig.calls == ["prepare", "audio"]
    assert any("output changed on disk" in x for x in rig.logs)


def test_a_missing_stored_storyboard_invalidates_the_plan(rig):
    rig.run()
    run_id = C.list_runs("proj")[0]["run_id"]
    (Path(os.environ["MOVIE_MAKER_RUNS_DIR"]) / "proj" / run_id / "plan.storyboard.json").unlink()
    rig.calls.clear()
    rig.run(resume=run_id)
    assert rig.calls[:2] == ["prepare", "plan"]


def test_fallbacks_used_in_a_reused_stage_are_still_reported(rig):
    first, _ = rig.run()
    assert [e["kind"] for e in first["fallbacks"]] == ["say_voice"]
    run_id = C.list_runs("proj")[0]["run_id"]
    rig.calls.clear()
    second, _ = rig.run(resume=run_id)
    assert "plan" not in rig.calls
    assert [e["kind"] for e in second["fallbacks"]] == ["say_voice"]


# ----------------------------------------------------------------------------------------- finding the run

def test_latest_skips_finished_runs_and_picks_the_newest_unfinished(rig, monkeypatch):
    rig.run()                                   # finished: never resumed by "latest"
    rig.fail["picture"] = RuntimeError("x")
    with pytest.raises(RuntimeError):
        rig.run()
    unfinished = [r for r in C.list_runs("proj") if r["status"] != "done"]
    assert len(unfinished) == 1
    rig.fail.clear()
    ck = C.checkpoint_scope("proj", resume="latest")
    assert ck.run_id == unfinished[0]["run_id"] and ck.resuming


def test_resume_with_nothing_unfinished_starts_a_new_run(rig):
    rig.run()
    msgs: list = []
    ck = C.checkpoint_scope("proj", resume="latest", say=msgs.append)
    assert not ck.resuming and any("starting a new one" in m for m in msgs)


def test_resume_unknown_run_id_is_an_error(rig):
    with pytest.raises(C.ResumeError, match="no run"):
        C.checkpoint_scope("proj", resume="nope")


def test_a_run_whose_process_is_alive_is_not_resumed(rig):
    rig.fail["picture"] = RuntimeError("x")
    with pytest.raises(RuntimeError):
        rig.run()
    run_id = C.list_runs("proj")[0]["run_id"]
    sp = Path(os.environ["MOVIE_MAKER_RUNS_DIR"]) / "proj" / run_id / "state.json"
    from src.core.jobs import ps_identity
    parent = os.getppid()
    st = json.loads(sp.read_text())
    st["pid"], st["proc_start"] = parent, ps_identity(parent)[0]       # a live process that is not this one
    sp.write_text(json.dumps(st))
    with pytest.raises(C.ResumeError, match="still running"):
        C.checkpoint_scope("proj", resume=run_id)


# ----------------------------------------------------------------------------------------------- atomicity

def test_state_json_is_atomic_when_the_write_crashes(tmp_path, monkeypatch):
    path = tmp_path / "run" / "state.json"
    C.write_json_atomic(path, {"v": 1, "stages": []})
    before = path.read_text()

    def boom(src, dst):
        raise OSError("disk went away")
    monkeypatch.setattr(C.os, "replace", boom)
    with pytest.raises(OSError):
        C.write_json_atomic(path, {"v": 2, "stages": ["x" * 1000]})
    monkeypatch.undo()
    assert path.read_text() == before
    assert json.loads(path.read_text())["v"] == 1
    assert [p.name for p in path.parent.iterdir()] == ["state.json"]       # the temporary file is gone


def test_a_crash_while_serializing_leaves_the_old_state(tmp_path):
    path = tmp_path / "state.json"
    C.write_json_atomic(path, {"ok": True})

    class Bad:
        def __str__(self):
            raise RuntimeError("cannot serialize")
    with pytest.raises(RuntimeError):
        C.write_json_atomic(path, {"bad": Bad()})
    assert json.loads(path.read_text()) == {"ok": True}
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


def test_state_is_valid_json_after_every_stage(rig, monkeypatch):
    seen: list = []
    real = C.write_json_atomic

    def spy(path, data):
        real(path, data)
        seen.append(json.loads(Path(path).read_text()))
    monkeypatch.setattr(C, "write_json_atomic", spy)
    rig.run()
    assert len(seen) >= len(ALL) * 2
    assert seen[-1]["status"] == "done"


# ------------------------------------------------------------------------------------------ no scope, CLI

def test_without_a_scope_nothing_is_recorded_and_nothing_reused(rig, monkeypatch):
    monkeypatch.chdir(rig.tmp)      # a stray blob would land in the working directory
    result = rr.run_render(rig.manifest(), rig.media, "film.mp4", voice_sample=rig.voice, cue_sheet=True, allow_fallbacks=["say_voice"])
    assert result["run_id"] is None
    assert not (Path(os.environ["MOVIE_MAKER_RUNS_DIR"]) / "proj").exists()
    assert not list(rig.tmp.glob("*.storyboard.json"))
    assert rig.calls == ["prepare", "plan", "score", "snap", "picture", "audio", "encode"]


def test_cli_resume_flag(rig, monkeypatch, tmp_path):
    from typer.testing import CliRunner

    import src.cli as cli

    seen = {}

    def scope(project_id, resume=None, say=None, ignore_code=False, **kw):
        seen.update(project=project_id, resume=resume, ignore=ignore_code)
        return _FakeScope()

    class _FakeScope:
        run_id = "r1"
        state_path = tmp_path / "state.json"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def finish(self, result=None):
            seen["finished"] = result

    monkeypatch.setattr(C, "checkpoint_scope", scope)
    monkeypatch.setattr(cli, "_manifest", lambda p: types.SimpleNamespace(output_filename="o.mp4", voice={}, project_id="pp"))
    monkeypatch.setattr(cli, "resolve_media_dir", lambda m, d: tmp_path)
    monkeypatch.setattr(cli, "_voice_sample", lambda m=None: None)
    monkeypatch.setattr(rr, "run_render", lambda *a, **k: {"output": "o", "duration_sec": 1, "shots": 1, "master": {}})
    runner = CliRunner()
    assert runner.invoke(cli.app, ["render", "--project", "p"]).exit_code == 0
    assert seen["resume"] is None and seen["project"] == "pp" and seen["finished"]["output"] == "o"
    assert runner.invoke(cli.app, ["render", "--project", "p", "--resume"]).exit_code == 0
    assert seen["resume"] == "latest"
    assert runner.invoke(cli.app, ["render", "--project", "p", "--resume", "20261007T101500-ab12"]).exit_code == 0
    assert seen["resume"] == "20261007T101500-ab12"
    r = runner.invoke(cli.app, ["render", "--project", "p", "--resume", "--resume-ignore-code"])
    assert r.exit_code == 0 and seen["resume"] == "latest" and seen["ignore"] is True


def test_cli_resume_unknown_run_is_a_usage_error(rig, monkeypatch, tmp_path):
    from typer.testing import CliRunner

    import src.cli as cli

    monkeypatch.setattr(cli, "_manifest", lambda p: types.SimpleNamespace(output_filename="o.mp4", voice={}, project_id="pp"))
    monkeypatch.setattr(cli, "resolve_media_dir", lambda m, d: tmp_path)
    monkeypatch.setattr(cli, "_voice_sample", lambda m=None: None)
    r = CliRunner().invoke(cli.app, ["render", "--project", "p", "--resume", "nope"])
    assert r.exit_code != 0 and "no run" in r.output


def test_file_identity_changes_when_a_fixed_path_is_rewritten_with_the_same_start(tmp_path):
    """A newer run rewriting the score or mix at the same path (same size, same first MiB) must not pass as the old file."""
    import os
    from src.render.checkpoint import file_identity
    f = tmp_path / "mix.wav"
    f.write_bytes(b"\0" * 2_000_000)
    before = file_identity(f)
    f.write_bytes(b"\0" * 1_500_000 + b"\1" * 500_000)   # same size, same head, different tail
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert file_identity(f) != before


def test_a_missing_join_group_re_renders_the_picture(rig):
    """The picture is a concat list of group files; a group removed (by `movie-maker clean`, say) is caught on resume."""
    rig.run()
    (rig.cache / "group_abc.mov").unlink()
    rig.calls.clear()
    result, ck = rig.run(resume=C.list_runs("proj")[0]["run_id"])
    assert "picture" in rig.calls and "plan" not in rig.calls


# ------------------------------------------------------------------------------------------------ the disk check right after the plan (M2)

def test_the_disk_is_checked_right_after_the_plan_before_the_score_and_the_rest(rig, monkeypatch):
    import shutil
    from collections import namedtuple

    from src.render import diskbudget as DB
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(0, 0, 0))
    monkeypatch.setattr(DB, "reclaimable_gib", lambda: None)
    with pytest.raises(DB.DiskBudgetError) as e:
        rig.run()
    assert "checked right after the plan" in str(e.value) and "movie-maker clean" in str(e.value)
    assert rig.calls == ["prepare", "plan"] or rig.calls[-1] == "plan", rig.calls
    assert "score" not in rig.calls and "snap" not in rig.calls and "picture" not in rig.calls, "nothing after the plan was started"


def test_a_resume_that_already_holds_picture_data_gets_a_warning_not_a_refusal(rig, monkeypatch, caplog):
    import logging
    caplog.set_level(logging.INFO)
    import shutil
    from collections import namedtuple

    from src.render import diskbudget as DB
    rig.run()                                          # a finished run: its checkpoint holds the picture stage
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(0, 0, 0))
    monkeypatch.setattr(DB, "reclaimable_gib", lambda: None)
    caplog.clear()
    result, ck = rig.run(resume=C.list_runs("proj")[0]["run_id"])
    assert result["output"] and "WARNING (disk)" in caplog.text


def test_allow_low_disk_turns_the_early_refusal_into_a_warning(rig, monkeypatch, caplog):
    import logging
    caplog.set_level(logging.INFO)
    import shutil
    from collections import namedtuple

    from src.render import diskbudget as DB
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(0, 0, 0))
    monkeypatch.setattr(DB, "reclaimable_gib", lambda: None)
    result, ck = rig.run(allow_low_disk=True)
    assert result["output"] and "WARNING (disk)" in caplog.text
