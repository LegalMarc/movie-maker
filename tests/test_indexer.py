"""The pre-indexer: stage skip and resume on a fake cache, idle pausing, deadlines, the gated transcription stage,
the opt-in captions stage and the CLI dry run. No model, no Vision, no real media."""

import json
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from src.audio import speech_gate, transcribe
from src.core import config, jobs as J
from src.core.idle import Decision, IdleGate, IdleState
from src.core.models import MediaAsset, MediaType
from src.curate import captions as CAP
from src.curate import indexer as IX
from src.curate.indexer import DONE, MISSING, SKIP, UNKNOWN, Stage


def asset(i, kind=MediaType.PHOTO, path=None):
    return MediaAsset(id=f"a{i}", file_path=str(path or f"/nonexistent/a{i}.jpg"), media_type=kind,
                      duration_sec=10.0 if kind == MediaType.VIDEO else 0.0)


@pytest.fixture(autouse=True)
def dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("MOVIE_MAKER_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setenv("MOVIE_MAKER_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.delenv("MOVIE_MAKER_MEM_BUDGET_GB", raising=False)
    J._EXCL_HELD.clear()
    yield
    J._EXCL_HELD.clear()


class FakeCache:
    """A cache directory of marker files plus a stage wired to it (status looks for the file, run writes it)."""

    def __init__(self, root: Path, name="fake", fail=(), applies=lambda a: True, **stage_kw):
        self.dir = root / name
        self.dir.mkdir()
        self.name, self.fail, self.ran = name, set(fail), []
        self.stage = Stage(name, "fake stage", self.status, self.run, **stage_kw)
        self.applies = applies

    def status(self, a):
        if not self.applies(a):
            return SKIP
        return DONE if (self.dir / a.id).exists() else MISSING

    def run(self, a):
        if a.id in self.fail:
            raise RuntimeError("boom")
        self.ran.append(a.id)
        (self.dir / a.id).write_text("x")


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def quiet(_msg):
    pass


# ----------------------------------------------------------------------------- skip and resume

def test_a_stage_skips_what_is_cached_and_fills_the_rest(tmp_path):
    c = FakeCache(tmp_path)
    assets = [asset(i) for i in range(5)]
    (c.dir / "a1").write_text("x")
    (c.dir / "a3").write_text("x")
    s = IX.run_index(assets, [c.stage], log=quiet)
    assert c.ran == ["a0", "a2", "a4"]
    st = s.stages[0]
    assert (st.done, st.computed, st.failed) == (2, 3, 0) and s.complete
    again = IX.run_index(assets, [c.stage], log=quiet)
    assert c.ran == ["a0", "a2", "a4"] and again.computed == 0           # nothing left: a second run does no work


def test_a_stopped_run_resumes_where_it_ended(tmp_path):
    c = FakeCache(tmp_path)
    assets = [asset(i) for i in range(6)]
    clock = Clock()
    original = c.run

    def run_and_tick(a):
        original(a)
        clock.t += 60.0                   # each asset takes a minute

    stage = Stage("fake", "fake", c.status, run_and_tick)
    first = IX.run_index(assets, [stage], max_minutes=2.5, clock=clock, log=quiet)
    assert first.stopped == "time limit" and c.ran == ["a0", "a1", "a2"]
    assert not first.complete
    second = IX.run_index(assets, [stage], clock=clock, log=quiet)
    assert c.ran == ["a0", "a1", "a2", "a3", "a4", "a5"] and second.complete   # only the missing ones were computed


def test_one_failing_asset_does_not_block_the_rest(tmp_path):
    c = FakeCache(tmp_path, fail={"a1"})
    logs = []
    s = IX.run_index([asset(i) for i in range(3)], [c.stage], log=logs.append)
    assert c.ran == ["a0", "a2"] and s.stages[0].failed == 1 and s.stages[0].computed == 2
    assert any("a1" in line and "boom" in line for line in logs)


def test_stages_run_in_the_order_given_and_each_has_its_own_cache(tmp_path):
    a, b = FakeCache(tmp_path, "first"), FakeCache(tmp_path, "second", applies=lambda x: x.id != "a0")
    s = IX.run_index([asset(0), asset(1)], [a.stage, b.stage], log=quiet)
    assert a.ran == ["a0", "a1"] and b.ran == ["a1"]
    assert [x.name for x in s.stages] == ["first", "second"] and s.stages[1].skip == 1


def test_parallel_batches_still_compute_every_asset_once(tmp_path):
    c = FakeCache(tmp_path)
    IX.run_index([asset(i) for i in range(9)], [c.stage], workers=4, log=quiet)
    assert sorted(c.ran) == [f"a{i}" for i in range(9)]


def test_a_model_stage_runs_one_asset_at_a_time(tmp_path):
    c = FakeCache(tmp_path, parallel=False, slot="whisper")
    seen = []
    orig = c.run
    c.stage = Stage("fake", "x", c.status, lambda a: (seen.append(a.id), orig(a)), slot="whisper", parallel=False)
    IX.run_index([asset(i) for i in range(4)], [c.stage], workers=4, log=quiet)
    assert seen == ["a0", "a1", "a2", "a3"]


# ----------------------------------------------------------------------------- dry run sweep

def test_sweep_counts_without_computing(tmp_path):
    c = FakeCache(tmp_path, applies=lambda a: a.id != "a4")
    (c.dir / "a0").write_text("x")
    counts = IX.sweep([asset(i) for i in range(5)], [c.stage])
    assert (counts[0].done, counts[0].missing, counts[0].skip, counts[0].unknown) == (1, 3, 1, 0)
    assert counts[0].pending == 3 and c.ran == []


def test_stage_selection():
    assert [s.name for s in IX.select_stages(None)] == ["dedupe", "gate", "framing", "people", "pose", "ocr", "focus", "highlights",
                                                         "transcripts"]
    assert "captions" not in [s.name for s in IX.select_stages(None)]           # opt in only
    assert [s.name for s in IX.select_stages(["transcripts", "dedupe"])] == ["dedupe", "transcripts"]   # pipeline order
    assert [s.name for s in IX.select_stages(["captions"])] == ["captions"]
    with pytest.raises(ValueError, match="unknown stage"):
        IX.select_stages(["nope"])


def test_cheapest_stages_come_first():
    names = IX.STAGE_NAMES
    assert names[0] == "dedupe" and names.index("gate") < names.index("transcripts")
    assert names.index("highlights") < names.index("transcripts") < names.index("captions")


def info(faces=0, humans=0, text_chars=0, error=None):
    return SimpleNamespace(faces=faces, humans=humans, text_chars=text_chars, error=error)


def test_dedupe_dependent_stages_report_unknown_until_dedupe_is_cached(monkeypatch):
    a = asset(1)
    monkeypatch.setattr("src.curate.dedupe.cached_info", lambda x: None)
    assert IX._status_pose(a) == UNKNOWN and IX._status_ocr(a) == UNKNOWN
    monkeypatch.setattr("src.curate.dedupe.cached_info", lambda x: info(faces=0, humans=0))
    assert IX._status_pose(a) == SKIP                                     # nobody in frame: pose never runs
    monkeypatch.setattr("src.curate.dedupe.cached_info", lambda x: info(faces=2))
    monkeypatch.setattr("src.curate.pose.is_cached", lambda x: False)
    assert IX._status_pose(a) == MISSING
    monkeypatch.setattr("src.curate.pose.is_cached", lambda x: True)
    assert IX._status_pose(a) == DONE
    monkeypatch.setattr("src.curate.dedupe.cached_info", lambda x: info(text_chars=3))
    assert IX._status_ocr(a) == SKIP                                      # too little text for the accurate pass
    monkeypatch.setattr("src.curate.dedupe.cached_info", lambda x: info(text_chars=40))
    monkeypatch.setattr("src.curate.tags.ocr_pending", lambda x, i: True)
    assert IX._status_ocr(a) == MISSING


def test_stills_and_videos_go_to_their_own_stages(monkeypatch):
    photo, video = asset(1), asset(2, MediaType.VIDEO, "/nonexistent/v.mov")
    monkeypatch.setattr("src.render.framing.is_cached", lambda p: False)
    monkeypatch.setattr("src.curate.highlights.is_cached", lambda p: False)
    monkeypatch.setattr("src.audio.speech_gate.is_cached", lambda p: False)
    assert IX._status_framing(photo) == MISSING and IX._status_framing(video) == SKIP
    assert IX._status_highlights(video) == MISSING and IX._status_highlights(photo) == SKIP
    assert IX._status_gate(video) == MISSING and IX._status_gate(photo) == SKIP


# ----------------------------------------------------------------------------- idle and deadline

def test_an_idle_run_pauses_between_assets_and_resumes(tmp_path):
    c = FakeCache(tmp_path)
    clock = Clock()
    # idle for the first asset, in use for two checks, idle again afterwards
    script = iter([IdleState(900, True, []), IdleState(900, True, []), IdleState(5, True, []), IdleState(5, True, []),
                   IdleState(900, True, [])])
    state = {"last": IdleState(900, True, [])}

    def read():
        try:
            state["last"] = next(script)
        except StopIteration:
            pass
        return state["last"]

    naps = []

    def sleep(s):
        naps.append(s)
        clock.t += s

    gate = IdleGate(600, poll_sec=30, state_fn=read, slot_fn=lambda k: Decision(True, "free"), sleep=sleep, clock=clock)
    logs = []
    s = IX.run_index([asset(i) for i in range(3)], [c.stage], idle_gate=gate, clock=clock, log=logs.append)
    assert c.ran == ["a0", "a1", "a2"] and s.complete
    assert naps and any("paused" in m for m in logs) and any("resumed" in m for m in logs)


def test_an_idle_run_that_never_gets_idle_stops_at_the_deadline(tmp_path):
    c = FakeCache(tmp_path)
    clock = Clock()

    def sleep(s):
        clock.t += s

    gate = IdleGate(600, poll_sec=30, state_fn=lambda: IdleState(5, True, []), slot_fn=lambda k: Decision(True, "free"),
                    sleep=sleep, clock=clock)
    s = IX.run_index([asset(0)], [c.stage], idle_gate=gate, max_minutes=3, clock=clock, log=quiet)
    assert c.ran == [] and s.stopped and "idle" in s.stopped


def test_the_idle_gate_asks_about_the_stage_slot(tmp_path):
    c = FakeCache(tmp_path, slot="whisper", parallel=False)
    asked = []

    def slot(kind):
        asked.append(kind)
        return Decision(True, "free")

    gate = IdleGate(600, state_fn=lambda: IdleState(900, True, []), slot_fn=slot)
    IX.run_index([asset(0), asset(1)], [c.stage], idle_gate=gate, log=quiet)
    assert asked == ["whisper", "whisper"]


# ----------------------------------------------------------------------------- transcription gets gated windows only

@pytest.fixture
def transcripts(tmp_path, monkeypatch):
    monkeypatch.setattr(transcribe, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    calls = []

    def fake_transcribe(path, start=None, end=None, language=None, model=transcribe.DEFAULT_MODEL, use_cache=True):
        calls.append((Path(path).name, start, end))
        seg = transcribe.Segment(float(start or 0.0), float(start or 0.0) + 1.0, f"words at {start}", -0.1, 0.0)
        return transcribe.Transcript(language="en", segments=[seg], source=str(path), start=start, end=end)

    monkeypatch.setattr(transcribe, "transcribe", fake_transcribe)
    verdicts = {}
    monkeypatch.setattr(speech_gate, "is_cached", lambda p: Path(p).name in verdicts)
    monkeypatch.setattr(speech_gate, "gate", lambda p, **kw: verdicts[Path(p).name])
    return calls, verdicts


def _videos(tmp_path, n):
    out = []
    for i in range(n):
        f = tmp_path / f"v{i}.mov"
        f.write_bytes(b"v" * (10 + i))
        out.append(asset(i, MediaType.VIDEO, f))
    return out


def test_the_transcripts_stage_sends_whisper_only_the_gated_windows(tmp_path, transcripts):
    calls, verdicts = transcripts
    vids = _videos(tmp_path, 3)
    verdicts["v0.mov"] = speech_gate.GateVerdict(str(vids[0].file_path), 40.0, True, True, 8.0, [[3.5, 8.5], [20.0, 25.0]])
    verdicts["v1.mov"] = speech_gate.GateVerdict(str(vids[1].file_path), 30.0, True, False, 0.0, [])           # no speech
    verdicts["v2.mov"] = speech_gate.GateVerdict(str(vids[2].file_path), 10.0, True, True, 9.0, [[0.0, 10.0]], whole_file=True)
    stage = next(s for s in IX.STAGES if s.name == "transcripts")
    assert [transcribe.is_cached(v.file_path) for v in vids] == [False, False, False]   # nothing cached: the gate decides
    s = IX.run_index(vids, [stage], log=quiet)
    assert ("v0.mov", 3.5, 8.5) in calls and ("v0.mov", 20.0, 25.0) in calls      # the two speech windows, nothing between
    assert not any(c[0] == "v1.mov" for c in calls)                              # a video without speech never reaches Whisper
    assert ("v2.mov", None, None) in calls                                       # a mostly-speech clip is one whole-file call
    assert len(calls) == 3 and s.stages[0].computed == 2 and s.stages[0].skip == 1


def test_gated_results_are_found_by_the_plain_transcribe_call(tmp_path, transcripts):
    """The planner calls ``transcribe(path)``: the merged window result sits under that whole-file key."""
    calls, verdicts = transcripts
    v = _videos(tmp_path, 1)[0]
    verdicts["v0.mov"] = speech_gate.GateVerdict(str(v.file_path), 40.0, True, True, 8.0, [[3.5, 8.5], [20.0, 25.0]])
    stage = next(s for s in IX.STAGES if s.name == "transcripts")
    IX.run_index([v], [stage], log=quiet)
    assert transcribe.is_cached(v.file_path)                                      # the whole-file key exists now
    cached = transcribe.Transcript.from_dict(json.loads(
        (transcribe.cache_dir() / f"{transcribe.cache_key(v.file_path, None, None, None)}.json").read_text()))
    assert cached.gated and [s.start for s in cached.segments] == [3.5, 20.0]
    n = len(calls)
    again = IX.run_index([v], [stage], log=quiet)
    assert len(calls) == n and again.computed == 0                                # restart: nothing to redo


def test_transcripts_already_cached_whole_file_count_as_done_without_a_gate(tmp_path, transcripts):
    calls, verdicts = transcripts
    v = _videos(tmp_path, 1)[0]
    key = transcribe.cache_dir() / f"{transcribe.cache_key(v.file_path, None, None, None)}.json"
    key.write_text("{}")
    assert IX._status_transcripts(v) == DONE
    key.unlink()
    assert IX._status_transcripts(v) == UNKNOWN                                   # no gate verdict yet
    verdicts["v0.mov"] = speech_gate.GateVerdict(str(v.file_path), 5.0, True, False)
    assert IX._status_transcripts(v) == SKIP


def test_transcribe_windows_merge_on_the_source_timeline(tmp_path, monkeypatch):
    monkeypatch.setattr(transcribe, "CACHE_DIR", tmp_path / "cache")
    f = tmp_path / "x.mov"
    f.write_bytes(b"1")
    got = []

    def fake(path, start=None, end=None, language=None, model=transcribe.DEFAULT_MODEL, use_cache=True):
        got.append((start, end))
        return transcribe.Transcript("pt" if start == 30.0 else "en", [transcribe.Segment(start, start + 1, "x")], audible=True)

    monkeypatch.setattr(transcribe, "transcribe", fake)
    tr = transcribe.transcribe_windows(f, [[30.0, 35.0], [4.0, 9.0]])
    assert got == [(30.0, 35.0), (4.0, 9.0)]
    assert [s.start for s in tr.segments] == [4.0, 30.0] and tr.gated                # sorted by source time
    # an existing whole-file entry is never overwritten
    key = transcribe.cache_dir() / f"{transcribe.cache_key(f, None, None, None)}.json"
    key.write_text(json.dumps(transcribe.Transcript("en", [], source=str(f)).to_dict()))
    monkeypatch.setattr(transcribe, "transcribe", lambda *a, **k: transcribe.Transcript("en", [transcribe.Segment(0, 1, "whole")]))
    out = transcribe.transcribe_speech(f, [[1.0, 2.0]])
    assert out.segments[0].text == "whole" and not out.gated


def test_whisper_runs_once_per_window_on_the_real_cache_path(tmp_path, monkeypatch):
    """transcribe_speech through the real transcribe(): one model call per window, none on the replay."""
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    monkeypatch.setattr(transcribe, "CACHE_DIR", tmp_path / "cache")
    wav = tmp_path / "tone.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=12", str(wav)], check=True)
    ranges = []

    def fake_model(wav_path, language, model):
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(wav_path)],
                             capture_output=True, text=True).stdout.strip()
        ranges.append(round(float(out), 1))
        return {"language": "en", "segments": [{"start": 0.0, "end": 0.5, "text": " hi", "avg_logprob": -0.1, "no_speech_prob": 0.0, "words": []}]}

    monkeypatch.setattr(transcribe, "_run_model", fake_model)
    tr = transcribe.transcribe_speech(wav, [[1.0, 3.0], [8.0, 11.0]])
    assert ranges == [2.0, 3.0]                                                    # Whisper heard 5 s of a 12 s file
    assert [round(s.start, 1) for s in tr.segments] == [1.0, 8.0]
    assert transcribe.transcribe(wav).gated and ranges == [2.0, 3.0]              # the plain call is a cache hit


# ----------------------------------------------------------------------------- captions (opt in, loads and unloads the model)

def test_the_captions_stage_loads_the_model_captions_the_missing_and_unloads(tmp_path, monkeypatch):
    monkeypatch.setattr("src.curate.tags.TAGS_DIR", tmp_path / "tags")
    monkeypatch.setattr("src.curate.tags.CAPTIONS_FILE", tmp_path / "tags" / "captions.json")
    (tmp_path / "tags").mkdir()
    (tmp_path / "tags" / "captions.json").write_text('{"a0": "done already"}')
    events = []

    @contextmanager
    def fake_session(url, model):
        events.append(("load", url, model))
        try:
            yield "the server"
        finally:
            events.append("end")

    def fake_caption(assets, server, log=print, should_continue=lambda: True):
        events.append(("caption", [a.id for a in assets], server, J.list_leases()[0]["kind"]))
        return len(assets)

    monkeypatch.setattr(CAP, "model_session", fake_session)
    monkeypatch.setattr(CAP, "caption_assets", fake_caption)
    stage = next(s for s in IX.STAGES if s.name == "captions")
    s = IX.run_index([asset(0), asset(1), asset(2)], [stage], log=quiet)
    assert events == [("load", None, None), ("caption", ["a1", "a2"], "the server", "captioner"), "end"]
    assert s.stages[0].computed == 2 and J.list_leases() == []                  # the exclusive slot is released


def test_a_captioner_that_cannot_load_fails_its_stage_and_not_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr("src.curate.tags.CAPTIONS_FILE", tmp_path / "none.json")
    monkeypatch.setattr(CAP, "model_session", lambda url, model: (_ for _ in ()).throw(CAP.CaptionerError("not installed")))
    said = []
    s = IX.run_index([asset(0)], [next(s for s in IX.STAGES if s.name == "captions")], log=said.append)
    assert (s.stages[0].failed, s.stages[0].computed) == (1, 0) and any("not installed" in x for x in said)
    assert J.list_leases() == []


def test_a_captioner_that_dies_halfway_counts_what_it_did(tmp_path, monkeypatch):
    monkeypatch.setattr("src.curate.tags.CAPTIONS_FILE", tmp_path / "captions.json")
    monkeypatch.setattr(CAP, "model_session", lambda url, model: nullcontext("the server"))

    def dies(assets, server, log, should_continue):
        (tmp_path / "captions.json").write_text('{"a0": "a cat"}')
        raise CAP.CaptionerError("the model server stopped answering")

    monkeypatch.setattr(CAP, "caption_assets", dies)
    s = IX.run_index([asset(0), asset(1), asset(2)], [next(s for s in IX.STAGES if s.name == "captions")], log=quiet)
    assert (s.stages[0].failed, s.stages[0].computed) == (2, 1) and J.list_leases() == []


def test_the_captions_stage_is_skipped_when_the_slot_is_busy_while_idle(tmp_path, monkeypatch):
    monkeypatch.setattr("src.curate.tags.CAPTIONS_FILE", tmp_path / "none.json")
    monkeypatch.setattr(CAP, "model_session", lambda url, model: pytest.fail("must not load the model"))
    monkeypatch.setattr(J, "acquire", lambda *a, **k: (_ for _ in ()).throw(J.JobBusy("held", "captioner", [])))
    gate = IdleGate(600, state_fn=lambda: IdleState(900, True, []), slot_fn=lambda k: Decision(True, "free"))
    stage = next(s for s in IX.STAGES if s.name == "captions")
    s = IX.run_index([asset(0)], [stage], idle_gate=gate, log=quiet)
    assert s.stages[0].note == "slot busy" and s.stages[0].computed == 0


def test_caption_assets_resumes_and_stops_when_told(tmp_path, monkeypatch):
    monkeypatch.setattr("src.curate.tags.TAGS_DIR", tmp_path / "tags")
    monkeypatch.setattr("src.curate.tags.CAPTIONS_FILE", tmp_path / "tags" / "captions.json")
    monkeypatch.setattr("src.curate.dedupe.analyze", lambda a: SimpleNamespace(thumb_path=str(tmp_path / f"{a.id}.jpg")))
    asked, SERVER = [], CAP.Server("http://x/v1")

    def ask(server, jpg):
        assert server is SERVER
        asked.append(jpg.name)
        return '{"caption": "a cat", "keywords": ["Cat"]}'

    keep_going = iter([True, True, False])
    done = CAP.caption_assets([asset(i) for i in range(4)], SERVER, ask_fn=ask, log=quiet, should_continue=lambda: next(keep_going))
    assert done == 2 and asked == ["a0.jpg", "a1.jpg"]
    saved = CAP.load_captions()
    assert saved["a0"] == "a cat. keywords: cat" and set(saved) == {"a0", "a1"}       # what was done is saved on stop
    asked.clear()
    CAP.caption_assets([asset(i) for i in range(4)], SERVER, ask_fn=ask, log=quiet)
    assert asked == ["a2.jpg", "a3.jpg"]                                               # the restart skips a0 and a1


# ----------------------------------------------------------------------------- CLI

def test_dry_run_prints_counts_and_computes_nothing(tmp_path, monkeypatch):
    from src import cli

    monkeypatch.setattr(IX, "load_assets", lambda d, m: [asset(0), asset(1), asset(2, MediaType.VIDEO, "/nonexistent/v.mov")])
    monkeypatch.setattr(IX, "run_index", lambda *a, **k: pytest.fail("a dry run must not run any stage"))
    r = CliRunner().invoke(cli.app, ["index", "--dry-run", "--media-dir", str(tmp_path), "--stages", "framing,highlights"])
    assert r.exit_code == 0, r.output
    assert "dry run" in r.output and "framing" in r.output and "highlights" in r.output
    assert "3 assets" in r.output


def test_the_index_command_rejects_unknown_stages(tmp_path):
    from src import cli

    r = CliRunner().invoke(cli.app, ["index", "--dry-run", "--media-dir", str(tmp_path), "--stages", "bogus"])
    assert r.exit_code != 0 and "unknown stage" in r.output.lower().replace("\n", " ")


def test_the_index_command_registers_a_run_and_refuses_a_second_one(tmp_path, monkeypatch):
    from src import cli

    monkeypatch.setattr(IX, "load_assets", lambda d, m: [asset(0)])
    seen = {}

    def fake_run(assets, stages, **kw):
        seen["runs"] = [r["name"] for r in J.list_runs()]
        seen["idle"] = kw["idle_gate"] is not None
        seen["workers"] = kw["workers"]
        return IX.IndexSummary()

    monkeypatch.setattr(IX, "run_index", fake_run)
    r = CliRunner().invoke(cli.app, ["index", "--media-dir", str(tmp_path), "--stages", "framing", "--idle", "--max-minutes", "5"])
    assert r.exit_code == 0, r.output
    assert seen == {"runs": ["index"], "idle": True, "workers": 1}                 # registered, so `jobs stop` finds it
    assert J.list_runs() == []                                                      # and unregistered on exit

    monkeypatch.setattr(J, "list_runs", lambda *a, **k: [{"name": "index", "run_id": "index-other"}])
    seen.clear()
    r = CliRunner().invoke(cli.app, ["index", "--media-dir", str(tmp_path), "--stages", "framing"])
    assert "another index run" in r.output and not seen


# ----------------------------------------------------------------------------- the is_cached helpers beside each analysis function

def test_is_cached_helpers_follow_the_cache_files_and_never_write(tmp_path, monkeypatch):
    from src.curate import dedupe, focus, highlights, people, pose, tags
    from src.render import framing

    photo = tmp_path / "p.jpg"
    photo.write_bytes(b"jpg")
    video = tmp_path / "v.mov"
    video.write_bytes(b"mov")
    a = asset(1, path=photo)
    for mod, attr in ((dedupe, "_CACHE_DIR"), (focus, "_DIR"), (people, "_DIR"), (pose, "_DIR")):
        monkeypatch.setattr(mod, attr, tmp_path / mod.__name__.split(".")[-1])
    monkeypatch.setattr(framing, "CACHE_DIR", tmp_path / "framing")
    monkeypatch.setattr(highlights, "HIGHLIGHT_CACHE_DIR", tmp_path / "highlights")
    monkeypatch.setattr(tags, "TAGS_DIR", tmp_path / "tags")

    assert not any(f(a) for f in (dedupe.is_cached, focus.is_cached, people.is_cached, pose.is_cached))
    assert not framing.is_cached(photo) and not highlights.is_cached(str(video))
    assert dedupe.cached_info(a) is None
    assert not (tmp_path / "dedupe").exists()                                     # looking never creates a cache

    key = dedupe._cache_key(a)
    (tmp_path / "dedupe").mkdir()
    (tmp_path / "dedupe" / f"{key}.json").write_text("{}")
    (tmp_path / "dedupe" / f"{key}.jpg").write_bytes(b"thumb")
    assert dedupe.is_cached(a) and dedupe.cached_info(a).asset_id == "a1"
    thumb = str(tmp_path / "dedupe" / f"{key}.jpg")
    assert not focus.is_cached(a) and not people.is_cached(a) and not pose.is_cached(a)   # need their own entries

    for mod, name in ((focus, f"{focus._key(thumb)}.json"), (people, f"{people._key(a, thumb)}.json"), (pose, f"{pose._key(thumb)}.json")):
        mod._DIR.mkdir(parents=True, exist_ok=True)
        (mod._DIR / name).write_text("[]")
    assert focus.is_cached(a) and people.is_cached(a) and pose.is_cached(a)

    framing.CACHE_DIR.mkdir()
    (framing.CACHE_DIR / f"{framing._cache_key(photo)}.json").write_text("{}")
    assert framing.is_cached(photo)
    highlights.HIGHLIGHT_CACHE_DIR.mkdir()
    highlights._cache_path(str(video)).write_bytes(b"npz")
    assert highlights.is_cached(str(video))

    text_info = SimpleNamespace(error=None, text_chars=40)
    assert tags.ocr_pending(a, text_info)
    (tmp_path / "tags").mkdir()
    (tmp_path / "tags" / f"ocr_{tags._ocr_key(a)}.txt").write_text("EXIT")
    assert not tags.ocr_pending(a, text_info)
    assert not tags.ocr_pending(a, SimpleNamespace(error=None, text_chars=2)) and not tags.ocr_pending(a, None)
