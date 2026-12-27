"""Film QA: results and report, the whole run on a tiny master made with ffmpeg, the render gate, the CLI, and (slow)
the real v6 master."""

import json
import subprocess
from pathlib import Path

import pytest

from qa_fixtures import FFMPEG
from src.core.models import Chapter, MapSceneSpec, MediaType, NarrativeStoryboard, SentenceSpan, TimelineClip, VoiceoverSegment
from src.director import layout as L
from src.qa import film_qa
from src.qa.results import QAReport, Status, failed, passed, verdict, warned
from src.qa.timeline import build_timeline

REPO = Path(__file__).resolve().parents[1]
V6 = REPO / "data" / "outputs" / "sample_trip_directors_cut_v6.mp4"


# ---------------------------------------------------------------------------- results

def test_verdict_picks_the_worst_and_caps_the_detail():
    assert verdict("x", [], [], "fine").status is Status.PASS
    assert verdict("x", [], [("w", [2.0])], "fine").status is Status.WARN
    res = verdict("x", [("bad", [9.0])], [("w", [2.0])], "fine")
    assert res.status is Status.FAIL and res.timestamps == [2.0, 9.0] and res.detail == "bad; w"
    many = verdict("x", [(f"f{i}", [float(i)]) for i in range(12)], [], "fine")
    assert many.detail.endswith("and 4 more") and len(many.data["items"]) == 12


def test_report_exit_code_summary_and_markdown():
    rep = QAReport("m.mp4", [passed("a"), warned("b", "careful", [3.0]), failed("c", "broken | here", [7.5, 8.0])], seconds=12.3)
    assert rep.status is Status.FAIL and rep.exit_code == 1 and rep.counts == {"PASS": 1, "WARN": 1, "FAIL": 1}
    s = rep.summary("/x/m.qa.json")
    assert s["status"] == "FAIL" and s["blocked"] and not s["allowed_fail"] and s["failed"][0]["name"] == "c" and s["warnings"] == ["b"]
    assert s["report"] == "/x/m.qa.json" and s["failed"][0]["timestamps"] == [7.5, 8.0]
    s2 = rep.summary(allow_fail=True)
    assert not s2["blocked"] and s2["allowed_fail"]
    assert "| c | FAIL | broken / here |" in rep.to_markdown()
    ok = QAReport("m.mp4", [passed("a"), warned("b", "w")])
    assert ok.exit_code == 0 and not ok.summary()["blocked"]
    assert json.loads(json.dumps(rep.as_dict()))["checks"][2]["timestamps"] == [7.5, 8.0]


# ------------------------------------------------------------------- the timeline

def tiny_storyboard(bare=False):
    def clip(i, dur, **kw):
        return TimelineClip(clip_id=f"c{i}", asset_id=f"a{i}", source_path=f"/nowhere/{i}.jpg", media_type=MediaType.PHOTO, duration_sec=dur, **kw)

    vo = VoiceoverSegment(segment_id="v", chapter_id="ch1", timeline_start_sec=0, duration_sec=3.0, script_text="Hello there. Goodbye.",
                          sentences=[SentenceSpan(index=0, text="Hello there.", start_sec=0.0, end_sec=1.2), SentenceSpan(index=1, text="Goodbye.", start_sec=1.5, end_sec=2.2)])
    ch = Chapter(chapter_id="ch1", title="One", location_name="x", clips=[clip(0, 3.0), clip(1, 3.0, transition_in="dissolve", is_breathing=True)], voiceover=vo,
                 map_scene=MapSceneSpec(scene_id="m", title="One", from_lat=0, from_lon=0, to_lat=1, to_lon=1, duration_sec=2.0, pin_label="Here"))
    if bare:   # no map scene, no breathing shot: the cue-sheet sections cannot be built, the QA still can
        ch.map_scene = None
        ch.clips[1].is_breathing = False
    sb = NarrativeStoryboard(title="t", theme="", user_prompt="", chapters=[ch])
    L.apply_layout(sb)
    return sb


def test_the_timeline_comes_from_the_layout_and_places_narration():
    sb = tiny_storyboard()
    tl = build_timeline(sb)
    # map 0 to 2 s, a 0.4 s dip into c0 (1.6 s), a 0.4 s dissolve into c1 (4.2 s)
    assert tl.total == pytest.approx(7.2) and [s.clip_id for s in tl.shots] == ["c0", "c1"]
    assert tl.shots[0].start == pytest.approx(1.6) and tl.shots[0].mid == pytest.approx(3.1)
    assert tl.shots[1].start == pytest.approx(4.2) and tl.shots[1].mid == pytest.approx(5.9)   # alone on screen after the dissolve
    assert [(round(n.start, 2), round(n.end, 2)) for n in tl.narration] == [(2.4, 3.6), (3.9, 4.6)]
    assert tl.chapters["ch1"] == (0.0, pytest.approx(7.2))
    assert [(s.kind, round(s.start, 2), round(s.end, 2)) for s in tl.spans] == [("map", 0.0, 2.0), ("dip", 1.6, 2.0)]


def test_a_chapter_without_a_map_still_gets_a_timeline():
    tl = build_timeline(tiny_storyboard(bare=True))
    assert [s["id"] for s in tl.sections] == ["ch1"] and tl.shots[0].start == pytest.approx(0.0)
    assert [(round(n.start, 2), round(n.end, 2)) for n in tl.narration] == [(0.8, 2.0), (2.3, 3.0)]


# ------------------------------------------------------------- a whole run, tiny master

@pytest.fixture(scope="module")
def tiny_master(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny")
    out = d / "tiny.mp4"
    subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=7.2", "-f", "lavfi", "-i", "sine=f=440:r=48000:d=7.2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-shortest", str(out)], check=True)
    sb = tiny_storyboard()
    (d / "tiny.storyboard.json").write_text(sb.model_dump_json())
    return out, sb


NAMES = ["sideways frames", "repeated moments", "frozen frames", "black frames", "colour: clipped highlights", "colour: crushed blacks",
         "colour: skin tones", "colour: white balance", "colour: jumps at cuts", "clicks", "dialogue over narration", "section loudness",
         "narration level", "title safe areas", "timeline match"]


def test_run_qa_runs_every_check_and_reports_the_validator_rows(tiny_master):
    master, sb = tiny_master
    rep = film_qa.run_qa(master, sb, spec={"duration": {"target_sec": 7.2}})
    names = [r.name for r in rep.results]
    assert names[:len(NAMES)] == NAMES
    assert sum(n.startswith("validator: ") for n in names) >= 12
    by = {r.name: r for r in rep.results}
    assert by["timeline match"].status is Status.PASS and by["dialogue over narration"].status is Status.PASS
    assert by["sideways frames"].status is Status.PASS
    assert by["repeated moments"].status is Status.FAIL and "near-identical" in by["repeated moments"].detail   # one test pattern under both shots
    assert by["clicks"].status is Status.PASS
    assert by["validator: video size"].status is Status.FAIL     # 640x360 against the 1920x1080 delivery spec: the validator's rows are real
    assert rep.status is Status.FAIL and rep.exit_code == 1
    assert set(rep.timings) == {"picture", "freeze and black", "audio", "title safe", "validator"}


def test_the_colour_rows_use_the_picture_stage_frames_and_run_without_vision(tiny_master, monkeypatch):
    master, sb = tiny_master
    rep = film_qa.run_qa(master, sb)
    colour = {r.name: r for r in rep.results if r.name.startswith("colour: ")}
    assert len(colour) == 5 and all(r.status is Status.PASS for r in colour.values())
    assert colour["colour: clipped highlights"].data["shots"] == 2
    from src.qa import vision
    monkeypatch.setattr(vision, "available", lambda: False)
    rep = film_qa.run_qa(master, sb)
    by = {r.name: r for r in rep.results}
    assert by["colour: skin tones"].status is Status.WARN and "Vision is not available" in by["colour: skin tones"].detail
    assert by["colour: clipped highlights"].status is Status.PASS and by["sideways frames"].status is Status.WARN


def test_a_stage_that_crashes_becomes_a_failed_row_not_an_exception(tiny_master, monkeypatch):
    master, sb = tiny_master
    monkeypatch.setattr(film_qa, "audio_checks", lambda m, t: (_ for _ in ()).throw(RuntimeError("boom")))
    rep = film_qa.run_qa(master, sb)
    row = [r for r in rep.results if r.name == "audio (could not run)"]
    assert row and row[0].status is Status.FAIL and "boom" in row[0].detail


def test_the_gate_blocks_a_failed_master_unless_allowed(tiny_master):
    master, sb = tiny_master
    blocked = film_qa.qa_gate(master, sb, None, None, allow_fail=False)
    assert blocked["status"] == "FAIL" and blocked["blocked"] and not blocked["allowed_fail"] and blocked["failed"]
    assert Path(blocked["report"]).exists() and Path(blocked["report"]).name == "tiny.qa.json"
    assert json.loads(Path(blocked["report"]).read_text())["status"] == "FAIL"
    allowed = film_qa.qa_gate(master, sb, None, None, allow_fail=True)
    assert not allowed["blocked"] and allowed["allowed_fail"] and allowed["status"] == "FAIL"


def test_a_qa_that_cannot_run_counts_as_a_failure(tiny_master, monkeypatch):
    master, sb = tiny_master
    monkeypatch.setattr(film_qa, "run_qa", lambda *a, **k: (_ for _ in ()).throw(OSError("disk gone")))
    res = film_qa.qa_gate(master, sb, None, None)
    assert res["blocked"] and "disk gone" in res["failed"][0]["detail"]
    assert not film_qa.qa_gate(master, sb, None, None, allow_fail=True)["blocked"]


def test_storyboard_and_render_are_found_beside_the_master(tiny_master):
    master, sb = tiny_master
    assert film_qa.load_storyboard(master).chapters[0].chapter_id == "ch1"
    assert film_qa.load_render(master) is None
    with pytest.raises(FileNotFoundError):
        film_qa.load_storyboard(master.with_name("missing.mp4"))


# ---------------------------------------------------------------------------- wiring

def test_the_render_run_calls_the_gate_and_the_cli_exposes_both_commands():
    src = (REPO / "src" / "render" / "render_run.py").read_text()
    assert "allow_qa_fail: bool = False" in src and "qa = qa_gate(out, sb, result, manifest, allow_qa_fail, say)" in src
    assert 'result["qa"] = qa' in src
    assert src.index('result["qa"]') < src.index('.render.json")).write_text')    # recorded before render.json is written
    from typer.testing import CliRunner
    from src.cli import app
    r = CliRunner().invoke(app, ["qa", "--help"])
    assert r.exit_code == 0 and "--master" in r.output and "--json" in r.output
    r = CliRunner().invoke(app, ["render", "--help"])
    assert r.exit_code == 0 and "--allow-qa-fail" in r.output


def test_the_cli_exits_non_zero_when_the_render_is_blocked(monkeypatch, tmp_path):
    from typer.testing import CliRunner
    import src.cli as cli
    import src.render.render_run as rr
    monkeypatch.setattr(cli, "_manifest", lambda p: type("M", (), {"output_filename": "x.mp4", "pronunciations": None})())
    monkeypatch.setattr(cli, "resolve_media_dir", lambda m, d: tmp_path)
    monkeypatch.setattr(cli, "_voice_sample", lambda m=None: None)
    seen = {}

    def fake(manifest, media_dir, name, **kw):
        seen.update(kw)
        return {"output": "x.mp4", "duration_sec": 1, "shots": 1, "master": {},
                "qa": {"status": "FAIL", "blocked": not kw["allow_qa_fail"], "failed": [{"name": "clicks", "detail": "click at 3.000 s", "timestamps": [3.0]}]}}
    monkeypatch.setattr(rr, "run_render", fake)
    res = CliRunner().invoke(cli.app, ["render", "--project", "p"])
    assert res.exit_code == 1 and "clicks" in res.output and "click at 3.000 s" in res.output and seen["allow_qa_fail"] is False
    res = CliRunner().invoke(cli.app, ["render", "--project", "p", "--allow-qa-fail"])
    assert res.exit_code == 0 and seen["allow_qa_fail"] is True


# ------------------------------------------------------------------------- real film

@pytest.mark.slow
@pytest.mark.skipif(not V6.exists(), reason="the v6 master is only in the main checkout")
def test_the_v6_master_has_no_fail(tmp_path):
    sb = film_qa.load_storyboard(V6)
    spec = json.loads((V6.parents[2] / "projects" / "sample_trip" / "validation_spec.json").read_text())
    rep = film_qa.run_qa(V6, sb, film_qa.load_render(V6), spec)
    assert not rep.failed, [(r.name, r.detail) for r in rep.failed]
    assert rep.seconds < 180
