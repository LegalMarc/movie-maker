"""Q3 request protocol: the page writes review/preview_requests/<id>.json, the watcher answers in review/media/previews. Renderers are fakes."""
import json
import os
import time
from pathlib import Path

import pytest

from src.editorial.watch import PreviewWatcher, ReviewWatcher
from src.render.preview import PreviewError
from src.voice.pron_watch import PronWatcher


def request(proj: Path, rid: str, **kw):
    d = proj / "review" / "preview_requests"
    d.mkdir(parents=True, exist_ok=True)
    body = {"id": rid, "chapter": "cluster_3", "height": 540, "requested_at": "2026-10-07T10:00:00+00:00"}
    body.update(kw)
    (d / f"{rid}.json").write_text(json.dumps(body))


def result(proj: Path, rid: str) -> dict:
    return json.loads((proj / "review" / "media" / "previews" / f"{rid}.json").read_text())


class Fake:
    def __init__(self, fail=None):
        self.calls, self.fail, self.seen_running = [], fail, []

    def __call__(self, req, out):
        self.calls.append((req, out))
        self.seen_running.append(json.loads((out.parent / f"{req.id}.json").read_text()))     # the page can already see that it started
        if self.fail:
            raise self.fail
        out.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 64)
        return {"chapter": req.chapter, "shot": req.shot, "duration_sec": 33.5, "seconds": 58.2, "notes": ["a note"], "plan": {"seconds": 33.5}, "decisions": {"file": "ab12cd34"}}


def test_a_request_is_rendered_into_media_previews_and_answered_last(tmp_path):
    fake = Fake()
    w = PreviewWatcher(tmp_path, fake, debounce_sec=0)
    request(tmp_path, "cluster_3")
    assert w.process_pending() == 1
    req, out = fake.calls[0]
    assert (req.id, req.chapter, req.shot, req.height) == ("cluster_3", "cluster_3", None, 540)
    assert out == tmp_path / "review" / "media" / "previews" / "cluster_3.mp4" and out.read_bytes().startswith(b"\x00\x00\x00\x18ftyp")
    assert fake.seen_running[0]["status"] == "running" and fake.seen_running[0]["requested_at"] == "2026-10-07T10:00:00+00:00"
    done = result(tmp_path, "cluster_3")
    assert done["status"] == "done" and done["output"] == "media/previews/cluster_3.mp4" and done["duration_sec"] == 33.5
    assert done["requested_at"] == "2026-10-07T10:00:00+00:00" and done["notes"] == ["a note"] and done["decisions"] == {"file": "ab12cd34"}
    assert done["started_at"] and done["finished_at"] and done["id"] == "cluster_3"


def test_a_shot_request_carries_the_place_and_the_asset(tmp_path):
    fake = Fake()
    w = PreviewWatcher(tmp_path, fake, debounce_sec=0)
    request(tmp_path, "cluster_3_s7", shot=7, asset="IMG_1133.MOV")
    w.process_pending()
    req, out = fake.calls[0]
    assert (req.id, req.shot, req.asset) == ("cluster_3_s7", 7, "IMG_1133.MOV") and out.name == "cluster_3_s7.mp4"
    assert result(tmp_path, "cluster_3_s7")["shot"] == 7


def test_the_file_name_names_the_result_whatever_the_id_inside_says(tmp_path):
    fake = Fake()
    w = PreviewWatcher(tmp_path, fake, debounce_sec=0)
    request(tmp_path, "cluster_3", id="something_else")
    w.process_pending()
    assert fake.calls[0][0].id == "cluster_3" and result(tmp_path, "cluster_3")["id"] == "cluster_3"
    assert not (tmp_path / "review" / "media" / "previews" / "something_else.json").exists()


def test_errors_reach_the_page_and_the_watcher_goes_on(tmp_path):
    d = tmp_path / "review" / "preview_requests"
    d.mkdir(parents=True)
    w = PreviewWatcher(tmp_path, Fake(fail=PreviewError("the plan has no chapter 'zz'")), debounce_sec=0)
    request(tmp_path, "zz", chapter="zz")
    (d / "junk.json").write_text("{not json")
    request(tmp_path, "badshot", shot=0)
    request(tmp_path, "traversal", chapter="../../etc")
    assert w.process_pending() == 4
    e = result(tmp_path, "zz")
    assert e["status"] == "error" and "no chapter 'zz'" in e["message"] and e["requested_at"] == "2026-10-07T10:00:00+00:00"   # echoed: the page matches it
    assert result(tmp_path, "junk")["status"] == "error" and "not valid JSON" in result(tmp_path, "junk")["message"]
    assert "bad shot" in result(tmp_path, "badshot")["message"] and "bad chapter" in result(tmp_path, "traversal")["message"]
    w2 = PreviewWatcher(tmp_path, Fake(fail=RuntimeError("ffmpeg exploded")), debounce_sec=0)
    request(tmp_path, "boom")
    w2.process_pending()
    assert result(tmp_path, "boom")["message"] == "RuntimeError: ffmpeg exploded"


def test_an_unchanged_request_is_not_rendered_again_but_a_new_one_is(tmp_path):
    fake = Fake()
    w = PreviewWatcher(tmp_path, fake, debounce_sec=0)
    request(tmp_path, "cluster_3")
    w.process_pending()
    assert w.process_pending() == 0 and len(fake.calls) == 1
    time.sleep(0.01)
    request(tmp_path, "cluster_3", requested_at="2026-10-07T10:05:00+00:00")        # the page asks again
    assert w.process_pending() == 1 and len(fake.calls) == 2
    assert result(tmp_path, "cluster_3")["requested_at"] == "2026-10-07T10:05:00+00:00"


def test_a_request_answered_before_the_watcher_started_is_not_rendered_again(tmp_path):
    fake = Fake()
    request(tmp_path, "cluster_3")
    out = tmp_path / "review" / "media" / "previews"
    out.mkdir(parents=True)
    (out / "cluster_3.json").write_text(json.dumps({"status": "done"}))
    os.utime(out / "cluster_3.json", (time.time() + 5, time.time() + 5))
    w = PreviewWatcher(tmp_path, fake, debounce_sec=0)
    assert w.process_pending() == 0 and not fake.calls


def test_a_request_must_be_quiet_for_the_debounce(tmp_path):
    w = PreviewWatcher(tmp_path, Fake(), debounce_sec=5.0)
    request(tmp_path, "cluster_3")
    assert w.process_pending() == 0


def test_one_process_serves_previews_and_pronunciation_one_at_a_time(tmp_path):
    order, busy = [], []

    def preview(req, out):
        assert not busy
        busy.append(1)
        order.append(("preview", req.id))
        out.write_bytes(b"x" * 10)
        busy.pop()
        return {"duration_sec": 1.0}

    def pron(req, out):
        assert not busy
        busy.append(1)
        order.append(("pron", req["id"]))
        out.write_bytes(b"x" * 10)
        busy.pop()
        return 0.5

    pw, vw = PreviewWatcher(tmp_path, preview, debounce_sec=0), PronWatcher(tmp_path, pron, debounce_sec=0)
    rw = ReviewWatcher([pw, None, vw])
    pd = tmp_path / "review" / "pron_requests"
    pd.mkdir(parents=True, exist_ok=True)
    (pd / "w1.json").write_text(json.dumps({"id": "w1", "word": "Machico", "respelling": "Foor nush"}))
    request(tmp_path, "cluster_3")
    assert rw.process_pending() == 2
    assert sorted(order) == [("preview", "cluster_3"), ("pron", "w1")]
    assert json.loads((tmp_path / "review" / "pron_audio" / "w1.json").read_text())["status"] == "done"
    assert result(tmp_path, "cluster_3")["status"] == "done"
    assert rw.process_pending() == 0


# ------------------------------------------------------------------------------------------------ the commands

def _project(tmp_path):
    import yaml
    p = tmp_path / "demo"
    (p / "review").mkdir(parents=True, exist_ok=True)
    (p / "story.yaml").write_text(yaml.safe_dump({"title": "Demo", "project_id": "demo", "output_filename": "demo.mp4", "media_dir": str(tmp_path / "media"),
                                                 "chapters": [{"id": "c1", "name": "One", "center": {"lat": 1.0, "lon": 2.0}, "match": {"anything": True}}]}, sort_keys=False))
    (tmp_path / "media").mkdir(exist_ok=True)
    return p


def test_preview_command_prints_the_result_and_its_notes(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from src import cli
    from src.render import preview as PV

    seen = {}

    def fake_run(session, req, say=None, out=None, status=True):
        seen.update(chapter=req.chapter, shot=req.shot, height=req.height, keep_lock=session.keep_lock, no_music=session.no_music, out=out)
        return PV.PreviewResult(tmp_path / "c1.mp4", 33.5, "c1", req.shot, 540, 58.2, {"plan": 15.0, "picture": 31.0}, ["a note"], {"size": [960, 540]}, {})

    monkeypatch.setattr(PV, "run_preview", fake_run)
    res = CliRunner().invoke(cli.app, ["preview", "--project", str(_project(tmp_path)), "--chapter", "c1", "--shot", "4", "--no-music", "--ignore-lock"])
    assert res.exit_code == 0, res.output
    assert seen == {"chapter": "c1", "shot": 4, "height": 540, "keep_lock": False, "no_music": True, "out": None}
    assert "c1.mp4" in res.output and "33.5 s at 960x540 in 58 s" in res.output and "plan 15 s, picture 31 s" in res.output and "note: a note" in res.output


def test_preview_command_exits_1_with_the_reason(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from src import cli
    from src.render import preview as PV

    def refuse(*a, **k):
        raise PV.PreviewError("the plan has no chapter 'zz' (chapters: c1)")

    monkeypatch.setattr(PV, "run_preview", refuse)
    res = CliRunner().invoke(cli.app, ["preview", "--project", str(_project(tmp_path)), "--chapter", "zz"])
    assert res.exit_code == 1 and "no chapter 'zz'" in res.output
    bad = CliRunner().invoke(cli.app, ["preview", "--project", str(_project(tmp_path)), "--chapter", "../x"])
    assert bad.exit_code == 1 and "bad chapter id" in bad.output


def test_the_watch_command_is_registered_with_its_switches():
    from typer.testing import CliRunner
    from src import cli
    out = CliRunner().invoke(cli.app, ["review", "watch", "--help"]).output
    for flag in ("--no-voice", "--no-previews", "--from-render", "--score-wav", "--ignore-lock"):
        assert flag in out
