"""Review-page protocol: request files in, rendered audio plus status json out."""

import json
import time

from src.voice.pron_watch import PronWatcher


def _fake(calls):
    def render(req, out):
        calls.append(req)
        if req["respelling"] == "boom":
            raise RuntimeError("model exploded")
        out.write_bytes(b"RIFF" + b"0" * 100)
        return 1.5
    return render


def _req(proj, rid, **kw):
    d = proj / "review" / "pron_requests"
    d.mkdir(parents=True, exist_ok=True)
    body = {"id": rid, "word": "Sete Verdades", "respelling": "Set vayr dahdsh", "carrier": "In {word}, yes."}
    body.update(kw)
    (d / f"{rid}.json").write_text(json.dumps(body))


def test_request_renders_audio_and_status(tmp_path):
    calls = []
    w = PronWatcher(tmp_path, _fake(calls), debounce_sec=0)
    _req(tmp_path, "r1")
    assert w.process_pending() == 1
    assert (tmp_path / "review/pron_audio/r1.wav").exists()
    st = json.loads((tmp_path / "review/pron_audio/r1.json").read_text())
    assert st == {"id": "r1", "status": "done", "duration": 1.5, "message": ""}
    assert calls[0]["respelling"] == "Set vayr dahdsh" and calls[0]["carrier"] == "In {word}, yes."


def test_unchanged_request_not_rerendered_but_edit_is(tmp_path):
    calls = []
    w = PronWatcher(tmp_path, _fake(calls), debounce_sec=0)
    _req(tmp_path, "r1")
    w.process_pending()
    assert w.process_pending() == 0
    time.sleep(0.01)
    _req(tmp_path, "r1", respelling="Set vayr dodge")
    assert w.process_pending() == 1
    assert [c["respelling"] for c in calls] == ["Set vayr dahdsh", "Set vayr dodge"]


def test_errors_are_reported_not_raised(tmp_path):
    w = PronWatcher(tmp_path, _fake([]), debounce_sec=0)
    _req(tmp_path, "bad", respelling="boom")
    (tmp_path / "review/pron_requests/junk.json").write_text("{not json")
    assert w.process_pending() == 2
    bad = json.loads((tmp_path / "review/pron_audio/bad.json").read_text())
    assert bad["status"] == "error" and "exploded" in bad["message"]
    junk = json.loads((tmp_path / "review/pron_audio/junk.json").read_text())
    assert junk["status"] == "error"


def test_debounce_waits_for_quiet_file(tmp_path):
    w = PronWatcher(tmp_path, _fake([]), debounce_sec=5.0)
    _req(tmp_path, "r1")
    assert w.process_pending() == 0


def test_requests_processed_one_at_a_time_oldest_first(tmp_path):
    order = []
    active = []

    def render(req, out):
        assert not active
        active.append(1)
        order.append(req["id"])
        out.write_bytes(b"x" * 10)
        active.pop()
        return 0.1

    w = PronWatcher(tmp_path, render, debounce_sec=0)
    _req(tmp_path, "a")
    time.sleep(0.02)
    _req(tmp_path, "b")
    w.process_pending()
    assert order == ["a", "b"]


def test_default_carrier_when_missing_placeholder(tmp_path):
    calls = []
    w = PronWatcher(tmp_path, _fake(calls), debounce_sec=0)
    _req(tmp_path, "r1", carrier="no placeholder here")
    w.process_pending()
    assert "{word}" in calls[0]["carrier"]


def test_existing_results_not_redone_on_restart(tmp_path):
    calls = []
    _req(tmp_path, "r1")
    PronWatcher(tmp_path, _fake(calls), debounce_sec=0).process_pending()
    w2 = PronWatcher(tmp_path, _fake(calls), debounce_sec=0)
    assert w2.process_pending() == 0 and len(calls) == 1
