"""The captioner's server side (src/curate/captions.py and scripts/caption_assets.py): requests, the check of this machine's
Splash server, and the work order of the script. Small local web servers play Splash."""
import http.server
import importlib.util
import json
import socket
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from src.core import doctor, jobs_cli
from src.core import jobs as J
from src.core.doctor import Status
from src.core.models import MediaAsset, MediaType
from src.curate import captions as CAP

REPO = Path(__file__).resolve().parents[1]
MODEL = CAP.DEFAULT_MODEL


@pytest.fixture(autouse=True)
def no_real_server(monkeypatch):
    """No test reaches the server or the Keychain of the machine it runs on."""
    monkeypatch.delenv(CAP.API_KEY_ENV, raising=False)
    monkeypatch.setattr(CAP, "SERVICE", "http://127.0.0.1:9")
    monkeypatch.setattr(CAP, "_keychain_key", lambda: None)


keychain_key = CAP._keychain_key


@contextmanager
def web(answer):
    """A local HTTP server. ``answer(path)`` or ``answer(path, headers)`` gives (status, headers, body bytes); the yielded
    list gets (path, headers, body), the path with its method in front unless it is a chat request."""
    seen = []
    wants_headers = answer.__code__.co_argcount == 2

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            chat = self.path.endswith("/chat/completions")
            seen.append((self.path if chat else f"{self.command} {self.path}", dict(self.headers), body))
            code, headers, data = answer(self.path, self.headers) if wants_headers else answer(self.path)
            self.send_response(code)
            for k, v in {"Content-Length": str(len(data)), **headers}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)
        do_POST = do_GET

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}", seen
    finally:
        srv.shutdown()
        srv.server_close()


def says(content):
    return lambda path: (200, {}, json.dumps({"choices": [{"message": {"content": content}}]}).encode())


# ------------------------------------------------------------------------- the session

def splash(*models, key=None, busy=0):
    """What Splash 1.9.1 answers to the requests the session sends. The first ``busy`` releases get a 409."""
    refusals = iter([409] * busy)

    def answer(path, headers):
        if key and headers.get("Authorization") != f"Bearer {key}":
            return 401, {}, b'{"error": {"message": "Invalid API key"}}'
        if path == "/v1/models":
            return 200, {}, json.dumps({"object": "list", "data": [{"id": m} for m in models]}).encode()
        if next(refusals, None):
            return 409, {}, b'{"error": {"code": "engine_busy"}}'
        return 200, {}, b'{"released": true}'
    return answer


CHECK, RELEASE = "GET /v1/models", "POST /v1/memory/release"


def test_the_session_checks_the_model_and_gives_the_memory_back_even_when_the_block_fails(monkeypatch, capsys):
    monkeypatch.setenv(CAP.API_KEY_ENV, "k")
    with web(splash("alias", MODEL, key="k")) as (root, seen):
        monkeypatch.setattr(CAP, "SERVICE", root)
        with pytest.raises(ZeroDivisionError):
            with CAP.model_session() as server:
                assert server == CAP.Server(root + "/v1", MODEL, "k") and "'k'" not in repr(server)
                assert [path for path, *_ in seen] == [CHECK]
                1 / 0
        assert [path for path, *_ in seen] == [CHECK, RELEASE]
        assert seen[-1][1]["Authorization"] == "Bearer k"
        with CAP.model_session(model="alias") as server:
            assert server.model == "alias"
    assert capsys.readouterr().out == ""


def test_the_memory_comes_back_although_splash_still_sees_the_request_that_was_cut_off(monkeypatch, capsys):
    with web(splash(MODEL, busy=6)) as (root, seen):
        monkeypatch.setattr(CAP, "SERVICE", root)
        with pytest.raises(KeyboardInterrupt):
            with CAP.model_session():
                raise KeyboardInterrupt
    assert [path for path, *_ in seen] == [CHECK] + [RELEASE] * 7 and capsys.readouterr().out == ""


def test_a_server_that_somebody_else_uses_keeps_its_memory_and_the_run_says_so(monkeypatch, capsys):
    assert 10 <= CAP.RELEASE_TIMEOUT_SEC < J.STOP_GRACE_SEC
    with web(splash(MODEL, busy=99)) as (root, seen):
        monkeypatch.setattr(CAP, "SERVICE", root)
        t0 = time.monotonic()
        with CAP.model_session():
            pass
        assert time.monotonic() - t0 < 5        # a run that ended by itself does not wait for a gap to unload the model in
    assert 2 <= len(seen) <= 6 and "may still hold the model's memory (HTTP 409" in capsys.readouterr().out


@pytest.mark.parametrize("answer, asked, said", [
    ((503, {"Retry-After": "0"}, b"engine_busy"), 2, ""),               # it answers the second time
    ((503, {}, b"server_shutdown"), 1, "HTTP 503 server_shutdown"),
    ((500, {}, b"engine_failed"), 1, "HTTP 500 engine_failed"),
])
def test_only_a_server_that_is_busy_is_asked_for_the_memory_again(monkeypatch, capsys, answer, asked, said):
    answers = iter([answer])
    with web(lambda path: next(answers, (200, {}, b"{}"))) as (root, seen):
        monkeypatch.setattr(CAP, "SERVICE", root)
        why = CAP._release(CAP.Server(root + "/v1"), 5)
    assert len(seen) == asked and (why or "") == said


def test_a_server_that_died_holds_no_memory():
    assert CAP._release(CAP.Server(CAP.SERVICE + "/v1"), 5) is None


@pytest.mark.parametrize("answer, message", [
    (splash("glimmer", "other"), "serves glimmer, other, not unsloth/Qwen4.*--url and --model"),
    (splash(MODEL, key="secret"), "wants a key.*MOVIE_MAKER_CAPTIONER_API_KEY"),
    (lambda path: (503, {}, b"loading"), "HTTP 503 loading"),
    (lambda path: (200, {}, b"<html>"), "JSONDecodeError"),
    (lambda path: (200, {}, b"[]"), "not a model server"),
    (lambda path: (200, {}, b'{"models": []}'), "not a model server"),
])
def test_an_unusable_server_is_named_before_any_work(monkeypatch, answer, message):
    with web(answer) as (root, seen):
        monkeypatch.setattr(CAP, "SERVICE", root)
        with pytest.raises(CAP.CaptionerError, match=message):
            with CAP.model_session():
                pytest.fail("started")
    assert len(seen) == 1                       # its memory is left alone


def test_a_refused_key_is_named_with_its_source(monkeypatch):
    with web(splash(MODEL, key="right")) as (root, _):
        monkeypatch.setattr(CAP, "SERVICE", root)
        monkeypatch.setattr(CAP, "_keychain_key", lambda: "old")
        with pytest.raises(CAP.CaptionerError, match="refused the key from the Keychain item"):
            CAP.service()
        monkeypatch.setenv(CAP.API_KEY_ENV, "wrong")
        with pytest.raises(CAP.CaptionerError, match="refused the key from .MOVIE_MAKER_CAPTIONER_API_KEY"):
            CAP.service()


def test_a_missing_server_is_reported_with_the_command_that_starts_one():
    with pytest.raises(CAP.CaptionerError, match="no model server at .*splash serve --model unsloth/Qwen4"):
        with CAP.model_session():
            pytest.fail("started")


def test_a_server_the_caller_names_gets_only_the_key_from_the_environment(monkeypatch):
    monkeypatch.setattr(CAP, "_keychain_key", lambda: pytest.fail("the Keychain's key is for this machine's server only"))
    with web(splash()) as (root, seen):
        with CAP.model_session(root + "/v1", "m") as server:
            assert server == CAP.Server(root + "/v1", "m", None)
        monkeypatch.setenv(CAP.API_KEY_ENV, "mine")
        with CAP.model_session(root + "/v1") as server:
            assert server == CAP.Server(root + "/v1", MODEL, "mine")
    assert seen == []                           # its owner loads and unloads it


def test_the_key_comes_from_the_environment_or_the_keychain(monkeypatch):
    calls = []
    monkeypatch.setattr(CAP.subprocess, "run", lambda cmd, **k: calls.append(cmd) or SimpleNamespace(stdout="from the keychain\n"))
    monkeypatch.setattr(CAP, "_keychain_key", keychain_key)
    with web(splash(MODEL)) as (root, _):
        monkeypatch.setattr(CAP, "SERVICE", root)
        assert CAP.service().key == "from the keychain" and calls[0][-2:] == [CAP.KEYCHAIN_ITEM, "-w"]
        monkeypatch.setenv(CAP.API_KEY_ENV, "from the environment")
        assert CAP.service().key == "from the environment" and len(calls) == 1
    monkeypatch.setattr(CAP.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("security")))
    assert keychain_key() is None               # not a Mac


def test_jobs_stop_waits_long_enough_by_default(monkeypatch):
    asked = []
    monkeypatch.setattr(J, "stop_run", lambda run_id, grace: asked.append((run_id, grace)) or "stopped")
    for args in (["stop", "x"], ["stop", "x", "--grace", "2"]):
        assert CliRunner().invoke(jobs_cli.jobs_app, args).exit_code == 0
    assert asked == [("x", J.STOP_GRACE_SEC), ("x", 2.0)]


# ------------------------------------------------------------------------------ requests

def test_the_request_asks_for_no_thinking_and_the_reply_parses(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"jpg")
    with web(says('{"caption": "A cat.", "keywords": ["Cat", "sofa"]}')) as (root, seen):
        assert CAP.parse(CAP.ask(CAP.Server(root + "/v1/", "m", "k"), tmp_path / "a.jpg")) == "A cat.. keywords: cat, sofa"
        CAP.chat(CAP.Server(root + "/v1"), "x", 5)
    (path, headers, data), (_, without_key, _) = seen
    body = json.loads(data)
    assert path == "/v1/chat/completions" and headers["Authorization"] == "Bearer k" and "Authorization" not in without_key
    assert body["model"] == "m" and body["temperature"] == 0.1 and body["max_tokens"] == 300
    assert body["reasoning_effort"] == "none" and body["chat_template_kwargs"] == {"enable_thinking": False}
    assert [m["role"] for m in body["messages"]] == ["user"]            # Splash refuses a request that ends in a prefill
    assert body["messages"][0]["content"][1]["image_url"]["url"] == "data:image/jpeg;base64,anBn"


def test_the_key_follows_no_redirect_and_no_proxy(monkeypatch):
    with web(says("x")) as (elsewhere, seen):
        with web(lambda path: (302, {"Location": elsewhere + "/v1"}, b"")) as (root, _):
            with pytest.raises(CAP.CaptionerError, match="HTTP 302"):
                CAP.chat(CAP.Server(root + "/v1", "m", "k"), "x", 5)
        monkeypatch.setenv("http_proxy", elsewhere)
        monkeypatch.delenv("no_proxy", raising=False)
        with web(says("direct")) as (root, _):
            assert CAP.chat(CAP.Server(root + "/v1", "m", "k"), "x", 5) == "direct"
    assert seen == []


@pytest.mark.parametrize("answer, message", [
    ((200, {}, b'{"error": "model crashed"}'), "unexpected reply.*model crashed"),
    ((200, {}, b'{"choices": [{"message": {"content": null}}]}'), "unexpected reply"),
    ((200, {}, b"<html>"), "JSONDecodeError"),
    ((200, {"Content-Length": "99"}, b"{"), "JSONDecodeError"),
    ((500, {}, b"boom"), "HTTP 500 boom"),
])
def test_every_bad_answer_is_one_kind_of_error(answer, message):
    with web(lambda path: answer) as (root, _):
        with pytest.raises(CAP.CaptionerError, match=message):
            CAP.chat(CAP.Server(root + "/v1"), "x", 5, timeout=3)
    with pytest.raises(CAP.CaptionerError, match="refused"):
        CAP.chat(CAP.Server(root + "/v1"), "x", 5)


def test_a_server_that_restarts_is_asked_again_when_it_says(monkeypatch):
    pauses, replies = [], iter([(503, {"Retry-After": "1"}, b""), (503, {"Retry-After": "2"}, b"")])
    monkeypatch.setattr(CAP.time, "sleep", pauses.append)
    with web(lambda path: next(replies, None) or says("x")(path)) as (root, _):
        assert CAP.chat(CAP.Server(root + "/v1"), "x", 5) == "x" and pauses == [1, 2]
    with web(lambda path: (503, {"Retry-After": "9"}, b"")) as (root, seen):
        with pytest.raises(CAP.NoAnswer, match="no answer within 5 s, the last time HTTP 503"):      # three of these end a run
            CAP.chat(CAP.Server(root + "/v1"), "x", 5, timeout=5)
    assert len(seen) == 1                       # that would be past the time limit
    with web(lambda path: (503, {}, b"down")) as (root, seen):
        with pytest.raises(CAP.CaptionerError, match="HTTP 503 down"):
            CAP.chat(CAP.Server(root + "/v1"), "x", 5, timeout=5)
    assert len(seen) == 1                       # it does not say when to come back


@pytest.mark.parametrize("reply, line", [
    ('```json\n{"caption": "A cat.", "keywords": ["Cat"]}\n```', "A cat.. keywords: cat"),
    ('{"caption": "A cat.", "keywords": null}', "A cat."),
    ("", None), ("I cannot help with that.", None), ('{"caption": "", "keywords": ["cat"]}', None), ('{"keywords": []}', None),
    ('{"caption": "A cat on a so', None), ('{"caption": 3}', None),
])
def test_a_reply_without_a_caption_is_not_a_caption(reply, line):
    if line:
        assert CAP.parse(reply) == line
    else:
        with pytest.raises(CAP.CaptionerError, match="no caption in the reply"):
            CAP.parse(reply)


def test_a_server_that_only_sends_blanks_runs_into_the_time_limit():
    """Some servers send a blank every few seconds while they work, so each read succeeds."""
    srv = socket.create_server(("127.0.0.1", 0))

    def drip():
        c, _ = srv.accept()
        with c:
            c.recv(65536)
            c.sendall(b"HTTP/1.0 200 OK\r\n\r\n")
            try:
                for _ in range(100):        # about 5 s, so a missing limit fails this test and does not hang it
                    c.sendall(b" ")
                    time.sleep(0.05)
            except OSError:
                pass

    threading.Thread(target=drip, daemon=True).start()
    t0 = time.monotonic()
    with srv, pytest.raises(CAP.NoAnswer, match="no complete answer within 0.5 s"):
        CAP.chat(CAP.Server(f"http://127.0.0.1:{srv.getsockname()[1]}/v1"), "x", 5, timeout=0.5)
    assert time.monotonic() - t0 < 5


def http_error(code):
    with web(lambda path: (code, {}, b"")) as (root, _), pytest.raises(CAP.CaptionerError) as e:
        CAP.chat(CAP.Server(root + "/v1"), "x", 5)
    return e.value


def test_a_run_ends_when_the_server_is_gone_or_broken_but_not_for_bad_items():
    gone, broken, rejected, unreadable, said = CAP.NoAnswer("refused"), http_error(507), http_error(400), OSError("no thumbnail"), []

    def run(*results):
        def ask_one(i):
            if isinstance(results[i], Exception):
                raise results[i]
            return results[i]
        return [(i, item, a) for i, item, a in CAP.answers(range(len(results)), ask_one, str, said.append)]

    assert run("a", *[unreadable] * 12, *[rejected] * 12, "b") == [(1, 0, "a"), (26, 25, "b")]
    assert run(gone, gone, "a", gone, gone, *[broken] * 7) == [(3, 2, "a")]
    said.clear()
    with pytest.raises(CAP.CaptionerError, match="failed 3 times without a good answer, the last time with: refused"):
        run("a", gone, gone, gone, "never asked")
    assert said == ["  1: refused", "  2: refused", "  3: refused"]
    with pytest.raises(CAP.CaptionerError, match="failed 10 times .* HTTP 507"):
        run(*[broken, unreadable] * 10, "never asked")
    for code in (401, 403, 404):                # the key or the model changed during the run
        with pytest.raises(CAP.CaptionerError, match=f"failed 10 times .* HTTP {code}"):
            run(*[http_error(code)] * 10, "never asked")


# -------------------------------------------------------------- scripts/caption_assets.py

@pytest.fixture
def script(tmp_path, monkeypatch):
    """The script with a two-asset project. ``script(*args)`` runs it and returns (exit code, the events in order)."""
    spec = importlib.util.spec_from_file_location("caption_assets_script", REPO / "scripts" / "caption_assets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setenv("MOVIE_MAKER_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setenv("MOVIE_MAKER_RUNS_DIR", str(tmp_path / "runs"))
    events = []
    kept = [MediaAsset(id=f"a{i}", file_path=str(tmp_path / f"a{i}.jpg"), media_type=t)
            for i, t in enumerate([MediaType.PHOTO, MediaType.VIDEO])]
    film = SimpleNamespace(chapters=[SimpleNamespace(script="The stew cooks in the ground.")], title="T", description=None,
                           forbidden_spellings=[], cast=[],
                           editorial=SimpleNamespace(dialogue_min_words=1, dialogue_min_sec=0, dialogue_max_sec=9))
    for name in ("captions", "concepts", "dialogue_judgements"):
        (tmp_path / f"{name}.json").write_text("{}")
    monkeypatch.setattr("src.curate.tags.TAGS_DIR", tmp_path)
    monkeypatch.setattr("src.curate.tags.CAPTIONS_FILE", tmp_path / "captions.json")
    monkeypatch.setattr("src.director.concepts.CONCEPTS_FILE", tmp_path / "concepts.json")
    monkeypatch.setattr("src.director.dialogue._judgements_path", lambda: tmp_path / "dialogue_judgements.json")
    monkeypatch.setattr("src.director.dialogue.candidates_from_transcript", lambda *a: [SimpleNamespace(text="what a view")])
    monkeypatch.setattr("src.audio.transcribe.transcribe", lambda p: events.append("whisper"))
    monkeypatch.setattr("src.curate.dedupe.analyze", lambda a: SimpleNamespace(thumb_path=a.file_path))
    speech = SimpleNamespace(signals={"audio_speech": __import__("numpy").ones(4)}, error=None, has_audio=True)
    monkeypatch.setattr("src.curate.highlights.analyze_video", lambda p: speech)
    monkeypatch.setattr(mod.ProjectManifest, "load", lambda p: film)
    monkeypatch.setattr(mod, "resolve_media_dir", lambda m, d: None)
    monkeypatch.setattr(mod, "prepare_assets", lambda d, m: (events.append("prepare"), (kept, []))[1])
    for a in kept:
        Path(a.file_path).write_bytes(b"jpg")

    @contextmanager
    def session(url, model):
        events.append(f"load {model} at {url}, holding {[x['kind'] for x in J.list_leases()]}")
        yield CAP.Server("http://x/v1", model)
        events.append("end")

    def chat(server, content, max_tokens, **kw):
        events.append("chat")
        if not isinstance(content, str):
            return '{"caption": "A cat.", "keywords": []}'
        return '{"visuals": ["pot", "steam"]}' if content.startswith(mod.CONCEPT_PROMPT) else '{"score": 7, "reason": "warm"}'

    monkeypatch.setattr(CAP, "model_session", session)
    monkeypatch.setattr(CAP, "chat", chat)

    def run(*args):
        events.clear()
        monkeypatch.setattr(sys, "argv", ["caption_assets.py", "--project", "p", *args])
        return mod.main(), list(events)
    run.visuals = mod.parse_visuals
    run.write = lambda name, d: (tmp_path / f"{name}.json").write_text(json.dumps(d))
    run.read = lambda name: json.loads((tmp_path / f"{name}.json").read_text())
    return run


@pytest.mark.parametrize("args, before, chats, cache", [
    ((), ["prepare"], 2, "captions"),
    (("--concepts",), [], 1, "concepts"),
    (("--dialogue",), ["prepare", "whisper"], 1, "dialogue_judgements"),
])
def test_the_script_loads_the_model_last_and_only_when_something_is_missing(script, args, before, chats, cache):
    load = f"load {MODEL} at None, holding ['captioner']"
    assert script(*args) == (0, [*before, load, *["chat"] * chats, "end"])
    assert len(script.read(cache)) == chats
    assert {"captions": "A cat.", "concepts": ["pot", "steam"], "dialogue_judgements": {"score": 7.0, "reason": "warm"}}[cache] in script.read(cache).values()
    assert script(*args) == (0, before)                                         # everything cached: no model
    assert J.list_leases() == [] and J.list_runs() == []


def test_a_concept_list_cut_off_by_the_token_limit_keeps_its_finished_entries(script):
    assert script.visuals('{"visuals": ["Cat", "stray cat"]} That is "all".') == ["cat", "stray cat"]
    assert script.visuals('```json\n{"visuals": ["cat", "stray cat", "slow bli') == ["cat", "stray cat"]
    assert script.visuals('{"visuals": ["6\\" pan", "", "sign [old]", "pot"]}') == ['6" pan', "sign [old]", "pot"]
    assert script.visuals("I cannot say.") == []
    assert len(script.visuals('["' + '", "'.join(f"cat {i}" for i in range(40)))) == 18


@pytest.mark.parametrize("args, cache", [("--concepts", "concepts"), ("--dialogue", "dialogue_judgements")])
def test_what_another_run_saved_while_this_one_waited_for_the_slot_is_kept(script, monkeypatch, args, cache):
    waited = CAP.model_session

    @contextmanager
    def session(url, model):
        script.write(cache, {"another film": [1]})
        with waited(url, model) as server:
            yield server

    monkeypatch.setattr(CAP, "model_session", session)
    assert script(args)[0] == 0
    assert len(script.read(cache)) == 2 and script.read(cache)["another film"] == [1]
    done = {k: v for k, v in script.read(cache).items() if k != "another film"}
    monkeypatch.setattr(CAP, "model_session", lambda url, model: (script.write(cache, done), waited(url, model))[1])
    script.write(cache, {})
    assert "chat" not in script(args)[1]                        # another run asked the same question meanwhile


def test_an_answer_that_says_nothing_is_not_saved(script, monkeypatch, capsys):
    monkeypatch.setattr(CAP, "chat", lambda *a, **k: "I cannot say.")
    for args, cache in ((), "captions"), (("--concepts",), "concepts"), (("--dialogue",), "dialogue_judgements"):
        assert script(*args)[0] == 0 and script.read(cache) == {}
        assert "in the reply: 'I cannot say.'" in capsys.readouterr().out


def test_captions_are_saved_when_the_server_dies(script, monkeypatch, capsys):
    replies = iter(['{"caption": "A cat.", "keywords": []}'])
    monkeypatch.setattr(CAP, "chat", lambda *a, **k: next(replies, None) or (_ for _ in ()).throw(CAP.NoAnswer("refused")))
    monkeypatch.setattr(CAP, "GIVE_UP_AFTER", 1)
    assert script()[0] == 1 and set(script.read("captions")) == {"a0"}
    assert "failed 1 times" in capsys.readouterr().err


def test_the_script_passes_the_limit_the_selection_and_the_server_on(script):
    assert script("--limit", "1", "--url", "u", "--model", "m")[1][1:] == ["load m at u, holding ['captioner']", "chat", "end"]
    assert set(script.read("captions")) == {"a0"}
    script("--only", "a0")
    assert set(script.read("captions")) == {"a0"}


def test_the_script_reports_a_missing_server_in_one_line(script, monkeypatch, capsys):
    monkeypatch.setattr(CAP, "model_session", lambda url, model: (_ for _ in ()).throw(CAP.CaptionerError("no model server")))
    assert script()[0] == 1
    assert capsys.readouterr().err == "error: no model server\n" and J.list_leases() == []


# ------------------------------------------------------------------------------ doctor

def test_doctor_reports_whether_the_captioner_can_run(monkeypatch):
    res = doctor.check_captioner()
    assert res.status is Status.WARN and "no model server" in res.detail and CAP.START_HINT in res.detail
    with web(splash(MODEL)) as (root, seen):
        monkeypatch.setattr(CAP, "SERVICE", root)
        assert doctor.check_captioner().status is Status.PASS
    assert [path for path, *_ in seen] == [CHECK]               # it loads nothing and frees nothing
