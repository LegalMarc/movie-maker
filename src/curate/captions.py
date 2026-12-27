"""One-sentence captions per asset from a local vision-language model (optional input of the sync matcher).

Shared by ``scripts/caption_assets.py`` and the ``captions`` stage of ``movie-maker index``. The model answers one request
per asset on its cached 768 px analysis frame. The reply is a caption plus keywords (including likely synonyms, so "stew"
also lists "cooking pot"), written incrementally to ``data/cache/tags/captions.json`` as ``{asset_id: "caption. keywords:
a, b, c"}``. Existing entries are kept, so a run resumes after an interruption.

The model runs in this machine's Splash server, which loads it with the first request. ``model_session`` checks that the
server is there and serves the right model, and asks for the memory back at the end. Any other OpenAI-compatible server
works through ``--url`` and ``--model``. Why this model and this server: ``docs/adr/0002-captioner-qwen4-on-splash.md``.
"""

from __future__ import annotations

import base64
import contextlib
import http.client
import itertools
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, List, Optional, Sequence, Tuple, TypeVar
from urllib.parse import urlsplit

from src.core.models import MediaAsset
from src.curate import tags as T

Item = TypeVar("Item")

DEFAULT_MODEL = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"
SERVICE = "http://127.0.0.1:8000"           # where Splash listens unless told otherwise
API_KEY_ENV = "MOVIE_MAKER_CAPTIONER_API_KEY"
KEYCHAIN_ITEM = "movie-maker-captioner"              # the service's key in the macOS Keychain, when the service was set up with one
START_HINT = f"`brew install incoai/tap/splash && splash serve --model {DEFAULT_MODEL}`"

# The first request after a pause also loads the model (about 30 s), and a Mac deep in swap is many times slower.
REQUEST_TIMEOUT_SEC = 300
CHECK_TIMEOUT_SEC = 10
RELEASE_TIMEOUT_SEC = 20                    # after a stop, below jobs.STOP_GRACE_SEC
GIVE_UP_AFTER = 3           # requests without any answer since the last good one
GIVE_UP_AFTER_ERRORS = 10   # the same, counting answers that say the server, the key or the model is wrong too

PROMPT = (
    "You label photos and video frames for a film editor who must match them to narration. "
    "Reply with JSON only: {\"caption\": \"<one plain sentence naming the concrete objects, setting, activity, "
    "clothing, food, weather and number of people>\", \"keywords\": [\"<up to 14 lowercase nouns or short phrases, "
    "including obvious synonyms and the more specific word when you are fairly sure, e.g. both 'stew' and "
    "'cooking pot'>\"]}. Describe only what is visible. Do not guess names or places."
)


class CaptionerError(RuntimeError):
    """The model server is missing, serves something else, or answered with an error. The message says what to do."""


class NoAnswer(CaptionerError):
    """Nothing listens, the connection broke, or the time ran out."""


@dataclass(frozen=True)
class Server:
    """An OpenAI-compatible server (``url`` ends in ``/v1``), the model to ask for, and its bearer key."""
    url: str
    model: str = DEFAULT_MODEL
    key: Optional[str] = field(default=None, repr=False)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None             # urllib would send the key along to the new address; the 3xx is raised as an error instead


def _request(url: str, body: Optional[dict] = None, key: Optional[str] = None, timeout: float = 30) -> Any:
    """GET ``url``, or POST ``body`` to it, and return the JSON reply. Every failure is a ``CaptionerError``."""
    deadline = time.monotonic() + timeout
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    handlers: List[urllib.request.BaseHandler] = [_NoRedirect()]
    if urlsplit(url).hostname in ("127.0.0.1", "localhost", "::1"):
        handlers.append(urllib.request.ProxyHandler({}))        # a proxy from the environment must not see local requests
    try:
        req = urllib.request.Request(url, None if body is None else json.dumps(body).encode(), headers)
        with urllib.request.build_opener(*handlers).open(req, timeout=timeout) as r:
            data = b""
            while part := r.read1(1 << 16):
                data += part
                if time.monotonic() > deadline:     # some servers send blanks while they work, so the socket alone never times out
                    raise TimeoutError(f"no complete answer within {timeout:.3g} s")
            return json.loads(data)
    except urllib.error.HTTPError as e:
        with contextlib.suppress(OSError, http.client.HTTPException), e:
            raise CaptionerError(f"HTTP {e.code} {e.read()[:300].decode(errors='replace').strip()}") from e
        raise CaptionerError(f"HTTP {e.code}") from e
    except ValueError as e:
        raise CaptionerError(f"{type(e).__name__}: {e}") from e
    except (OSError, http.client.HTTPException) as e:
        raise NoAnswer(f"{type(e).__name__}: {e}") from e


def _status(e: BaseException) -> Optional[int]:
    return e.__cause__.code if isinstance(e.__cause__, urllib.error.HTTPError) else None


def _asks_to_wait(e: CaptionerError) -> Optional[float]:
    """Seconds after which a server that is only busy or restarting (HTTP 503 with ``Retry-After``) wants to be asked again."""
    if _status(e) != 503:
        return None
    try:
        return min(max(float(e.__cause__.headers["Retry-After"]), 0.5), 30)
    except (TypeError, ValueError):
        return None


def chat(server: Server, content: Any, max_tokens: int, temperature: float = 0.1, timeout: float = REQUEST_TIMEOUT_SEC) -> str:
    """The model's answer to one user message (``content``: text, or text and image parts), without a reasoning pass: that
    would take several times as long and not fit ``max_tokens``. Splash reads ``reasoning_effort``, others the template
    switch."""
    body = {
        "model": server.model, "temperature": temperature, "max_tokens": max_tokens,
        "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": content}],
    }
    deadline = time.monotonic() + timeout
    while True:
        try:
            reply = _request(server.url.rstrip("/") + "/chat/completions", body, server.key, max(0.1, deadline - time.monotonic()))
            break
        except CaptionerError as e:
            pause = _asks_to_wait(e)
            if pause is None:
                raise
            if time.monotonic() + pause >= deadline:
                raise NoAnswer(f"no answer within {timeout:g} s, the last time {e}") from e
        time.sleep(pause)
    try:
        return "" + reply["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise CaptionerError(f"unexpected reply: {json.dumps(reply)[:300]}") from e


def answers(items: Iterable[Item], ask_one: Callable[[Item], str], name: Callable[[Item], str],
            log: Callable[[str], None] = print) -> Iterator[Tuple[int, Item, str]]:
    """(position from 1, item, answer) for each item. A failed one is logged and left out, so the next run asks again.
    Raises when the server is gone or broken. Any other failure is about the item (a photo that does not decode) and never
    ends the run, because such items stay in the list and would otherwise block every later run at the same place."""
    silent = broken = 0
    for i, item in enumerate(items, 1):
        try:
            answer = ask_one(item)
        except Exception as e:
            log(f"  {name(item)}: {e}")
            silent += isinstance(e, NoAnswer)
            code = _status(e) or 0
            broken += isinstance(e, NoAnswer) or code >= 500 or code in (401, 403, 404)     # 404: it serves another model now
            if silent >= GIVE_UP_AFTER or broken >= GIVE_UP_AFTER_ERRORS:
                raise CaptionerError(f"the model server failed {broken} times without a good answer, the last time with: {e}. "
                                     "What is done is saved, run it again") from e
            continue
        silent = broken = 0
        yield i, item, answer


def ask(server: Server, jpg: Path, timeout: float = REQUEST_TIMEOUT_SEC) -> str:
    b64 = base64.b64encode(jpg.read_bytes()).decode()
    return chat(server, [{"type": "text", "text": PROMPT},
                         {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}],
                max_tokens=300, timeout=timeout)


def parse(msg: str) -> str:
    """The caption line for the cache. Raises when the reply has no caption, so the asset stays on the list."""
    m = re.search(r"\{.*\}", msg, re.S)
    try:
        d = json.loads(m.group(0))
        cap = d["caption"].strip()
    except (AttributeError, KeyError, TypeError, ValueError):
        cap = ""
    if not cap:
        raise CaptionerError(f"no caption in the reply: {msg.strip()[:200]!r}")
    kws = [str(k).strip().lower() for k in d.get("keywords") or [] if str(k).strip()]
    return cap + (". keywords: " + ", ".join(kws) if kws else "")


def load_captions() -> dict:
    return json.loads(T.CAPTIONS_FILE.read_text()) if T.CAPTIONS_FILE.exists() else {}


def is_captioned(asset: MediaAsset, caps: Optional[dict] = None) -> bool:
    return asset.id in (load_captions() if caps is None else caps)


def pending(assets: Sequence[MediaAsset], limit: int = 0, only: Sequence[str] = ()) -> List[MediaAsset]:
    """The assets without a caption (of ``only``, when given), at most ``limit`` of them (0: all)."""
    caps = load_captions()
    todo = [x for x in assets if not is_captioned(x, caps) and (not only or x.id in only)]
    return todo[:limit] if limit else todo


def caption_assets(assets: Sequence[MediaAsset], server: Server, log: Callable[[str], None] = print,
                   should_continue: Callable[[], bool] = lambda: True,
                   ask_fn: Callable[[Server, Path], str] = ask) -> int:
    """Caption every asset that has no caption yet, saving every 5 captions and at the end, however it ends. Stops early
    when ``should_continue()`` turns False. Returns the number captioned."""
    from src.curate.dedupe import analyze

    T.TAGS_DIR.mkdir(parents=True, exist_ok=True)
    caps = load_captions()
    todo = pending(assets)
    log(f"{len(todo)} to caption, {len(caps)} cached")
    t0 = time.time()
    done = 0
    try:
        for i, asset, caption in answers(itertools.takewhile(lambda _: should_continue(), todo),
                                         lambda a: parse(ask_fn(server, Path(analyze(a).thumb_path))), lambda a: a.id, log):
            caps[asset.id] = caption
            done += 1
            if done % 5 == 0 or i == len(todo):
                T.CAPTIONS_FILE.write_text(json.dumps(caps, indent=0, ensure_ascii=False))
                log(f"  {i}/{len(todo)}  {(time.time() - t0) / i:.1f}s each  last: {caption[:110]}")
    finally:
        T.CAPTIONS_FILE.write_text(json.dumps(caps, indent=0, ensure_ascii=False))
        T.reload_captions()
    return done


def _keychain_key() -> Optional[str]:
    try:
        r = subprocess.run(["/usr/bin/security", "find-generic-password", "-s", KEYCHAIN_ITEM, "-w"],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=CHECK_TIMEOUT_SEC)
    except (OSError, subprocess.TimeoutExpired):        # not a Mac, or the Keychain waits for a person
        return None
    return r.stdout.strip() or None


def service(model: str = DEFAULT_MODEL) -> Server:
    """This machine's Splash server, once it says that it serves ``model``. Asking does not load the model."""
    key = os.environ.get(API_KEY_ENV)
    server = Server(SERVICE + "/v1", model, key or _keychain_key())
    try:
        reply = _request(server.url + "/models", key=server.key, timeout=CHECK_TIMEOUT_SEC)
        served = [m["id"] for m in reply["data"]]
    except NoAnswer as e:
        raise CaptionerError(f"no model server at {SERVICE} ({e}). Start one: {START_HINT}") from e
    except CaptionerError as e:
        if _status(e) == 401:
            source = f"${API_KEY_ENV}" if key else f"the Keychain item {KEYCHAIN_ITEM}"
            raise CaptionerError(f"the model server at {SERVICE} " + (f"refused the key from {source}" if server.key else
                                 f"wants a key. Put it in ${API_KEY_ENV}")) from e
        raise CaptionerError(f"the model server at {SERVICE} answered: {e}") from e
    except (KeyError, TypeError) as e:
        raise CaptionerError(f"the program at {SERVICE} is not a model server") from e
    if model not in served:
        raise CaptionerError(f"the model server at {SERVICE} serves {', '.join(served)}, not {model}. Switch it to that model, "
                             "or name another server with --url and --model")
    return server


def _release(server: Server, patience: float) -> Optional[str]:
    """Ask this machine's server to give the model's memory back, for up to ``patience`` seconds while it says that it is
    busy (HTTP 409, or 503 with ``Retry-After``). Returns why it may still hold the memory, or None."""
    deadline = time.monotonic() + patience
    while True:
        try:
            _request(SERVICE + "/v1/memory/release", {}, server.key, max(5, deadline - time.monotonic()))
            return None
        except CaptionerError as e:
            if isinstance(getattr(e.__cause__, "reason", None), ConnectionRefusedError):
                return None                     # the server is gone, and its memory with it
            pause = 0.25 if _status(e) == 409 else _asks_to_wait(e)
            if pause is None or time.monotonic() + pause >= deadline:
                return str(e)
        time.sleep(pause)


@contextlib.contextmanager
def model_session(url: Optional[str] = None, model: Optional[str] = None) -> Iterator[Server]:
    """The server to caption with: this machine's, or the one at ``url``, which its owner starts, loads and unloads.
    ``$MOVIE_MAKER_CAPTIONER_API_KEY`` is the key for ``url``. The Keychain's key goes to this machine's server only.

    At the end this machine's server is asked to give its memory back, so the next heavy job has it. It keeps it while it
    answers somebody else, and it loads the model again by itself when somebody asks. A run that was stopped asks for
    longer, because Splash needs a moment to notice that the request that was cut off is gone."""
    if url:
        yield Server(url, model or DEFAULT_MODEL, os.environ.get(API_KEY_ENV))
        return
    server = service(model or DEFAULT_MODEL)
    patience = RELEASE_TIMEOUT_SEC
    try:
        yield server
        patience = 1
    finally:
        if why := _release(server, patience):
            print(f"the model server may still hold the model's memory ({why}). It gives it back when it is idle")
