#!/usr/bin/env python3
"""Caption every asset of a project with a local vision-language model (optional input of the sync matcher).

Needs a Splash server on this machine with the default vision model (about 27 GB while it works; commands in ``docs/CLI.md``):

    .venv/bin/python scripts/caption_assets.py --project projects/<name> [--limit N] [--only ID ...]

The server loads the model with the first request, and the script asks for the memory back at the end. With ``--url`` (and
``--model``) it uses any other OpenAI-compatible server instead, for example LM Studio, which you start and load yourself.
If that server wants a key, put it in ``$MOVIE_MAKER_CAPTIONER_API_KEY``.

One request per asset on its cached 768 px analysis frame. The reply is a one-sentence caption plus keywords
(including likely synonyms, so "stew" also lists "cooking pot"), written incrementally to
``data/cache/tags/captions.json`` as ``{asset_id: "caption. keywords: a, b, c"}``. Existing entries are kept,
so the run resumes after an interruption.
The captioning loop lives in ``src/curate/captions.py`` (also used by the ``captions`` stage of ``movie-maker index``).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import sys
from pathlib import Path
from typing import Callable, Iterator, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.jobs import job, register_run  # noqa: E402
from src.core.manifest import ProjectManifest  # noqa: E402
from src.curate import captions as CAP  # noqa: E402
from src.director.pipeline import prepare_assets, resolve_media_dir  # noqa: E402


CONCEPT_PROMPT = (
    "A line of narration from a travel and family film is spoken over footage. List up to 18 concrete things a camera "
    "could show while this line is spoken (objects, places, activities, light, weather), as lowercase nouns or short "
    "phrases, with synonyms and the more specific words a photo caption would use (for example 'stew' also gives "
    "'cooking pot' and 'steaming ground'). Reply with JSON only: {\"visuals\": [...]}.\nLine: "
)


def parse_visuals(msg: str) -> list[str]:
    """The visuals in a reply, at most the 18 it was asked for. A list that the token limit cut off still counts, without
    its unfinished last entry."""
    found = "[" + msg.partition("[")[2]
    try:
        found = json.JSONDecoder().raw_decode(found)[0]
    except ValueError:
        found = re.findall(r'"((?:[^"\\]|\\.)*)"', found)
    return [str(v).strip().lower() for v in found if str(v).strip()][:18]


def _read(cache: Path) -> dict:
    return json.loads(cache.read_text()) if cache.exists() else {}


def _short(line: str) -> str:
    return line[:50]


Session = Callable[[], contextlib.AbstractContextManager[CAP.Server]]


def expand_concepts(project: str, session: Session) -> None:
    """Ask the model what each narration sentence and clause could show; cache it for the planner."""
    from src.director import concepts as CO
    from src.director import sentences as SE

    m = ProjectManifest.load(project)
    CO.CONCEPTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    cache = _read(CO.CONCEPTS_FILE)
    lines = []
    for ch in m.chapters:
        for sent in SE.split_sentences(ch.script):
            lines.append(sent)
            parts = SE.split_clauses(sent)
            if len(parts) > 1:
                lines += parts
    todo = [x for x in dict.fromkeys(lines) if CO._key(x) not in cache]
    print(f"{len(todo)} narration lines to expand, {len(cache)} cached")
    if not todo:
        return
    with session() as server:
        cache = _read(CO.CONCEPTS_FILE)         # again: another run may have added to it while this one waited for the slot
        todo = [x for x in todo if CO._key(x) not in cache]
        for i, line, msg in CAP.answers(todo, lambda x: CAP.chat(server, CONCEPT_PROMPT + x, max_tokens=230, temperature=0.2), _short):
            vis = parse_visuals(msg)
            if not vis:
                print(f"  {_short(line)}: no list in the reply: {msg.strip()[:200]!r}")
                continue
            cache[CO._key(line)] = vis
            CO.CONCEPTS_FILE.write_text(json.dumps(cache, indent=0, ensure_ascii=False))
            print(f"  {i}/{len(todo)} {line[:60]!r}: {', '.join(vis[:8])}")


def judge_prompt(m: ProjectManifest) -> str:
    """The dialogue-judging prompt, with the film's own title and description from the manifest."""
    about = f"a film titled '{m.title}'" if m.title else "a family memoir film"
    if getattr(m, "description", None):
        about += f" ({m.description.strip()})"
    return (
        f"You edit {about}. You are "
        "choosing lines of real speech recorded in the clips to feature as sound in the film. Score this line from 0 to 10 for "
        "being worth featuring: a complete thought that is funny, warm, revealing about the people, or tied to what we saw. "
        "Score low (0 to 3) for logistics, talk about filming or phones or picture settings, strangers' conversations, bodily or "
        "private matters, unclear fragments, and reading signs aloud. Reply with JSON only: {\"score\": <number>, \"reason\": "
        "\"<six words>\"}.\nLine: "
    )


def judge_dialogue(project: str, session: Session) -> None:
    """Have the model judge every dialogue candidate line of the project (cached by text)."""
    from src.audio.transcribe import transcribe
    from src.core.models import MediaType
    from src.curate import highlights
    from src.director import dialogue as D

    m = ProjectManifest.load(project)
    kept, _ = prepare_assets(resolve_media_dir(m, None), m)
    f = D._judgements_path()
    f.parent.mkdir(parents=True, exist_ok=True)
    cache = _read(f)
    lines = []
    for a in kept:
        if a.media_type != MediaType.VIDEO:
            continue
        vi = highlights.analyze_video(a.file_path)
        sp = vi.signals.get("audio_speech") if (vi and not vi.error and vi.has_audio) else None
        if sp is None or float((sp > 0.3).mean()) < 0.15:
            continue
        cs = D.candidates_from_transcript(a.id, transcribe(a.file_path), a.duration_sec, (), "en",
                                          m.editorial.dialogue_min_words, m.editorial.dialogue_min_sec, m.editorial.dialogue_max_sec)
        lines += [D.fix_names(c.text, m.forbidden_spellings, m.cast) for c in cs[:6]]
    todo = [x for x in dict.fromkeys(lines) if D.text_key(x) not in cache]
    print(f"{len(todo)} lines to judge, {len(cache)} cached")
    if not todo:
        return
    with session() as server:
        cache = _read(f)                        # again: another run may have added to it while this one waited for the slot
        todo = [x for x in todo if D.text_key(x) not in cache]
        for i, line, msg in CAP.answers(todo, lambda x: CAP.chat(server, judge_prompt(m) + x, max_tokens=80), _short):
            mm = re.search(r'"score":\s*([0-9]+(?:\.[0-9]+)?)', msg)
            reason = re.search(r'"reason":\s*"([^"]*)', msg)
            if not mm:
                print(f"  {_short(line)}: no score in the reply: {msg.strip()[:200]!r}")
                continue
            cache[D.text_key(line)] = {"score": float(mm.group(1)), "reason": reason.group(1) if reason else ""}
            f.write_text(json.dumps(cache, indent=0, ensure_ascii=False))
            print(f"  {i}/{len(todo)} {cache[D.text_key(line)]['score']:.0f}  {line[:70]}")


def caption(project: str, session: Session, limit: int, only: Sequence[str]) -> None:
    m = ProjectManifest.load(project)
    kept, _ = prepare_assets(resolve_media_dir(m, None), m)
    todo = CAP.pending(kept, limit, only)
    if not todo:
        print("nothing to caption")
        return
    with session() as server:
        CAP.caption_assets(todo, server)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--url", help="use this OpenAI-compatible server (ends in /v1) instead of this machine's Splash")
    ap.add_argument("--model", default=CAP.DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--dialogue", action="store_true", help="have the model judge each dialogue candidate line (0 to 10)")
    ap.add_argument("--concepts", action="store_true", help="expand the narration lines into expected visuals instead of captioning")
    a = ap.parse_args()

    @contextlib.contextmanager
    def session() -> Iterator[CAP.Server]:
        # entered only when there is work, and after any Whisper transcription: the model (about 27 GB) is an exclusive slot
        with job("captioner", description=f"{a.model} via {a.url or CAP.SERVICE}"), CAP.model_session(a.url, a.model) as server:
            yield server

    with register_run("caption_assets"):        # for `movie-maker jobs list/stop`
        try:
            if a.dialogue:
                judge_dialogue(a.project, session)
            elif a.concepts:
                expand_concepts(a.project, session)
            else:
                caption(a.project, session, a.limit, a.only)
        except CAP.CaptionerError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
