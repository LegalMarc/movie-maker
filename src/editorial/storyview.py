"""What the Script, Score and Cards tabs show: the story.yaml content, budgets, delivery-tag support, measured score
plots and real renders of the on-screen text. Everything is read from the project; nothing here is project specific."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from pathlib import Path
from typing import Dict, List, Optional

from src.editorial import sources as SRC

logger = logging.getLogger(__name__)

#: A chapter's narration is a guide, not a gate: at most this share of the chapter's seconds should be spoken.
MAX_NARRATION_FRACTION = 0.7
CARD_PREVIEW_W = 960


def _wps() -> float:
    try:
        from src.director import planner
        return float(planner.WORDS_PER_SEC)
    except Exception:
        return 2.4


def markup_info(engine: str = "f5") -> dict:
    try:
        from src.voice import markup
        return {"engine": engine, "tags": markup.supported_tags(engine), "emotion": list(markup.EMOTION_TAGS), "available": True}
    except Exception:
        return {"engine": engine, "tags": {"pause": "applied"}, "emotion": ["warm", "wry", "excited", "calm"], "available": False}


def type_tokens() -> dict:
    try:
        from src.render import typography as TY
        g = lambda n, d: getattr(TY, n, d)
        return {"title": g("TITLE_SIZE", 64), "kicker": g("KICKER_SIZE", 20), "subtitle": g("SUBTITLE_SIZE", 28), "kicker_track": g("KICKER_TRACK", .3),
                "card_kicker": g("CARD_KICKER_SIZE", 23), "card_subtitle": g("CARD_SUBTITLE_SIZE", 31), "card_kicker_track": g("CARD_KICKER_TRACK", .42),
                "map_pin": g("MAP_PIN_LABEL_SIZE", 30), "margin_x": g("MARGIN_X", 96), "margin_bottom": g("MARGIN_BOTTOM", 118), "off_white": list(g("OFF_WHITE", (244, 239, 230))),
                "width": g("W", 1920), "height": g("H", 1080)}
    except Exception:
        return {}


def mood_names() -> List[str]:
    """The names a chapter's mood may take (``render.mood.MOODS``), for the Grade tab's chapter control."""
    try:
        from src.render.mood import MOODS
        return list(MOODS)
    except Exception:
        return []


def score_plots(root: Path, out: Path) -> List[dict]:
    """Measured density and energy plots of the last score, if the project (or its reports) has them."""
    found: List[Path] = []
    for d in [root / "score", *sorted((root.parents[1] / "docs" / "reports").glob("*music_assets"))] if len(root.parents) > 1 else [root / "score"]:
        if d.is_dir():
            found += sorted(p for p in d.glob("*.png") if p.name.startswith(("score_", "cue_")))
    res = []
    out.mkdir(parents=True, exist_ok=True)
    keep = set()
    for p in found:
        dst = out / p.name
        if not dst.exists() or dst.stat().st_mtime < p.stat().st_mtime:
            shutil.copyfile(p, dst)
        keep.add(dst)
        res.append({"name": p.stem, "path": f"score/{p.name}", "kind": "overall" if p.name.startswith("score_") else "cue"})
    for f in out.glob("*.png"):
        if f not in keep:
            f.unlink()
    return res


def story_snapshot(root: Path) -> Optional[dict]:
    if not (root / "story.yaml").exists():
        return None
    data, _ = SRC.load_story(root)
    music = data.get("music") or {}
    d = data.get("date")
    return {
        "title": data.get("title") or "", "description": data.get("description") or "", "date": d.isoformat() if hasattr(d, "isoformat") else (d or ""),
        "opening_card": data.get("opening_card"), "end_card": data.get("end_card"), "forbidden": data.get("forbidden_spellings") or [],
        "chapters": [{"id": c.get("id"), "name": c.get("name"), "card": c.get("card") or {}, "script": c.get("script") or "", "map": c.get("map") or {},
                      "mood": c.get("mood") or {}} for c in data.get("chapters") or []],
        "moods": mood_names(),
        "music": {"palette": music.get("palette") or {}, "crossfade_sec": music.get("crossfade_sec"), "movements": [m.get("key") for m in music.get("movements") or []]},
        "budget": {"wps": _wps(), "max_fraction": MAX_NARRATION_FRACTION}, "markup": markup_info(), "type": type_tokens(),
        "changed": SRC.read_changed(root), "canonical": SRC.canonical((root / "story.yaml").read_text(encoding="utf-8")),
    }


# ----------------------------------------------------------------- real renders of the on-screen text

def _cover(img, w: int, h: int):
    from PIL import Image
    r = max(w / img.width, h / img.height)
    img = img.resize((int(img.width * r + .5), int(img.height * r + .5)), Image.LANCZOS)
    x, y = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((x, y, x + w, y + h))


def render_card_previews(root: Path, out: Path, backgrounds: Dict[str, str], effective: Optional[Dict[str, object]] = None, say=lambda m: None) -> Dict[str, str]:
    """Render each card with ``src.render.titles`` (the film's own renderer) into small JPEGs. ``backgrounds`` maps a chapter id to a
    thumbnail to lay its lower third over; ``effective`` overlays edits (path -> value) so pending edits can be previewed. Cached by content."""
    try:
        from PIL import Image
        from src.render import titles, typography
    except Exception as e:
        say(f"  card previews unavailable ({e})")
        return {}
    data, _ = SRC.load_story(root)
    eff = effective or {}
    def val(path: str, base):
        return eff.get(path, base) if path in eff else base
    out.mkdir(parents=True, exist_ok=True)
    made: Dict[str, str] = {}
    fp = typography.fingerprint() if hasattr(typography, "fingerprint") else ""
    def save(name: str, key: str, draw):
        f = out / f"{name}-{hashlib.sha1((key + fp).encode()).hexdigest()[:8]}.jpg"
        made[name] = f"cards/{f.name}"
        if f.exists():
            return
        try:
            for old in out.glob(f"{name}-*.jpg"):
                old.unlink()
            im = draw().convert("RGB")
            im.resize((CARD_PREVIEW_W, int(CARD_PREVIEW_W * im.height / im.width)), Image.LANCZOS).save(f, quality=88)
        except Exception as e:
            made.pop(name, None)
            say(f"  card preview {name} failed: {e}")
    tmp = out / "_tmp.png"
    oc = {k: val(f"opening_card/{k}", (data.get("opening_card") or {}).get(k)) for k in SRC.CARD_FIELDS} if data.get("opening_card") is not None or any(p.startswith("opening_card/") for p in eff) else None
    if oc is not None:
        save("opening", json.dumps(oc, sort_keys=True), lambda: Image.open(titles.render_title_card(oc.get("kicker"), oc.get("title") or "", oc.get("subtitle"), tmp, background="black")))
    ec = {k: val(f"end_card/{k}", (data.get("end_card") or {}).get(k)) for k in SRC.CARD_FIELDS} if data.get("end_card") is not None or any(p.startswith("end_card/") for p in eff) else None
    if ec is not None:
        save("end", json.dumps(ec, sort_keys=True), lambda: Image.open(titles.render_end_card(ec.get("title") or "", [ec["subtitle"]] if ec.get("subtitle") else [], tmp, kicker=ec.get("kicker"), background="black")))
    for c in data.get("chapters") or []:
        cid = c.get("id")
        card = {k: val(f"chapters/{cid}/card/{k}", (c.get("card") or {}).get(k)) for k in SRC.CARD_FIELDS}
        bg = backgrounds.get(cid)

        def draw(card=card, bg=bg):
            lt = Image.open(titles.render_lower_third(card.get("kicker") or "", card.get("title") or "", card.get("subtitle"), tmp)).convert("RGBA")
            base = _cover(Image.open(bg).convert("RGB"), lt.width, lt.height) if bg and Path(bg).exists() else Image.new("RGB", lt.size, (24, 26, 28))
            base.paste(lt, (0, 0), lt)
            return base
        save(f"chapter-{cid}", json.dumps([card, bg], sort_keys=True), draw)
    tmp.unlink(missing_ok=True)
    for f in out.glob("*.jpg"):  # prune previews of cards that no longer exist
        if f"cards/{f.name}" not in made.values():
            f.unlink()
    return made
