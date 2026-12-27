"""Expected visuals of a narration line, from a local language model (optional, cached).

Word embeddings are poor at relating a phrase to what it looks like. A
local model is good at it, so ``scripts/caption_assets.py --concepts`` asks it once per narration line what a
camera could show while the line is spoken and stores the list in ``data/cache/tags/concepts.json``. Planning
only reads the cache; with no cache the matcher uses the narration's own words.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

from src.core.config import CACHE_DIR

CONCEPTS_FILE = Path(CACHE_DIR) / "tags" / "concepts.json"
_cache: Optional[Dict[str, List[str]]] = None


def _key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def load() -> Dict[str, List[str]]:
    global _cache
    if _cache is None:
        try:
            _cache = json.loads(CONCEPTS_FILE.read_text()) if CONCEPTS_FILE.exists() else {}
        except Exception:
            _cache = {}
    return _cache


def reload() -> None:
    global _cache
    _cache = None


def expected_visuals(text: str) -> List[str]:
    """Single words the line suggests a camera could show (lowercase), from the cache; empty when unknown."""
    out: List[str] = []
    for phrase in load().get(_key(text), []):
        out += [w for w in re.findall(r"[a-zà-ÿ]+", phrase.lower()) if len(w) >= 3]
    seen, uniq = set(), []
    for w in out:
        if w not in seen:
            seen.add(w)
            uniq.append(w)
    return uniq
