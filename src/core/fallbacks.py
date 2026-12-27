"""Quality fallbacks that must be asked for.

A fallback is a way of finishing a step with something worse than the real thing (the robot ``say`` voice
instead of the cloned one, street tiles in a satellite map). By default every one of them raises
``FallbackNotAllowed``. A caller opts in per kind (``--allow-fallback say_voice``), and each use is logged at
WARNING and recorded in ``FallbackPolicy.events`` so the render result lists exactly what degraded.
"""

from __future__ import annotations

import logging
from typing import Iterable, List, Union

logger = logging.getLogger(__name__)

SAY_VOICE = "say_voice"      # macOS `say` narration instead of the F5 cloned voice
OSM_TILES = "osm_tiles"      # OpenStreetMap street tiles standing in for missing satellite tiles

KNOWN_FALLBACKS = {
    SAY_VOICE: "narration with the macOS `say` voice when F5-TTS fails or no voice sample exists",
    OSM_TILES: "OpenStreetMap street tiles where the satellite tile could not be fetched",
}


class FallbackNotAllowed(RuntimeError):
    """A step could not do its real work and the cheaper fallback was not allowed."""


class FallbackPolicy:
    """The set of allowed fallback kinds plus the log of those used."""

    def __init__(self, allowed: Iterable[str] = ()):
        self.allowed = frozenset(allowed)
        unknown = sorted(self.allowed - set(KNOWN_FALLBACKS))
        if unknown:
            raise ValueError(f"unknown fallback {unknown}; known: {sorted(KNOWN_FALLBACKS)}")
        self.events: List[dict] = []

    @classmethod
    def coerce(cls, value: Union["FallbackPolicy", Iterable[str], None]) -> "FallbackPolicy":
        return value if isinstance(value, FallbackPolicy) else cls(value or ())

    def allows(self, kind: str) -> bool:
        return kind in self.allowed

    def use(self, kind: str, where: str, reason: str) -> dict:
        """Record a fallback about to be used, or raise ``FallbackNotAllowed`` when ``kind`` was not allowed."""
        if not self.allows(kind):
            raise FallbackNotAllowed(f"{where}: {reason}. The '{kind}' fallback ({KNOWN_FALLBACKS.get(kind, kind)}) "
                                     f"is not allowed; pass --allow-fallback {kind} to accept it")
        event = {"kind": kind, "where": where, "reason": reason}
        self.events.append(event)
        logger.warning("FALLBACK %s used for %s: %s", kind, where, reason)
        return event
