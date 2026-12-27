"""Code identity for cache keys, fixed once per process.

Every fingerprint of the render hashes the source of the functions that make a pixel (``inspect.getsource``) so that a change to the code
re-renders exactly what it affects. ``inspect.getsource`` reads the file as it is **now**, while the process runs the code it imported
**then**. In a render that lasts hours, a source file edited in between made the first fingerprint computed late (a table or a key never
asked for before) name files made by the old code with the new code's identity.

``source(fn)`` returns a function's source from the first time it is asked, and ``prime()`` asks for all of them (and computes the main
fingerprints) at the start of a ``render`` or ``iterate`` run, so every fingerprint of the run describes the code the run imported.
``file_hash(path)`` does the same for the few fingerprints that hash a whole module file.
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
from functools import lru_cache
from pathlib import Path

# modules whose functions and classes feed a fingerprint (their source is read through ``source``)
FINGERPRINTED_MODULES = ("src.render.color", "src.render.working", "src.render.hdr", "src.render.framing", "src.render.correction",
                         "src.render.correction_measure", "src.render.camera_match", "src.render.mood", "src.editorial.grade", "src.qa.colour")


@lru_cache(maxsize=None)
def source(obj) -> str:
    """The source of a function or class, read once per process."""
    return inspect.getsource(obj)


@lru_cache(maxsize=None)
def file_hash(path: str, length: int = 8) -> str:
    """Hash of a whole file, read once per process."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:length]


def prime() -> int:
    """Fix the identity of the code of this process: the source of every function and class of the fingerprinted modules, the module files
    that are hashed whole, and the main fingerprints. Returns how many sources were read. Called by ``render`` and ``iterate`` before any
    stage; harmless to call twice."""
    n = 0
    for name in FINGERPRINTED_MODULES:
        mod = importlib.import_module(name)
        for obj in list(vars(mod).values()):
            if (inspect.isfunction(obj) or inspect.isclass(obj)) and getattr(obj, "__module__", None) == name:
                try:
                    source(obj)
                    n += 1
                except (OSError, TypeError):
                    pass
    from src.render import color, framing, hdr, titles, typography, working

    for mod in (titles, typography):
        file_hash(mod.__file__)
    working.fingerprint()
    for look in color.LOOKS:
        color.look_fingerprint(look)
        for out in working.OUTPUTS:
            color.output_fingerprint(look, out)
    hdr.fingerprint()
    framing.solver_fingerprint()
    file_hash(str(Path(typography.__file__)))
    return n
