"""Test selection: tests that read the real media archive, real caches or load a model are marked ``slow`` and skipped
by default, so the default run stays fast under load. ``pytest --slow`` runs everything.

The cache folder is private to a test run: ``CACHE_DIR`` (what ``src.core.config`` reads when it is first imported) is pointed at a temporary folder here,
before any test module imports ``src``, so even a module that copied the path at import time writes there and never into the real ``data/cache``.
The folder is made once by the process that starts the run, workers started by xdist inherit it, and it is removed at exit. A ``--slow`` run keeps the
real cache, because the slow tests read it on purpose."""

import atexit
import os
import shutil
import sys
import tempfile

import pytest

if "--slow" not in sys.argv and not os.environ.get("MM_TEST_CACHE_DIR"):
    _SESSION_CACHE = tempfile.mkdtemp(prefix="mm_test_cache_")
    os.environ["MM_TEST_CACHE_DIR"] = os.environ["CACHE_DIR"] = _SESSION_CACHE
    atexit.register(shutil.rmtree, _SESSION_CACHE, ignore_errors=True)   # only the starting process gets here: its workers inherit both variables
elif os.environ.get("MM_TEST_CACHE_DIR"):
    os.environ["CACHE_DIR"] = os.environ["MM_TEST_CACHE_DIR"]


def pytest_addoption(parser):
    parser.addoption("--slow", action="store_true", default=False,
                     help="also run tests marked slow (real media, real caches or a model)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--slow"):
        return
    skip = pytest.mark.skip(reason="slow: real media or a model; run with --slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _private_cache_dir(request, tmp_path, monkeypatch):
    """Each test gets a cache folder of its own, so one test's cache entries never reach the next: code that reads ``src.core.config.CACHE_DIR`` when it runs
    (the editorial export's speech and motion probes, for one) uses it. This does not move a path a module copied at import time: the session folder set at the top of
    this file does that. Tests marked ``slow`` read real caches on purpose and keep the real one."""
    if "slow" not in request.keywords:
        monkeypatch.setattr("src.core.config.CACHE_DIR", tmp_path / "cache")


# ------------------------------------------------------------------ colour tables

def _reset_fingerprint_caches():
    """The caches that hold a fingerprint or a lattice computed under one table size: a test that changes ``LUT_SIZE`` or ``LUT_DIR`` clears
    them before and after, so a 9-point lattice or a size-9 name is never served to the next test of the worker."""
    from src.render import color, hdr, working

    color._grade_lut.cache_clear()
    color.look_fingerprint.cache_clear()
    hdr.fingerprint.cache_clear()
    working.fingerprint.cache_clear()


def _guard_real_luts(mp, real: "Path") -> None:
    """Make every writer of a colour table raise when its target is under the real ``assets/luts``: wrapped at the write sites (not a diff of
    the folder afterwards, which a render running at the same time would trip)."""
    from pathlib import Path

    from src.render import color, correction, hdr

    real_root = Path(real).resolve()

    def under_real(path) -> bool:
        p = Path(path).resolve()
        return p == real_root or real_root in p.parents

    def checked_before(fn, arg=0):
        def wrapper(*a, **k):
            target = a[arg] if len(a) > arg else k.get("path") or k.get("p")
            assert target is None or not under_real(target), f"{fn.__name__} would write {target}, inside the real colour tables folder {real_root}"
            return fn(*a, **k)
        wrapper.__name__ = fn.__name__
        return wrapper

    def checked_after(fn):
        def wrapper(*a, **k):
            out = fn(*a, **k)
            assert not under_real(out), f"{fn.__name__} wrote {out}, inside the real colour tables folder {real_root}"
            return out
        wrapper.__name__ = fn.__name__
        return wrapper

    mp.setattr(color, "_write_atomic", checked_before(color._write_atomic, 0))
    mp.setattr(hdr, "_write_1d", checked_before(hdr._write_1d, 0))
    mp.setattr(correction, "ensure_shaper", checked_after(correction.ensure_shaper))
    mp.setattr(correction, "ensure_tone", checked_after(correction.ensure_tone))


@pytest.fixture(scope="session", autouse=True)
def _luts_in_a_session_tmp(tmp_path_factory):
    """No test writes the real ``assets/luts``. The folder every test sees is a per-session temporary one that links to the real tables that
    already exist (so they are not rebuilt) and receives anything a test generates; the writers of colour tables are wrapped to raise when a
    target resolves under the real folder (``_guard_real_luts``)."""
    import os

    from src.render import color

    real = color.LUT_DIR
    tmp = tmp_path_factory.mktemp("luts")
    if real.is_dir():
        for p in real.glob("*.cube"):
            os.symlink(p, tmp / p.name)
    mp = pytest.MonkeyPatch()
    mp.setattr(color, "LUT_DIR", tmp)
    _guard_real_luts(mp, real)
    _reset_fingerprint_caches()
    yield tmp
    mp.undo()
    _reset_fingerprint_caches()


@pytest.fixture
def small_luts(monkeypatch, tmp_path):
    """Small colour tables (a 9-point lattice, 17-point graphics table) in a temporary folder, with every fingerprint and lattice cache cleared on
    setup and teardown so nothing computed under the small sizes survives the test. Returns the folder."""
    from src.render import color, hdr

    _reset_fingerprint_caches()
    monkeypatch.setattr(color, "LUT_DIR", tmp_path / "luts")
    monkeypatch.setattr(color, "LUT_SIZE", 9)
    monkeypatch.setattr(hdr, "GFX_LUT_SIZE", 17)
    _reset_fingerprint_caches()
    yield tmp_path / "luts"
    monkeypatch.undo()
    _reset_fingerprint_caches()
