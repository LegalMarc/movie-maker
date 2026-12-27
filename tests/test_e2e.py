"""End-to-end test (R4): a generated ten-asset project goes through the real ``movie-maker render`` and the film QA.

One run of ``src.core.selftest.run_selftest`` (about 100 s: generate, render, resume, review database and captions) and
one test per check it makes. No model and no network: the narration is the ``say_voice`` fallback, the score is a given WAV,
the map basemap is a cached drawing. Skipped unless ``--slow`` is given; skipped on a machine without macOS, the Daniel
voice or HEIC writing.

``MOVIE_MAKER_SELFTEST_BUDGET`` sets the time budget in seconds (default 150; the target on a quiet machine is 120).
"""

import os

import pytest

from src.core.selftest import SelfTestUnavailable, run_selftest
from src.core.selftest_checks import CHECK_NAMES

pytestmark = [pytest.mark.slow, pytest.mark.xdist_group("selftest")]   # one worker runs the whole module: one render at a time (needs --dist loadgroup, set in pyproject.toml)

BUDGET_SEC = float(os.environ.get("MOVIE_MAKER_SELFTEST_BUDGET", "150"))


@pytest.fixture(scope="module")
def selftest():
    try:
        return run_selftest()
    except SelfTestUnavailable as e:
        pytest.skip(str(e))


@pytest.mark.parametrize("name", CHECK_NAMES)
def test_check(selftest, name):
    check = selftest.get(name)
    assert check.ok, f"{name}: {check.detail}"


def test_every_check_ran(selftest):
    assert [c.name for c in selftest.checks] == CHECK_NAMES


def test_time_budget(selftest):
    assert selftest.seconds < BUDGET_SEC, f"{selftest.seconds:.0f} s against a budget of {BUDGET_SEC:.0f} s: " + ", ".join(
        f"{k} {v:.0f} s" for k, v in selftest.timings.items())
