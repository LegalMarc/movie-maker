"""Q3: the preview process renders its intermediates as ProRes LT (a chapter would otherwise leave about 1 GB of HQ files), unless told otherwise."""
import os

import pytest

from src.render import intermediate as I
from src.render import preview as PV


@pytest.fixture(autouse=True)
def restore_codec():
    keep = os.environ.get("MOVIE_MAKER_PRORES_PROFILE")
    I.select.cache_clear()
    yield
    if keep is None:
        os.environ.pop("MOVIE_MAKER_PRORES_PROFILE", None)
    else:
        os.environ["MOVIE_MAKER_PRORES_PROFILE"] = keep
    I.select.cache_clear()


def test_the_preview_defaults_to_prores_lt_and_keeps_a_profile_that_was_asked_for(monkeypatch):
    monkeypatch.delenv("MOVIE_MAKER_PRORES_PROFILE", raising=False)
    monkeypatch.setenv("MOVIE_MAKER_INTERMEDIATE", "prores_ks")
    assert PV.use_preview_codec() == "lt" and I.select().profile == "lt"
    assert "lt" in I.codec_id() and "hq" not in I.codec_id()          # the profile is in every cache key, so these files never mix with the full render's
    monkeypatch.setenv("MOVIE_MAKER_PRORES_PROFILE", "hq")
    assert PV.use_preview_codec() == "hq" and I.select().profile == "hq"
