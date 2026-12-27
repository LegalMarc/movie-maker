"""Quality fallbacks fail loudly unless allowed: narration (`say`), duration probe, map tiles, CLI flag."""

import hashlib
import logging

import pytest

from src.core.fallbacks import FallbackNotAllowed, FallbackPolicy
from src.core.models import VoiceoverSegment
from src.voice.synthesizer import VoiceSynthesizer


def _seg(text="Rain and cows.", sid="s"):
    return VoiceoverSegment(segment_id=sid, chapter_id="c", timeline_start_sec=0, duration_sec=0, script_text=text)


def _fake_say(self, text, out):
    out.write_bytes(b"1" * 2000)


@pytest.fixture
def patched(monkeypatch):
    calls = {"f5": 0, "say": 0}

    def f5_fails(self, text, out, sample):
        calls["f5"] += 1
        raise RuntimeError("mps out of memory")

    def say(self, text, out):
        calls["say"] += 1
        _fake_say(self, text, out)

    monkeypatch.setattr(VoiceSynthesizer, "_synthesize_f5_tts", f5_fails)
    monkeypatch.setattr(VoiceSynthesizer, "_synthesize_local_fallback", say)
    monkeypatch.setattr(VoiceSynthesizer, "_get_audio_duration", staticmethod(lambda p: 1.0))
    return calls


@pytest.fixture
def sample(tmp_path):
    p = tmp_path / "sample.wav"
    p.write_bytes(b"x")
    return p


def test_f5_failure_raises_by_default_and_names_segment_and_cause(tmp_path, patched, sample):
    synth = VoiceSynthesizer(tmp_path)
    with pytest.raises(FallbackNotAllowed) as exc:
        synth.synthesize(_seg(sid="vo_cluster_3"), sample)
    msg = str(exc.value)
    assert "vo_cluster_3" in msg and "mps out of memory" in msg and "say_voice" in msg
    assert isinstance(exc.value.__cause__, RuntimeError)
    assert patched["say"] == 0 and synth.fallback_events == []
    assert not list(synth.cache_dir.glob("*.wav"))


def test_no_voice_sample_raises_by_default(tmp_path, patched):
    synth = VoiceSynthesizer(tmp_path)
    with pytest.raises(FallbackNotAllowed, match="no voice sample"):
        synth.synthesize(_seg(), None)
    with pytest.raises(FallbackNotAllowed, match="not found"):
        synth.synthesize(_seg(), tmp_path / "missing.wav")
    assert patched["say"] == 0


def test_allowed_fallback_uses_distinct_cache_key_and_records_event(tmp_path, patched, sample, caplog):
    synth = VoiceSynthesizer(tmp_path, allow_fallbacks={"say_voice"})
    with caplog.at_level(logging.WARNING):
        out = synth.synthesize(_seg(sid="vo_a"), sample)
    f5_name = f"vo_a_{hashlib.md5(b'Rain and cows.').hexdigest()[:8]}.wav"
    assert out.name == f5_name.replace(".wav", "_say.wav") and out.exists()
    assert not (synth.cache_dir / f5_name).exists()
    assert [e["kind"] for e in synth.fallback_events] == ["say_voice"]
    assert "vo_a" in synth.fallback_events[0]["where"] and "mps out of memory" in synth.fallback_events[0]["reason"]
    assert any("FALLBACK say_voice" in r.message and r.levelno == logging.WARNING for r in caplog.records)


def test_fallback_wav_is_not_reused_as_cloned_voice(tmp_path, patched, sample, monkeypatch):
    allowed = VoiceSynthesizer(tmp_path, allow_fallbacks={"say_voice"})
    allowed.synthesize(_seg(), sample)                       # leaves a `say` wav in the cache
    # F5 now works: it must run (no cache hit on the robot wav) and write the real name
    def f5_ok(self, text, out, s):
        out.write_bytes(b"2" * 2000)
        return True

    monkeypatch.setattr(VoiceSynthesizer, "_synthesize_f5_tts", f5_ok)
    out = VoiceSynthesizer(tmp_path).synthesize(_seg(), sample)
    assert not out.name.endswith("_say.wav") and out.read_bytes() == b"2" * 2000
    # and a strict synthesizer whose F5 fails again does not pick the cached `say` wav up either
    monkeypatch.setattr(VoiceSynthesizer, "_synthesize_f5_tts", lambda self, t, o, s: (_ for _ in ()).throw(RuntimeError("x")))
    out.unlink()
    with pytest.raises(FallbackNotAllowed):
        VoiceSynthesizer(tmp_path).synthesize(_seg(), sample)


def test_sentence_wav_without_sample_is_gated_even_when_cached(tmp_path, patched):
    allowed = VoiceSynthesizer(tmp_path, allow_fallbacks=["say_voice"])
    wav = allowed._sentence_wav("Rain and cows.", None)
    assert wav.exists() and patched["say"] == 1
    assert [e["kind"] for e in allowed.fallback_events] == ["say_voice"]
    strict = VoiceSynthesizer(tmp_path)                       # same cache, `say` wav already there
    with pytest.raises(FallbackNotAllowed, match="Rain and cows"):
        strict._sentence_wav("Rain and cows.", None)


def test_sentence_wav_with_missing_sample_file_keys_as_say(tmp_path, patched, sample):
    synth = VoiceSynthesizer(tmp_path, allow_fallbacks=["say_voice"])
    with_ref = synth._sentence_wav("One.", None)
    missing = synth._sentence_wav("One.", tmp_path / "gone.wav")
    assert with_ref == missing                                # both are `say`, neither can collide with an F5 key


def test_unknown_fallback_kind_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown fallback"):
        VoiceSynthesizer(tmp_path, allow_fallbacks={"robot"})
    assert FallbackPolicy().allowed == frozenset()


def test_shared_policy_collects_events_across_components(tmp_path, patched, sample):
    policy = FallbackPolicy(["say_voice"])
    VoiceSynthesizer(tmp_path, allow_fallbacks=policy).synthesize(_seg(), sample)
    assert len(policy.events) == 1


def test_audio_duration_probe_failure_raises(tmp_path):
    with pytest.raises(RuntimeError, match="cannot probe"):
        VoiceSynthesizer._get_audio_duration(tmp_path / "nope.wav")


def test_local_fallback_failure_raises_not_silence(tmp_path, monkeypatch):
    import subprocess

    def boom(*a, **k):
        raise subprocess.CalledProcessError(1, "say")

    monkeypatch.setattr(subprocess, "run", boom)
    out = tmp_path / "x.wav"
    with pytest.raises(RuntimeError, match="say"):
        VoiceSynthesizer(tmp_path, allow_fallbacks=["say_voice"])._synthesize_local_fallback("hi", out)
    assert not out.exists()


def test_sentence_timing_does_not_swallow_a_refused_fallback(tmp_path, patched):
    from src.director.sentences import time_sentences

    synth = VoiceSynthesizer(tmp_path)
    with pytest.raises(FallbackNotAllowed):
        time_sentences("One. Two.", 4.0, None, synth, voice_sample_path=None)


# ----- map tiles -------------------------------------------------------------------------------------------


class _Resp:
    def __init__(self, status):
        self.status_code = status
        self.content = b""

    def raise_for_status(self):
        if self.status_code != 200:
            raise RuntimeError(f"HTTP {self.status_code}")


def _png():
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (256, 256), (200, 10, 10)).save(buf, "PNG")
    return buf.getvalue()


class _Client:
    """Esri always 404s; OpenStreetMap serves unless ``osm_ok`` is False."""

    osm_ok = True

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get(self, url):
        if "arcgisonline" in url:
            return _Resp(404)
        r = _Resp(200 if self.osm_ok else 503)
        r.content = _png()
        return r


def _animator(tmp_path, fallbacks=None):
    from src.geo.map_anim import MapAnimator

    return MapAnimator(tmp_path, 320, 180, 30, fallbacks=fallbacks)


def test_osm_tile_substitution_raises_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr("src.geo.map_anim.httpx.Client", _Client)
    with pytest.raises(FallbackNotAllowed, match="osm_tiles"):
        _animator(tmp_path)._stitch_tiles(10, 100, 101, 200, 200)


def test_osm_tile_substitution_when_allowed_is_recorded_once_and_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr("src.geo.map_anim.httpx.Client", _Client)
    policy = FallbackPolicy(["osm_tiles"])
    a = _animator(tmp_path, policy)
    img, complete = a._stitch_tiles(10, 100, 101, 200, 200)
    assert complete is False and img.size == (512, 256) and img.getpixel((10, 10)) == (200, 10, 10)
    assert [e["kind"] for e in policy.events] == ["osm_tiles"]
    a._get_basemap(10, (32.7, 32.71, -16.6, -16.59))          # the substituted basemap must not be cached as satellite
    assert not list((tmp_path / "maps").glob("basemap_*.png"))


def test_tile_missing_from_both_servers_raises_even_when_allowed(tmp_path, monkeypatch):
    class Dead(_Client):
        osm_ok = False

    monkeypatch.setattr("src.geo.map_anim.httpx.Client", Dead)
    with pytest.raises(RuntimeError, match="Esri or OpenStreetMap"):
        _animator(tmp_path, ["osm_tiles"])._stitch_tiles(10, 100, 100, 200, 200)


# ----- CLI -------------------------------------------------------------------------------------------------


def test_cli_render_passes_allow_fallback(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    import src.cli as cli
    import src.render.render_run as rr

    seen = {}
    monkeypatch.setenv("MOVIE_MAKER_RUNS_DIR", str(tmp_path / "runs"))   # the render command opens a checkpoint run
    monkeypatch.setattr(cli, "_manifest", lambda p: type("M", (), {"output_filename": "o.mp4", "voice": {}})())
    monkeypatch.setattr(cli, "resolve_media_dir", lambda m, d: tmp_path)
    monkeypatch.setattr(cli, "_voice_sample", lambda m=None: None)
    monkeypatch.setattr(rr, "run_render", lambda *a, **k: seen.update(k) or {"output": "o", "duration_sec": 1, "shots": 1, "master": {}})
    r = CliRunner().invoke(cli.app, ["render", "--project", "p", "--allow-fallback", "say_voice", "--allow-fallback", "osm_tiles"])
    assert r.exit_code == 0, r.output
    assert seen["allow_fallbacks"] == ["say_voice", "osm_tiles"]
    bad = CliRunner().invoke(cli.app, ["render", "--project", "p", "--allow-fallback", "robot"])
    assert bad.exit_code != 0
