import json
import shutil
import subprocess
from pathlib import Path

import pytest

from src.audio import transcribe as T


def test_transcript_roundtrip_and_confidence_filter():
    tr = T.Transcript(language="en", segments=[
        T.Segment(0, 2, "Hello there.", -0.2, 0.01, [T.Word(0, 1, "Hello", 0.9), T.Word(1, 2, "there.", 0.9)]),
        T.Segment(3, 4, "Thank you.", -0.3, 0.0),                # a known hallucination on noise
        T.Segment(5, 6, "mumble", -1.6, 0.1),                    # implausible log-prob
        T.Segment(7, 8, "wind", -0.2, 0.9)])                     # probably not speech
    again = T.Transcript.from_dict(json.loads(json.dumps(tr.to_dict())))
    assert again == tr
    assert [s.text for s in tr.speech_segments()] == ["Hello there."]
    assert tr.text.startswith("Hello there.")
    assert len(tr.words()) == 2


def test_cache_key_depends_on_file_range_language_and_model(tmp_path):
    f = tmp_path / "a.wav"
    f.write_bytes(b"1")
    k = T.cache_key(f, None, None, None)
    assert k == T.cache_key(f, None, None, None)
    assert k != T.cache_key(f, 1.0, None, None)
    assert k != T.cache_key(f, None, None, "pt")
    assert k != T.cache_key(f, None, None, None, "other-model")
    f.write_bytes(b"22")
    assert k != T.cache_key(f, None, None, None)


def _make_wav(path: Path, seconds=1.0, freq=440):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency={freq}:duration={seconds}", str(path)], check=True)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_results_are_cached_and_offsets_applied(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "CACHE_DIR", tmp_path / "cache")
    wav = tmp_path / "tone.wav"
    _make_wav(wav, 3.0)
    calls = []

    def fake_model(wav_path, language, model):
        calls.append((language, model))
        return {"language": "en", "segments": [{"start": 0.0, "end": 1.0, "text": " hi there", "avg_logprob": -0.1, "no_speech_prob": 0.0,
                                                "words": [{"word": " hi", "start": 0.0, "end": 0.4, "probability": 0.9}, {"word": " there", "start": 0.4, "end": 1.0, "probability": 0.8}]}]}

    monkeypatch.setattr(T, "_run_model", fake_model)
    a = T.transcribe(wav, start=1.0, end=3.0)
    assert len(calls) == 1
    assert a.segments[0].start == 1.0 and a.segments[0].words[1].end == 2.0   # source-file timeline
    b = T.transcribe(wav, start=1.0, end=3.0)
    assert len(calls) == 1 and b == a                                          # served from the cache
    T.transcribe(wav, start=0.0, end=2.0)
    assert len(calls) == 2                                                     # a different range is a different entry
    assert list((tmp_path / "cache" / "transcripts").glob("*.json"))


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_silent_or_audioless_files_never_reach_the_model(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(T, "_run_model", lambda *a, **k: pytest.fail("model must not run"))
    silent = tmp_path / "silent.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "1", str(silent)], check=True)
    tr = T.transcribe(silent)
    assert tr.segments == [] and tr.audible is False
    novid = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10", "-t", "1", str(novid)], check=True)
    assert T.transcribe(novid).audible is False


def test_transcribe_all_survives_a_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "CACHE_DIR", tmp_path / "cache")
    good, bad = tmp_path / "g.wav", tmp_path / "missing.wav"
    good.write_bytes(b"x")
    monkeypatch.setattr(T, "transcribe", lambda p, **k: T.Transcript("en") if Path(p) == good else (_ for _ in ()).throw(FileNotFoundError(p)))
    out = T.transcribe_all([good, bad])
    assert out[str(good)].language == "en" and out[str(bad)].audible is False


def _model_cached() -> bool:
    try:
        import mlx_whisper  # noqa: F401
    except Exception:
        return False
    return Path(T._model_ref(T.DEFAULT_MODEL)).exists() and bool(shutil.which("say"))


@pytest.mark.slow
@pytest.mark.skipif(not _model_cached(), reason="needs mlx-whisper, the cached large-v3-turbo model and macOS `say`")
def test_real_asr_transcribes_synthetic_speech_with_word_times(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "CACHE_DIR", tmp_path / "cache")
    aiff = tmp_path / "s.aiff"
    subprocess.run(["say", "-v", "Samantha", "-o", str(aiff), "The harbour lights come on in the evening."], check=True)
    tr = T.transcribe(aiff, language="en")
    assert tr.audible and tr.language == "en"
    text = tr.text.lower()
    assert "harbor" in text or "harbour" in text
    ws = tr.words()
    assert len(ws) >= 6 and all(a.end >= a.start for a in ws) and ws[0].start < ws[-1].start
