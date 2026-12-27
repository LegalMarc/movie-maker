"""Synthesizer wiring: lexicon in cache keys, per-sentence caching, settings, real F5 (gated)."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.core.models import VoiceoverSegment
from src.voice.lexicon import Entry, Lexicon
from src.voice.settings import VoiceSettings
from src.voice.synthesizer import VoiceSynthesizer, crossfade, split_sentences, trim_silence


def _seg(text, sid="s"):
    return VoiceoverSegment(segment_id=sid, chapter_id="c", timeline_start_sec=0, duration_sec=0, script_text=text)


def _lex():
    return Lexicon(entries=[Entry("Sete Verdades", respelling="Set vayr dodge", status="approved")])


def test_lexicon_applied_and_cache_key_on_spoken_text(tmp_path, monkeypatch):
    seen = []

    def fake(self, text, out, sample):
        seen.append(text)
        out.write_bytes(b"0" * 2000)
        return True

    monkeypatch.setattr(VoiceSynthesizer, "_synthesize_f5_tts", fake)
    monkeypatch.setattr(VoiceSynthesizer, "_get_audio_duration", staticmethod(lambda p: 1.0))
    sample = tmp_path / "s.wav"
    sample.write_bytes(b"x")
    synth = VoiceSynthesizer(tmp_path, lexicon=_lex())
    a = synth.synthesize(_seg("Sete Verdades is wide."), sample)
    assert seen == ["Set vayr dodge is wide."]
    # the same line again is a cache hit; a line without the word keeps its legacy hash
    synth.synthesize(_seg("Sete Verdades is wide."), sample)
    assert len(seen) == 1
    plain = synth.synthesize(_seg("Rain and cows.", "p"), sample)
    assert plain.name == f"p_{hashlib.md5(b'Rain and cows.').hexdigest()[:8]}.wav"
    # changing the respelling re-synthesizes only the line that contains the word
    lex2 = Lexicon(entries=[Entry("Sete Verdades", respelling="Set vayr dahdsh", status="approved")])
    synth2 = VoiceSynthesizer(tmp_path, lexicon=lex2)
    b = synth2.synthesize(_seg("Sete Verdades is wide."), sample)
    assert b != a and len(seen) == 3
    assert synth2.synthesize(_seg("Rain and cows.", "p"), sample) == plain and len(seen) == 3


def test_non_default_settings_change_cache_key_default_does_not(tmp_path):
    assert VoiceSettings().signature() == ""
    assert VoiceSettings(speed=1.1).signature() != ""
    assert VoiceSettings(speed=1.1).signature() == VoiceSettings(speed=1.1).signature()
    assert VoiceSettings(speed=1.1).signature() != VoiceSettings(speed=1.2).signature()


def test_settings_from_mapping_and_preset_and_unknown_key():
    assert VoiceSettings.from_mapping({"speed": 1.2}).speed == 1.2
    assert VoiceSettings.from_mapping({"preset": "current"}) == VoiceSettings()
    assert VoiceSettings.from_mapping(None) == VoiceSettings()
    with pytest.raises(ValueError):
        VoiceSettings.from_mapping({"speeed": 2})


def test_settings_for_project_reads_voice_section(tmp_path):
    (tmp_path / "story.yaml").write_text("title: t\nvoice:\n  speed: 1.15\n  pause_sec: 0.2\n")
    st = VoiceSettings.for_project(tmp_path)
    assert (st.speed, st.pause_sec) == (1.15, 0.2)
    assert VoiceSettings.for_project(tmp_path / "missing") == VoiceSettings()


def test_split_sentences():
    assert split_sentences("One. Two! Three? Four") == ["One.", "Two!", "Three?", "Four"]
    assert split_sentences("  ") == []


def test_sentence_level_synthesis_caches_per_sentence(tmp_path, monkeypatch):
    calls = []

    def fake_chunked(self, sentence, sample):
        calls.append(sentence)
        return np.ones(24000, dtype=np.float32) * 0.1

    monkeypatch.setattr(VoiceSynthesizer, "_synthesize_chunked", fake_chunked)
    sample = tmp_path / "s.wav"
    sample.write_bytes(b"x")
    synth = VoiceSynthesizer(tmp_path, lexicon=_lex())
    out = synth.synthesize_sentences("Sete Verdades is wide. Legend says so.", sample)
    assert [s for s, _, _ in out] == ["Sete Verdades is wide.", "Legend says so."]  # display spelling
    assert calls == ["Set vayr dodge is wide.", "Legend says so."]                    # spoken spelling
    assert all(p.exists() and abs(d - 1.0) < 0.05 for _, p, d in out)
    out2 = synth.synthesize_sentences("Sete Verdades is wide. Something new here.", sample)
    assert calls[2:] == ["Something new here."]  # first sentence came from cache
    assert out2[0][1] == out[0][1]


def test_f5_join_uses_pause(tmp_path, monkeypatch):
    monkeypatch.setattr(VoiceSynthesizer, "_synthesize_chunked", lambda self, s, p: np.ones(24000, dtype=np.float32) * 0.1)
    sample = tmp_path / "s.wav"
    sample.write_bytes(b"x")
    synth = VoiceSynthesizer(tmp_path, settings=VoiceSettings(pause_sec=0.5))
    out = tmp_path / "o.wav"
    assert synth._synthesize_f5_tts("One. Two.", out, sample)
    data, sr = sf.read(str(out))
    assert sr == 44100
    assert abs(len(data) / sr - (1.0 + 0.5) * 2) < 0.05


def test_trim_silence_and_crossfade():
    sr = 1000
    w = np.concatenate([np.zeros(500), np.ones(1000) * 0.5, np.zeros(500)]).astype(np.float32)
    t = trim_silence(w, sr, head_sec=0.0, tail_sec=0.0)
    assert 990 <= len(t) <= 1010
    a, b = np.ones(100, dtype=np.float32), np.ones(100, dtype=np.float32)
    assert len(crossfade(a, b, 20)) == 180
    assert len(crossfade(a, b, 0)) == 200


F5_READY = bool(os.environ.get("MOVIE_MAKER_RUN_F5")) and bool(
    list(Path("~/.cache/huggingface/hub").expanduser().glob("models--SWivid--F5-TTS")))
SAMPLE = next(iter(sorted(Path("data/inputs/voice_sample").glob("*"))), None)


@pytest.mark.slow
@pytest.mark.skipif(not (F5_READY and SAMPLE), reason="set MOVIE_MAKER_RUN_F5=1 with the F5 checkpoint and a voice sample")
def test_real_f5_renders_a_word(tmp_path):
    from src.voice.word_render import render_word

    synth = VoiceSynthesizer(tmp_path, settings=VoiceSettings(seed=1))
    r = render_word("Set vayr dodge", "We were in {word}, yes.", tmp_path / "w.wav", synth=synth, voice_sample=SAMPLE)
    assert r.path.exists() and 1.0 < r.duration < 8.0


def test_compound_numbers_lose_the_hyphen(tmp_path):
    synth = VoiceSynthesizer(tmp_path, lexicon=_lex())
    assert synth.spoken_text("a town in fifteen forty-six, and Forty-Two more") == "a town in fifteen forty six, and Forty Two more"
    assert synth.spoken_text("a well-known place") == "a well-known place"
