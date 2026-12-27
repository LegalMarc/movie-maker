"""Delivery markup: parsing, stripping, engine support table, synthesizer integration with a fake model."""

import hashlib

import numpy as np
import pytest

from src.core.models import VoiceoverSegment
from src.voice import markup
from src.voice.lexicon import Entry, Lexicon
from src.voice.settings import VoiceSettings
from src.voice.synthesizer import VoiceSynthesizer, _split_emphasis


def test_strip_markup_gives_display_text():
    t = "We arrived. [pause 0.6] It was *really* quiet, [wry] and cold [pause 300ms]."
    assert markup.strip_markup(t) == "We arrived. It was really quiet, and cold."


def test_plain_text_has_no_markup_and_empty_signature():
    assert not markup.has_markup("Just a sentence, with a comma.")
    assert markup.signature("Just a sentence.") == ""
    assert markup.parse("Just a sentence.") == [markup.Item("speech", "Just a sentence.")]


def test_parse_pauses_emphasis_and_mood_scope():
    items = markup.parse("Hello *there* friend. [pause 0.5] [warm] Nice to see you. And again.")
    kinds = [i.kind for i in items]
    assert kinds == ["speech", "pause", "speech", "speech"]
    assert items[0].emphasis == ("there",) and items[0].text == "Hello there friend."
    assert items[1].seconds == 0.5
    assert items[2].mood == "warm"
    assert items[3].mood is None          # a mood ends with its sentence


def test_pause_units_and_clamp():
    assert markup.parse("[pause 250ms]")[0].seconds == 0.25
    assert markup.parse("[pause 2s]")[0].seconds == 2.0
    assert markup.parse("[pause 99]")[0].seconds == markup.MAX_PAUSE_SEC


def test_unknown_tag_is_a_mood_and_ignored_by_engines():
    assert markup.parse("[bewildered] Oh.")[0].mood == "bewildered"
    assert "bewildered" not in markup.supported_tags("moss")


def test_supported_tags_per_engine():
    f5, moss = markup.supported_tags("f5"), markup.supported_tags("moss")
    assert f5["pause"] == moss["pause"] == "applied"
    assert f5["emphasis"] == "approximated" and moss["emphasis"] == "ignored"
    assert f5["warm"] == "ignored" and moss["warm"] == "approximated"
    assert set(markup.EMOTION_TAGS) <= set(f5)
    with pytest.raises(ValueError):
        markup.supported_tags("nope")


def test_signature_changes_with_directives():
    a = markup.signature("Hi *there*.")
    assert a and a != markup.signature("Hi there.") and a != markup.signature("Hi *Hi*.")
    assert markup.signature("A [pause 1] b.") != markup.signature("A [pause 2] b.")


def test_moss_params_for_mood():
    assert markup.moss_params("excited")["audio_temperature"] > markup.moss_params("calm")["audio_temperature"]
    assert markup.moss_params(None) == {} and markup.moss_params("zzz") == {}


def test_split_emphasis():
    assert _split_emphasis("Hello there friend.", ("there",)) == [("Hello", False), ("there", True), ("friend.", False)]
    assert _split_emphasis("plain", ()) == [("plain", False)]


# ------------------------------------------------------------- synthesizer

@pytest.fixture
def fake(tmp_path, monkeypatch):
    calls = []

    def phrase(self, ref, text, phrase, speed=None):
        calls.append((phrase, speed if speed is not None else self.settings.speed))
        return np.ones(24000, dtype=np.float32) * 0.1

    monkeypatch.setattr(VoiceSynthesizer, "_synthesize_single_phrase", phrase)
    monkeypatch.setattr(VoiceSynthesizer, "_ref_audio", lambda self, p: (None, "ref"))
    sample = tmp_path / "s.wav"
    sample.write_bytes(b"x")
    return calls, sample


def test_pause_is_exact_silence_and_markup_never_reaches_model(tmp_path, fake):
    calls, sample = fake
    synth = VoiceSynthesizer(tmp_path)
    out = synth.synthesize_sentences("One thing. [pause 1.5] Then more.", sample)
    assert [c[0] for c in calls] == ["One thing.", "Then more."]
    assert [s for s, _, _ in out] == ["One thing.", "Then more."]
    assert abs(out[1][2] - (1.5 + 1.0)) < 0.05     # pause then a 1 s clip


def test_emphasis_splits_slower_and_mood_ignored(tmp_path, fake):
    calls, sample = fake
    synth = VoiceSynthesizer(tmp_path, settings=VoiceSettings(speed=1.0))
    synth.synthesize_sentences("It was *really* quiet. [warm] Fine.", sample)
    assert [c[0] for c in calls] == ["It was", "really", "quiet.", "Fine."]
    assert calls[1][1] == pytest.approx(markup.EMPHASIS_SPEED) and calls[0][1] == 1.0


def test_cache_key_includes_directives_and_plain_text_key_unchanged(tmp_path, monkeypatch):
    seen = []

    def f5(self, text, out, sample):
        seen.append(text)
        out.write_bytes(b"0" * 2000)
        return True

    monkeypatch.setattr(VoiceSynthesizer, "_synthesize_f5_tts", f5)
    monkeypatch.setattr(VoiceSynthesizer, "_get_audio_duration", staticmethod(lambda p: 1.0))
    sample = tmp_path / "s.wav"
    sample.write_bytes(b"x")
    synth = VoiceSynthesizer(tmp_path, lexicon=Lexicon(entries=[Entry("Elin", respelling="Eelin", status="approved")]))

    def seg(t):
        return VoiceoverSegment(segment_id="s", chapter_id="c", timeline_start_sec=0, duration_sec=0, script_text=t)

    plain = synth.synthesize(seg("Thank you, Elin."), sample)
    assert plain.name == f"s_{hashlib.md5(b'Thank you, Eelin.').hexdigest()[:8]}.wav"
    marked = synth.synthesize(seg("Thank you, *Elin*."), sample)
    assert marked != plain
    assert seen[-1] == "Thank you, *Eelin*."                 # lexicon applies inside emphasis
    assert synth.synthesize(seg("Thank you, [pause 1] Elin."), sample) not in (plain, marked)
