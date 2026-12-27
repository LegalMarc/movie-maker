"""Tests for the v5 narration scripts, chapter cards and TTS pronunciation map."""

import re
from pathlib import Path

import pytest

from src.core.models import MediaAsset, MediaType
from src.core.manifest import ProjectManifest
from src.voice.synthesizer import apply_pronunciations

MANIFEST = ProjectManifest.load(Path(__file__).resolve().parents[1] / "projects" / "sample_trip")
PRONUNCIATIONS = MANIFEST.pronunciations
CHAPTER_CARDS = {c.id: c.card for c in MANIFEST.chapters}
OPENING_CARD = MANIFEST.opening_card.model_dump()
END_CARD = MANIFEST.end_card.model_dump()

SRC = Path(__file__).resolve().parents[1] / "src"
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"]


@pytest.fixture(scope="module")
def clusters():
    # Scripts, titles and cards are project data from the manifest; no assets are needed.
    from src.geo.clusterer import GeoClusterer
    return GeoClusterer().cluster([], MANIFEST)


def _words(text):
    return len(text.split())


def test_nine_chapters(clusters):
    assert [c.cluster_id for c in clusters] == [f"cluster_{i}" for i in range(1, 10)]


def test_word_counts(clusters):
    for c in clusters:
        n = _words(c.script)
        limit = 70 if c.cluster_id == "cluster_1" else 62
        assert 40 <= n <= limit, f"{c.cluster_id}: {n} words"


def test_tts_friendly(clusters):
    for c in clusters:
        t = c.script
        assert not re.search(r"\d", t), f"{c.cluster_id} has digits"
        assert not re.search(r"[()\[\]]", t), f"{c.cluster_id} has brackets"
        assert "—" not in t and "–" not in t, f"{c.cluster_id} has a dash character"
        assert ";" not in t and ":" not in t


def test_no_cliches(clusters):
    banned = ["trip of a lifetime", "hidden gem", "breathtaking", "nestled", "boasts", "unforgettable", "paradise"]
    for c in clusters:
        low = c.script.lower()
        for b in banned:
            assert b not in low, f"{c.cluster_id}: {b}"


def test_no_ellen_in_src():
    offenders = [str(p) for p in SRC.rglob("*.py") if "Ellen" in p.read_text(encoding="utf-8")]
    assert offenders == []


def test_elin_named_in_story(clusters):
    assert any("Elin" in c.script for c in clusters)


def test_cards_complete(clusters):
    for i, c in enumerate(clusters):
        assert c.card_kicker == f"CHAPTER {ROMAN[i]}"
        assert c.card_title and c.card_subtitle
        assert " · " in c.card_subtitle
        assert c.cluster_id in CHAPTER_CARDS


def test_opening_and_end_cards():
    for card in (OPENING_CARD, END_CARD):
        assert card["kicker"] and card["title"] and card["subtitle"]
    assert OPENING_CARD["title"] == "Nine Harbours"
    assert "2025" in OPENING_CARD["subtitle"]
    assert "ELIN" in END_CARD["kicker"]


def test_pronunciation_substitution_applied():
    assert PRONUNCIATIONS["Elin"] != "Elin"
    out = apply_pronunciations("Thank you, Elin. Elin smiled.", PRONUNCIATIONS)
    assert "Elin" not in out and out.count(PRONUNCIATIONS["Elin"]) == 2


def test_pronunciation_leaves_unaffected_text_unchanged():
    text = "The lake kept its secrets. Elinskys are not affected."
    assert apply_pronunciations(text, PRONUNCIATIONS) == text


def test_cache_key_unchanged_for_unaffected_text(tmp_path, monkeypatch):
    """Segments without mapped words keep their original script-hash cache name."""
    import hashlib

    from src.core.models import VoiceoverSegment
    from src.voice.synthesizer import VoiceSynthesizer

    text = "Rain, hoods and cows."
    seg = VoiceoverSegment(segment_id="s", chapter_id="c", timeline_start_sec=0, duration_sec=0, script_text=text)
    synth = VoiceSynthesizer(tmp_path)
    expected = synth.cache_dir / f"s_{hashlib.md5(text.encode()).hexdigest()[:8]}.wav"
    expected.write_bytes(b"0" * 2000)
    monkeypatch.setattr(VoiceSynthesizer, "_get_audio_duration", staticmethod(lambda p: 1.0))
    assert synth.synthesize(seg) == expected


def test_f5_receives_respelled_text(tmp_path, monkeypatch):
    from src.core.models import VoiceoverSegment
    from src.voice.synthesizer import VoiceSynthesizer

    seen = {}

    def fake_f5(self, text, out, sample):
        seen["text"] = text
        out.write_bytes(b"0" * 2000)
        return True

    monkeypatch.setattr(VoiceSynthesizer, "_synthesize_f5_tts", fake_f5)
    monkeypatch.setattr(VoiceSynthesizer, "_get_audio_duration", staticmethod(lambda p: 1.0))
    sample = tmp_path / "sample.wav"
    sample.write_bytes(b"x")
    seg = VoiceoverSegment(segment_id="k", chapter_id="c", timeline_start_sec=0, duration_sec=0, script_text="Thank you, Elin.")
    VoiceSynthesizer(tmp_path, pronunciations=PRONUNCIATIONS).synthesize(seg, voice_sample_path=sample)
    assert "Elin" not in seen["text"]
    assert seg.script_text == "Thank you, Elin."
