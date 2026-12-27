"""Film QA, sound checks: clicks, dialogue over narration, loudness by section, narration against the bed."""

import re
import subprocess

import numpy as np
import pytest
import soundfile as sf

from qa_fixtures import FFMPEG, SR, mk_tl, music, scaled
from src.qa import audio as qa_audio
from src.qa.results import Status
from src.qa.timeline import Narration


# ======================================================================== clicks (4)

def test_clean_music_has_no_clicks():
    assert qa_audio.detect_clicks(music(20)) == []


@pytest.mark.parametrize("amp", [0.05, 0.3])
def test_a_single_sample_click_in_clean_music_is_caught(amp):
    x = music(20)
    x[10 * SR + 123, :] += amp
    found = qa_audio.detect_clicks(x)
    assert len(found) == 1 and abs(found[0].t - (10 * SR + 123) / SR) < 0.002
    res = qa_audio.check_clicks(found, 20.0)
    assert res.status in (Status.WARN, Status.FAIL)
    assert res.timestamps and abs(res.timestamps[0] - 10.0) < 0.01


def test_a_large_click_fails_a_small_one_warns():
    x = music(20)
    x[5 * SR, :] += 0.4
    x[15 * SR, :] += 0.02
    big, small = qa_audio.detect_clicks(x)
    assert big.severe and not small.severe
    assert qa_audio.check_clicks([big, small], 20.0).status is Status.FAIL
    assert qa_audio.check_clicks([small], 20.0).status is Status.WARN
    assert qa_audio.check_clicks([], 20.0).status is Status.PASS


def test_a_phase_jump_where_two_takes_are_joined_is_caught():
    a, b = music(20, seed=1), music(20, seed=2)
    j = 8 * SR + 77
    x = np.concatenate([a[:j], b[j:]])   # an unfaded edit between two different signals
    found = qa_audio.detect_clicks(x)
    assert any(abs(c.t - j / SR) < 0.003 for c in found)


def test_a_click_in_one_channel_only_is_caught():
    x = music(20)
    x[7 * SR, 1] += 0.3
    assert len(qa_audio.detect_clicks(x)) == 1


def test_a_broadband_onset_is_not_a_click():
    """A drum hit or note onset: noise that decays over 100 ms is loud in the mid band too and lasts longer than 5 ms."""
    rng = np.random.default_rng(3)
    x = music(20)
    n = int(0.1 * SR)
    hit = rng.standard_normal(n) * np.exp(-np.arange(n) / (0.025 * SR)) * 0.3
    x[6 * SR:6 * SR + n, 0] += hit
    x[6 * SR:6 * SR + n, 1] += hit
    assert qa_audio.detect_clicks(x) == []


def test_digital_silence_with_a_noise_floor_is_not_flagged():
    x = np.zeros((10 * SR, 2), dtype=np.float32)
    x[3 * SR:3 * SR + 100] = 1e-5
    assert qa_audio.detect_clicks(x) == []


def test_a_click_is_located_against_the_timeline():
    tl = mk_tl(narration=[Narration("ch1", 2, 3.0, 9.99, "They were overruled.")])
    x = music(20)
    x[int(9.99 * SR), :] += 0.3
    res = qa_audio.check_clicks(qa_audio.detect_clicks(x), 20.0, tl=tl)
    assert "end of narration ch1 sentence 2" in res.detail


def test_clicks_are_found_across_block_boundaries():
    x = music(70)
    t = int(30.0 * SR)   # exactly where the 30 s processing blocks meet
    x[t, :] += 0.3
    x[t + 5, :] += 0.0
    found = qa_audio.detect_clicks(x)
    assert len(found) == 1 and abs(found[0].t - 30.0) < 0.002


# ================================================================ dialogue over narration (5)

def test_dialogue_over_narration_fails_past_a_quarter_second():
    narr = [Narration("ch1", 0, 10.0, 14.0, "one"), Narration("ch1", 1, 14.5, 20.0, "two")]
    tl = mk_tl(narration=narr, dialogue=[(13.0, 17.0, "clip_d")])
    res = qa_audio.check_dialogue_overlap(tl)
    assert res.status is Status.FAIL and "clip_d" in res.detail and res.timestamps == [13.0]
    assert qa_audio.narration_dialogue_overlap(narr, tl.dialogue)[0][1] == pytest.approx(1.0 + 2.5)


def test_overlap_thresholds_and_a_gap_between_sentences():
    narr = [Narration("ch1", 0, 10.0, 14.0, "one")]
    status = lambda a, b=20.0: qa_audio.check_dialogue_overlap(mk_tl(narration=narr, dialogue=[(a, b, "d")])).status
    assert status(13.9) is Status.WARN     # 0.1 s
    assert status(13.7) is Status.FAIL     # 0.3 s
    assert status(14.0) is Status.PASS     # touching
    assert status(2.0, 9.0) is Status.PASS # long before
    gap = [Narration("ch1", 0, 10.0, 12.0, "a"), Narration("ch1", 1, 15.0, 18.0, "b")]
    assert qa_audio.check_dialogue_overlap(mk_tl(narration=gap, dialogue=[(12.0, 15.0, "d")])).status is Status.PASS


# ========================================================================== loudness (6)

def test_integrated_loudness_agrees_with_ffmpeg_ebur128(tmp_path):
    x = np.concatenate([scaled(music(20, 1), -14), scaled(music(20, 2), -24)])
    wav = tmp_path / "a.wav"
    sf.write(str(wav), x, SR, subtype="FLOAT")
    r = subprocess.run([FFMPEG, "-nostats", "-nostdin", "-i", str(wav), "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True)
    ref = float(re.search(r"I:\s+(-?[\d.]+)\s+LUFS", r.stderr[r.stderr.rfind("Summary:"):]).group(1))
    assert qa_audio.LoudnessSeries.of(x).integrated() == pytest.approx(ref, abs=0.3)


def sections(*spans):
    return [{"id": i, "kind": k, "start_sec": a, "duration_sec": b - a} for i, k, a, b in spans]


def test_a_section_far_from_the_programme_is_flagged():
    x = np.concatenate([scaled(music(30, 1), -16), scaled(music(30, 2), -28), scaled(music(30, 3), -16)])
    ls = qa_audio.LoudnessSeries.of(x)
    tl = mk_tl(sections=sections(("cold_open", "cold_open", 0, 30), ("cluster_1", "chapter", 30, 60), ("cluster_2", "chapter", 60, 90)))
    res = qa_audio.check_section_loudness(tl, ls)
    assert res.status in (Status.WARN, Status.FAIL) and "cluster_1" in res.detail and res.timestamps == [30.0]
    even = qa_audio.check_section_loudness(mk_tl(sections=sections(("a", "chapter", 0, 30), ("b", "chapter", 60, 90))), ls)
    assert even.status is Status.PASS


def test_the_end_card_fade_is_not_counted_against_the_end_section():
    body = scaled(music(36, 1), -16)
    fade = scaled(music(6, 2), -16) * (np.linspace(1, 0, 6 * SR)[:, None].astype(np.float32) ** 2)
    ls = qa_audio.LoudnessSeries.of(np.concatenate([body, fade]))
    tl = mk_tl(sections=sections(("a", "chapter", 0, 30), ("end", "end", 36, 42)))
    assert qa_audio.check_section_loudness(tl, ls).status is Status.PASS


def narration_signal(levels_db, sentence=3.0, gap=1.0, lead=8.0, total=40.0):
    """A music bed everywhere and a 1 kHz tone 'speech' inside each sentence at the given level against the bed's RMS
    (None makes the sentence silent)."""
    x = scaled(music(total, 4), -20.0)
    bed_rms = float(np.sqrt((x.astype(np.float64) ** 2).mean()))
    sents, t = [], lead
    for i, lvl in enumerate(levels_db):
        a, b = t, t + sentence
        sents.append(Narration("ch1", i, a, b, f"s{i}"))
        sl = slice(int(a * SR), int(b * SR))
        if lvl is None:
            x[sl] = 0
        else:
            tt = np.arange(sl.stop - sl.start) / SR
            tone = (bed_rms * 10 ** (lvl / 20) * np.sqrt(2) * np.sin(2 * np.pi * 1000 * tt)).astype(np.float32)
            x[sl] += tone[:, None]
        t = b + gap
    return x, sents


def test_narration_level_against_the_bed():
    x, sents = narration_signal([8.0, -20.0, None])
    ls = qa_audio.LoudnessSeries.of(x)
    tl = mk_tl(narration=sents, chapters={"ch1": (0.0, 40.0)})
    res = qa_audio.check_narration_level(tl, ls)
    assert res.status is Status.FAIL
    assert "sentence 2" in res.detail and "no sound" in res.detail
    assert "sentence 1" in res.detail and "against the music bed" in res.detail
    assert "sentence 0" not in res.detail
    ok = qa_audio.check_narration_level(mk_tl(narration=sents[:1], chapters={"ch1": (0.0, 40.0)}), ls)
    assert ok.status is Status.PASS and ok.data["sentences"][0]["above_bed"] > 5


def test_narration_without_a_music_only_stretch_is_skipped_not_failed():
    x, sents = narration_signal([8.0], lead=1.0, total=6.0)
    ls = qa_audio.LoudnessSeries.of(x)
    res = qa_audio.check_narration_level(mk_tl(narration=sents, chapters={"ch1": (0.0, 6.0)}), ls)
    assert res.status is Status.PASS and "no music-only stretch" in res.detail
