"""Sample alignment and levels of the deterministic mix."""

import numpy as np
import pytest
import soundfile as sf

from src.audio.loudness import SAMPLE_RATE, integrated_lufs
from src.audio.mix import MixParams, render_mix, speech_regions

SR = SAMPLE_RATE


def _tone(sec, hz=300.0, amp=0.2, sr=SR):
    t = np.arange(int(sec * sr)) / sr
    x = amp * np.sin(2 * np.pi * hz * t)
    f = int(0.01 * sr)
    x[:f] *= np.linspace(0, 1, f)
    x[-f:] *= np.linspace(1, 0, f)
    return x.astype(np.float32)


def _noise(sec, amp=0.05, seed=0, sr=SR):
    return (np.random.default_rng(seed).standard_normal(int(sec * sr)) * amp).astype(np.float32)


def _env(x, win=48):  # 1 ms RMS envelope
    n = len(x) // win
    return np.sqrt((x[: n * win].reshape(n, win) ** 2).mean(axis=1))


def test_vo_lands_on_requested_sample(tmp_path):
    vo = tmp_path / "vo.wav"
    sf.write(vo, _tone(2.0), SR)
    out = render_mix(10.0, [(3.5, vo)], None, out_path=tmp_path / "m.wav")
    y, sr = sf.read(out, dtype="float32")
    assert sr == SR and len(y) == 10 * SR and y.shape[1] == 2
    e = _env(y.mean(axis=1))
    onset_ms = int(np.argmax(e > 0.25 * e.max()))
    assert abs(onset_ms - 3500) <= 12  # onset within 12 ms (10 ms fade-in + filter)
    assert e[:3400].max() < 1e-4  # silence before


def test_24k_vo_is_resampled_to_exact_length(tmp_path):
    vo = tmp_path / "vo24.wav"
    sf.write(vo, _tone(2.0, sr=24000), 24000)
    out = render_mix(6.0, [(1.0, vo)], None, out_path=tmp_path / "m.wav", params=MixParams(vo_prep=False))
    y, _ = sf.read(out, dtype="float32")
    e = _env(y.mean(axis=1))
    active = np.nonzero(e > 0.01)[0]
    assert abs((active[-1] - active[0]) - 2000) <= 15  # 2.0 s of audio kept its duration


def test_vo_normalized_to_the_vo_level(tmp_path):
    vo = tmp_path / "vo.wav"
    sf.write(vo, _noise(8.0, amp=0.01), SR)  # very quiet take
    out = render_mix(8.0, [(0.0, vo)], None, out_path=tmp_path / "m.wav")
    y, _ = sf.read(out, dtype="float64")
    assert integrated_lufs(y) == pytest.approx(MixParams().vo_lufs, abs=1.0)    # -19 LUFS: the master lifts the sum to -16


def test_music_is_ducked_under_vo(tmp_path):
    vo = tmp_path / "vo.wav"
    mu = tmp_path / "music.wav"
    sf.write(vo, _tone(4.0, hz=300, amp=0.2), SR)
    sf.write(mu, np.stack([_noise(30.0, 0.1, 1)] * 2, axis=1), SR)
    out = render_mix(30.0, [(10.0, vo)], mu, out_path=tmp_path / "m.wav")
    y, _ = sf.read(out, dtype="float64")
    m = y.mean(axis=1)
    # highpass above the 300 Hz tone to look at the music alone
    from scipy.signal import butter, sosfilt
    hp = sosfilt(butter(4, 2000, "highpass", fs=SR, output="sos"), m)
    rms = lambda a, b: np.sqrt(np.mean(hp[int(a * SR) : int(b * SR)] ** 2))
    ratio_db = 20 * np.log10(rms(11.0, 13.0) / rms(3.0, 8.0))
    assert ratio_db == pytest.approx(-14.0, abs=1.0)
    assert 20 * np.log10(rms(22.0, 28.0) / rms(3.0, 8.0)) == pytest.approx(0.0, abs=0.5)


def test_breathing_window_lifts_music_3db(tmp_path):
    mu = tmp_path / "music.wav"
    sf.write(mu, np.stack([_noise(30.0, 0.1, 2)] * 2, axis=1), SR)
    out = render_mix(30.0, [], mu, breathing=[(10.0, 17.0)], out_path=tmp_path / "m.wav")
    y, _ = sf.read(out, dtype="float64")
    m = y.mean(axis=1)
    rms = lambda a, b: np.sqrt(np.mean(m[int(a * SR) : int(b * SR)] ** 2))
    assert 20 * np.log10(rms(12.0, 15.0) / rms(2.0, 8.0)) == pytest.approx(3.0, abs=0.3)


def test_speech_clip_muted_under_vo_and_ambience_placed(tmp_path):
    vo = tmp_path / "vo.wav"
    clip = tmp_path / "clip.wav"
    amb = tmp_path / "amb.wav"
    sf.write(vo, _tone(3.0, 300), SR)
    sf.write(clip, np.stack([_noise(3.0, 0.1, 3)] * 2, axis=1), SR)
    sf.write(amb, np.stack([_noise(8.0, 0.02, 4)] * 2, axis=1), SR)
    out = render_mix(12.0, [(4.0, vo)], None, ambience=[(2.0, 8.0, amb)], clip_audio=[(4.0, clip, True)], out_path=tmp_path / "m.wav")
    y, _ = sf.read(out, dtype="float64")
    from scipy.signal import butter, sosfilt
    hp = sosfilt(butter(4, 2000, "highpass", fs=SR, output="sos"), y.mean(axis=1))
    rms = lambda a, b: np.sqrt(np.mean(hp[int(a * SR) : int(b * SR)] ** 2))
    assert rms(0.0, 1.5) < 1e-5            # before the ambience bed
    assert rms(2.2, 3.5) > 1e-4            # bed present
    assert rms(5.5, 6.5) < rms(2.2, 3.5) * 0.7  # bed ducked and speech clip muted under VO
    assert rms(10.5, 11.9) < 1e-5          # after the bed ends


def test_speech_regions_merge_short_gaps():
    a = np.zeros((SR, 2), np.float32); a[:SR // 2] = 0.1
    b = np.zeros((SR, 2), np.float32); b[:SR // 2] = 0.1
    regs = speech_regions([(0.0, a), (0.7, b)], hold_sec=0.5, total_sec=10)
    assert len(regs) == 1 and regs[0][0] == pytest.approx(0.0, abs=0.02) and regs[0][1] == pytest.approx(1.2, abs=0.02)


def test_vo_prep_keeps_true_peak_under_ceiling():
    import numpy as np
    from src.audio.mix import MixParams, prep_vo

    sr = 48000
    rng = np.random.default_rng(3)
    t = np.arange(8 * sr) / sr
    x = 0.05 * np.sin(2 * np.pi * 180 * t) * (np.sin(2 * np.pi * 2 * t) > -0.3) + 0.01 * rng.standard_normal(len(t))
    x[sr * 3] += 0.9   # a plosive-like transient
    y = prep_vo(np.stack([x, x], 1).astype(np.float32), MixParams())
    assert np.abs(y).max() <= 10 ** (MixParams().vo_peak_ceiling_db / 20) * 1.02


def test_featured_dialogue_plays_forward_and_dips_the_music(tmp_path):
    music = tmp_path / "music.wav"
    sf.write(music, _tone(12.0, hz=220.0, amp=0.2), SR)
    voice = tmp_path / "voice.wav"
    sf.write(voice, _noise(3.0, amp=0.02, seed=3), SR)
    out = render_mix(12.0, [], music, clip_audio=[(5.0, voice, False, 0.0, True)], out_path=tmp_path / "m.wav", dialogue=[(5.0, 8.0)])
    y, _ = sf.read(out, dtype="float32")
    mono = y.mean(axis=1)
    during = np.sqrt((mono[int(6.5 * SR):int(7.5 * SR)] ** 2).mean())
    before = np.sqrt((mono[int(1.0 * SR):int(2.0 * SR)] ** 2).mean())
    assert integrated_lufs(y[int(5.2 * SR):int(7.8 * SR)].astype("float64")) == pytest.approx(-19.0, abs=3.0)   # the voice is forward
    # the music itself dipped under it: its 220 Hz tone is far quieter during the window than before it
    spec = lambda a: np.abs(np.fft.rfft(a * np.hanning(len(a))))[int(220 * len(a) / SR)]
    assert spec(mono[int(6.0 * SR):int(7.0 * SR)]) < 0.5 * spec(mono[int(1.0 * SR):int(2.0 * SR)])


def _crest_db(x):
    x = x.mean(axis=1) if x.ndim == 2 else x
    return 20 * np.log10(np.abs(x).max() / np.sqrt((x ** 2).mean()))


def test_prep_vo_keeps_the_voices_crest_factor():
    from src.audio.mix import prep_vo
    rng = np.random.default_rng(1)
    n = SR * 12
    env = np.abs(np.sin(np.linspace(0, 30, n))) ** 2 * 0.2 + 0.01        # syllable-like swells
    x = (rng.standard_normal(n) * env).astype(np.float32)
    for k in range(40):                                                    # occasional plosive-like peaks, as speech has
        i = int(rng.integers(SR, n - SR))
        x[i:i + 60] += (rng.standard_normal(60) * 0.9).astype(np.float32)
    x = np.repeat(x[:, None], 2, axis=1)
    before = _crest_db(x)
    y = prep_vo(x, MixParams())
    assert before > 22.0 and _crest_db(y) >= 19.0                           # the old 3:1 / -3 dBFS chain fell to about 16 dB


# ------------------------------------------------------------------------------------------------
# sentence-end ticks (v7 film QA F1): a sentence wav stops on its noise floor, the pause after it is exact zeros
# ------------------------------------------------------------------------------------------------

SRC = 44100   # the sentence wavs of the voice cache are 44.1 kHz


def _sentence(sec, seed, step=0.005):
    """A voiced stretch whose last 52 ms is a 120 Hz hum cut at its crest, so the wav ends on a step of ``step`` (as the cached ones do)."""
    from scipy.signal import butter, sosfilt

    n = int(sec * SRC)
    t = np.arange(n) / SRC
    voiced = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate([140, 280, 420, 560, 700, 840], 1))
    x = 0.015 * np.abs(np.sin(np.pi * t / sec * 3)) ** 1.5 * voiced
    x += sosfilt(butter(2, 2500, "low", fs=SRC, output="sos"), np.random.default_rng(seed).standard_normal(n)) * 0.002
    hum_t = np.arange(int(6.25 / 120 * SRC)) / SRC
    x[-len(hum_t):] += step * np.sin(2 * np.pi * 120 * hum_t)
    return x.astype(np.float32)


def _narration_take(tmp_path, step=0.005):
    """Three sentences joined with 0.25 s of exact zeros, as ``synthesizer._synthesize_f5_tts`` does; returns (path, join times in the take)."""
    pause = np.zeros(int(0.25 * SRC), np.float32)
    parts, joins, n = [], [], 0
    for i, sec in enumerate((2.0, 1.5, 2.2)):
        s = _sentence(sec, i, step)
        parts += [s, pause]
        n += len(s)
        joins.append(n / SRC)
        n += len(pause)
    x = np.concatenate(parts)
    path = tmp_path / "take.wav"
    sf.write(path, np.stack([x, x], 1), SRC)
    return path, joins


def test_a_sentence_end_step_is_a_click_in_the_mix_and_the_declick_removes_it(tmp_path):
    from src.qa import audio as qa_audio

    take, joins = _narration_take(tmp_path)
    t = np.arange(12 * SR) / SR
    music = tmp_path / "music.wav"
    sf.write(music, (0.1 * np.sin(2 * np.pi * 220 * t) + 0.05 * np.sin(2 * np.pi * 330 * t)).astype(np.float32), SR)
    found = {}
    for label, fade in (("without", 0.0), ("with", 0.005)):
        out = render_mix(12.0, [(1.0, take)], music, out_path=tmp_path / f"{label}.wav", params=MixParams(vo_declick_sec=fade))
        y, _ = sf.read(out, dtype="float32")
        found[label] = qa_audio.detect_clicks(y)
    assert len(found["without"]) == 3                                   # one tick at each sentence end
    for click, join in zip(found["without"], joins):
        assert click.t == pytest.approx(1.0 + join, abs=0.003)
    assert found["with"] == []


def test_the_declick_is_on_by_default():
    assert MixParams().vo_declick_sec == pytest.approx(0.005)


def test_declick_fades_only_the_samples_beside_a_gap():
    from src.audio.mix import declick_joins

    rng = np.random.default_rng(0)
    x = np.zeros((SRC, 2), np.float32)
    x[:20000] = rng.uniform(0.1, 0.2, (20000, 2))          # a sentence ...
    x[30000:] = rng.uniform(0.1, 0.2, (SRC - 30000, 2))    # ... a pause of 10000 samples (227 ms) ... the next one
    y = declick_joins(x, SRC, 0.005)
    fade = int(round(0.005 * SRC))
    assert y.shape == x.shape and y.dtype == x.dtype
    assert y[0, 0] == x[0, 0]                               # the start of the take is left alone
    assert y[19999].max() == 0.0 and y[30000].max() == 0.0  # no step into or out of the zeros
    assert np.array_equal(y[:20000 - fade], x[:20000 - fade])       # nothing else is touched, the take's first sample included
    assert np.array_equal(y[30000 + fade:], x[30000 + fade:])
    assert np.array_equal(y[20000:30000], x[20000:30000])
    assert np.all(np.abs(y[20000 - fade:20000]) <= np.abs(x[20000 - fade:20000]) + 1e-9)
    assert np.all(np.diff(np.abs(y[20000 - fade:20000, 0] / x[20000 - fade:20000, 0])) <= 1e-9)   # monotone raised-cosine ramp down


def test_declick_leaves_short_gaps_and_gapless_audio_alone():
    from src.audio.mix import declick_joins

    x = np.full((SRC, 1), 0.1, np.float32)
    x[20000:20100] = 0.0                                    # 2 ms of zeros: a zero crossing region, not a pause
    assert np.array_equal(declick_joins(x, SRC, 0.005), x)
    assert np.array_equal(declick_joins(np.full((500,), 0.1, np.float32), SRC, 0.005), np.full((500,), 0.1, np.float32))
    assert declick_joins(np.zeros((0, 2), np.float32), SRC, 0.005).shape == (0, 2)
    assert np.array_equal(declick_joins(x, SRC, 0.0), x)    # off


def test_declick_keeps_length_placement_and_loudness(tmp_path):
    from src.audio.mix import load_48k_stereo, prep_vo

    take, _ = _narration_take(tmp_path)
    a, b = load_48k_stereo(take), load_48k_stereo(take, declick_sec=0.005)
    assert a.shape == b.shape
    first = lambda x: int(np.nonzero(np.abs(x).max(axis=1) > 1e-6)[0][0])
    last = lambda x: int(np.nonzero(np.abs(x).max(axis=1) > 1e-6)[0][-1])
    assert first(a) == first(b) and abs(last(a) - last(b)) <= int(0.005 * SR)      # the fade eats at most its own length
    la, lb = integrated_lufs(prep_vo(a, MixParams()).astype("float64")), integrated_lufs(prep_vo(b, MixParams()).astype("float64"))
    assert abs(la - lb) < 0.1
    # the mix places the take on the same sample either way
    out = [render_mix(8.0, [(1.0, take)], None, out_path=tmp_path / f"p{f}.wav", params=MixParams(vo_declick_sec=f)) for f in (0.0, 0.005)]
    ya, yb = (sf.read(o, dtype="float32")[0] for o in out)
    assert ya.shape == yb.shape and first(ya) == first(yb)
