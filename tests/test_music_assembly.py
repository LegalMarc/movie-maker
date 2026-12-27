import numpy as np
import pytest
import soundfile as sf

from src.music import assembly
from src.music.cue_sheet import ArcPoint, Cue

SR = assembly.SR


def tone(sec, f=220.0, amp=0.3):
    t = np.arange(int(sec * SR)) / SR
    x = (amp * np.sin(2 * np.pi * f * t)).astype("float32")
    return np.stack([x, x], axis=1)


def mk(id_, start, dur, trans="crossfade_bars", bpm=120, ending="fade", hits=()):
    return Cue(id_, start, dur, "x", bpm, "C major", 4, 5, [ArcPoint(0, "verse", 5)], transition_in=trans, ending=ending, hits=list(hits))


def audio_for(cue, f):
    return tone(cue.lead_sec + cue.duration_sec + 4.0, f)


def test_exact_total_length_and_format(tmp_path):
    cues = [mk("a", 0, 20.0), mk("b", 20.0, 30.5), mk("c", 50.5, 25.25, ending="cadence")]
    items = [assembly.CueAudio(c, audio_for(c, 220 * (i + 1))) for i, c in enumerate(cues)]
    out = tmp_path / "s.wav"
    info = assembly.assemble(items, out)
    x, sr = sf.read(str(out), dtype="float32")
    assert sr == 48000 and x.ndim == 2 and x.shape[1] == 2
    assert x.shape[0] == round(75.75 * SR)
    assert sf.info(str(out)).subtype == "FLOAT"
    assert info.boundaries == [0, 20.0, 50.5]
    assert np.abs(x).max() <= 0.98 + 1e-6


def test_crossfade_is_equal_power_and_bar_long(tmp_path):
    a, b = mk("a", 0, 20.0), mk("b", 20.0, 20.0)
    xa, xb = tone(40, 220, 0.3), tone(40, 330, 0.3)
    out = tmp_path / "s.wav"
    assembly.assemble([assembly.CueAudio(a, xa), assembly.CueAudio(b, xb)], out)
    x, _ = sf.read(str(out), dtype="float32")
    lead = b.lead_sec
    assert lead == pytest.approx(2 * 2.0)
    # before the pre-roll only cue a, after the cue start only cue b
    pre = x[int((20 - lead - 1) * SR):int((20 - lead - 0.5) * SR), 0]
    post = x[int(21 * SR):int(22 * SR), 0]
    rms = lambda v: float(np.sqrt((v.astype("float64") ** 2).mean()))
    assert rms(pre) == pytest.approx(0.3 / np.sqrt(2), rel=0.05)
    assert rms(post) == pytest.approx(0.3 / np.sqrt(2), rel=0.05)
    mid = x[int((20 - lead / 2) * SR) - 2000:int((20 - lead / 2) * SR) + 2000, 0]
    assert rms(mid) > rms(pre) * 0.9  # equal power: no dip in the middle of the blend


def test_hit_transition_stops_then_impacts(tmp_path):
    a, b = mk("a", 0, 20.0, bpm=120), mk("b", 20.0, 20.0, trans="hit")
    out = tmp_path / "s.wav"
    info = assembly.assemble([assembly.CueAudio(a, tone(30)), assembly.CueAudio(b, tone(30, 330))], out)
    x, _ = sf.read(str(out), dtype="float32")
    gap = 0.5 * 60 / 120  # half a beat of silence before the hit
    sil = x[int((20 - gap + 0.06) * SR):int((20 - 0.02) * SR), 0]
    assert np.abs(sil).max() < 1e-4
    assert np.abs(x[int(20 * SR):int(20.15 * SR), 0]).max() > 0.2
    assert (20.0, "entry") in info.hit_times


def test_synth_hit_is_clean_and_deterministic():
    h1, h2 = assembly.synth_hit(), assembly.synth_hit()
    assert np.array_equal(h1, h2)
    assert abs(h1[0]) < 1e-3 and np.abs(h1).max() == pytest.approx(1.0)
    assert np.abs(h1[-2000:]).max() < 0.01


def test_trim_trailing_silence():
    body = tone(10)
    data = np.concatenate([body, np.zeros((8 * SR, 2), dtype="float32"), (1e-5 * np.ones((SR, 2))).astype("float32")])
    t = assembly.trim_trailing_silence(data)
    assert t.shape[0] == pytest.approx(10 * SR, abs=SR // 4)
    assert assembly.trim_trailing_silence(body).shape[0] == body.shape[0]


def test_end_align_lands_cadence_on_last_frame():
    music = tone(30)
    music[-SR:] *= np.linspace(1, 0.2, SR, dtype="float32")[:, None]  # distinct last second
    data = np.concatenate([music, np.zeros((8 * SR, 2), dtype="float32")])  # D20: 8 s of dead tail
    need = 25 * SR
    y, shift, stretch = assembly.end_align(data, need)
    assert y.shape[0] == need
    assert shift == pytest.approx(5.0, abs=0.3)
    # the final samples of the result are the music's real last samples, not silence
    assert np.abs(y[-int(0.25 * SR):]).max() > 0.02
    assert np.abs(y[-int(0.25 * SR):]).max() <= np.abs(music[-int(0.25 * SR) - int(0.3 * SR):]).max() + 1e-3


def test_end_align_stretches_slightly_short_music_and_rejects_very_short():
    data = np.concatenate([tone(24), np.zeros((8 * SR, 2), dtype="float32")])
    y, shift, stretch = assembly.end_align(data, 25 * SR)
    assert y.shape[0] == 25 * SR and stretch == pytest.approx(0.96, abs=0.01)
    with pytest.raises(ValueError):
        assembly.end_align(np.concatenate([tone(10), np.zeros((8 * SR, 2), dtype="float32")]), 25 * SR)


def test_retime_changes_length_not_pitch():
    x = tone(10, 440)
    y, f = assembly.retime_to_bpm(x, 96.0, 100.0)
    assert f == pytest.approx(100 / 96)
    assert y.shape[0] == pytest.approx(10 * SR / f, rel=0.01)
    spec = np.abs(np.fft.rfft(y[SR:3 * SR, 0]))
    assert np.argmax(spec) / 2.0 == pytest.approx(440, abs=8)
    same, f2 = assembly.retime_to_bpm(x, 100.0, 100.1)  # under 0.15 % is left alone
    assert f2 == 1.0 and same is x


def test_level_plan_orders_by_energy():
    assert assembly.target_level_db(10) > assembly.target_level_db(7) > assembly.target_level_db(4)


def test_final_cadence_cue_end_shift_reported(tmp_path):
    a = mk("a", 0, 20.0)
    b = mk("b", 20.0, 20.0, ending="cadence")
    need = int((b.lead_sec + b.duration_sec) * SR)
    xb = np.concatenate([tone(b.lead_sec + b.duration_sec + 2.5), np.zeros((6 * SR, 2), dtype="float32")])
    xb, shift, _ = assembly.end_align(xb, need)
    out = tmp_path / "s.wav"
    assembly.assemble([assembly.CueAudio(a, tone(30)), assembly.CueAudio(b, xb)], out)
    x, _ = sf.read(str(out), dtype="float32")
    assert x.shape[0] == 40 * SR and shift == pytest.approx(2.5, abs=0.3)
    assert np.abs(x[-int(0.1 * SR):-int(0.03 * SR)]).max() > 0.05  # music lasts to the last frames


def test_limiter_caps_peaks_without_scaling_the_quiet_parts():
    quiet = tone(2, 220, 0.1)
    loud = tone(1, 220, 2.0)
    x = np.concatenate([quiet, loud, quiet])
    y = assembly.limit_peaks(x)
    assert np.abs(y).max() <= 0.98
    assert np.abs(y[: 2 * SR]).max() == pytest.approx(np.abs(x[: 2 * SR]).max(), rel=0.02)  # quiet part untouched
    assert np.abs(y[-SR:]).max() == pytest.approx(0.1, rel=0.05)  # and recovers after the loud burst
