"""D36: textural density metric, arrangement planning and layer splicing."""
import numpy as np
import pytest

from src.music import assembly, critic
from src.music.cue_sheet import ArcPoint, Cue, build_cue_sheet

SR = 22050


def sustained(sec, amp=0.1):
    t = np.arange(int(sec * SR)) / SR
    return sum(amp / (k + 1) * np.sin(2 * np.pi * 220 * (k + 1) * t) for k in range(3)).astype("float32")


def drums(sec, bpm=120, amp=0.4, seed=0):
    rng = np.random.default_rng(seed)
    n = int(sec * SR)
    x = np.zeros(n, dtype="float32")
    beat = 60.0 / bpm
    for k in range(int(sec / beat * 2)):
        i = int(k * beat / 2 * SR)
        m = min(n - i, int(0.05 * SR))
        if m > 0:
            x[i:i + m] += (amp * rng.standard_normal(m) * np.exp(-np.arange(m) / (0.01 * SR))).astype("float32")
    return x


def test_hpss_separates_pulses_from_tones():
    from scipy.signal import stft

    x = sustained(6) + drums(6)
    _, _, Z = stft(x, fs=SR, nperseg=1024, noverlap=512, boundary=None, padded=False)
    mh, mp = critic.hpss_masks(np.abs(Z))
    live = np.abs(Z) > 1e-3
    assert np.allclose((mh + mp)[live], 1.0, atol=1e-3)
    assert mp.mean() > critic.hpss_masks(np.abs(stft(sustained(6), fs=SR, nperseg=1024, noverlap=512, boundary=None, padded=False)[2]))[1].mean()


def test_density_rises_when_drums_and_bandwidth_enter():
    sparse = sustained(10)
    dense = sustained(10) + drums(10, amp=0.5)
    x = np.concatenate([sparse, dense, sparse])
    ft = critic.density_features(x)
    t, d = ft["t"], ft["density"]
    mid = d[(t > 12) & (t < 18)].mean()
    edge = np.r_[d[(t > 1) & (t < 8)], d[(t > 23) & (t < 29)]].mean()
    assert mid > edge + 0.3
    assert ft["perc"][(t > 12) & (t < 18)].mean() > ft["perc"][(t > 1) & (t < 8)].mean()


def test_density_corr_is_high_for_matching_texture_and_low_for_flat():
    cue = Cue("t", 0, 30, "x", 120, "A minor", 4, 5,
              [ArcPoint(0, "verse", 3), ArcPoint(10, "build", 8), ArcPoint(20, "chorus", 9)], transition_in="hit")
    build = np.concatenate([sustained(10), sustained(10) + drums(10, amp=0.15), sustained(10) + drums(10, amp=0.6)])
    flat = sustained(30)
    good = critic.density_report(build, cue)
    bad = critic.density_report(flat + 0.0, cue)
    assert good["corr"] > 0.6 and good["contrast"] > 0.2
    assert good["corr"] > bad["corr"] + 0.2


def test_dense_texture_scores_higher_in_the_critic_even_at_equal_loudness():
    cue = Cue("t", 0, 30, "x", 120, "A minor", 4, 5,
              [ArcPoint(0, "verse", 3), ArcPoint(10, "build", 8), ArcPoint(20, "chorus", 9)], transition_in="hit")
    sr = 48000
    def up(x):
        return np.repeat(x, 2)[: int(len(x) * 2.176)] if False else np.interp(np.linspace(0, len(x) - 1, int(len(x) * sr / SR)), np.arange(len(x)), x).astype("float32")
    build = np.concatenate([sustained(10), sustained(10) + drums(10, amp=0.15), sustained(10) + drums(10, amp=0.6)])
    build = build / np.sqrt((build ** 2).mean()) * 0.1
    flat = sustained(30)
    flat = flat / np.sqrt((flat ** 2).mean()) * 0.1
    a = critic.analyze_signal(up(build), sr, cue)
    b = critic.analyze_signal(up(flat), sr, cue)
    assert a.terms["density"] > b.terms["density"] + 0.3
    assert a.metrics["density_corr"] > 0.5


def test_montage_cue_rejects_a_one_second_dropout_but_a_chapter_does_not():
    arc = [ArcPoint(0, "chorus", 9)]
    mont = Cue("c", 0, 20, "x", 120, "A minor", 4, 9, arc, transition_in="hit", kinds=["cold_open"])
    chap = Cue("c", 0, 20, "x", 120, "A minor", 4, 9, arc, transition_in="hit", kinds=["chapter"])
    x = sustained(24, 0.2) + drums(24, amp=0.5)
    x[int(10 * SR):int(11.2 * SR)] *= 0.01
    sr = SR
    assert "dropout" in (critic.analyze_signal(x, sr, mont).rejected or "")
    assert critic.analyze_signal(x, sr, chap).rejected is None


def _cue(levels, bar=2.0):
    n = len(levels)
    return Cue("t", 0, n * bar, "x", 120, "A minor", 4, 5, [ArcPoint(0, "verse", 5)], transition_in="hit", bar_levels=list(levels),
               layers={"sparse": "S", "mid": "M", "full": "F", "peak": "P"})


def test_tier_regions_are_bar_quantised_and_at_least_two_bars():
    c = _cue([2, 2, 2, 2, 5, 5, 5, 9, 9, 9, 2, 2])
    regions = c.tier_regions()
    assert [r[2] for r in regions] == ["sparse", "mid", "full", "sparse"]
    for a, b, _ in regions:
        assert (b - a) >= 2 * c.bar_sec - 1e-6 or b == c.duration_sec
        assert abs(a / c.bar_sec - round(a / c.bar_sec)) < 1e-6
    base, passes = c.arrangement()
    assert base == "sparse" and [p[0] for p in passes] == ["mid", "full"]
    # the mid pass covers mid and full regions, the full pass only the peak
    assert passes[0][1:] == (regions[1][0], regions[2][1]) and passes[1][1:] == (regions[2][0], regions[2][1])


def test_single_bar_blips_are_folded_away():
    c = _cue([2, 2, 2, 2, 9, 2, 2, 2, 2, 2])
    assert len(c.tier_regions()) == 1


def test_explicit_edges_give_four_tiers():
    c = _cue([6.5, 6.5, 6.5, 7.7, 7.7, 7.7, 8.8, 8.8, 8.8, 10, 10, 10, 2, 2, 2])
    c.tier_edges = [7.2, 8.3, 9.4]
    assert [r[2] for r in c.tier_regions()] == ["sparse", "mid", "full", "peak", "sparse"]


def test_layer_caption_falls_back_to_derived_text():
    c = Cue("t", 0, 20, "violins, guitar, drums, extra, more", 100, "C major", 4, 5, [ArcPoint(0, "verse", 5)], transition_in="hit")
    assert "sparse" in c.layer_caption("sparse") and "violins" in c.layer_caption("sparse")
    assert "extra" in c.layer_caption("full") and "extra" not in c.layer_caption("sparse")


def test_chapter_gets_a_two_step_build_and_reprise_a_three_step_climb():
    pal = {"sections": {
        "chapter": {"caption": "c", "bpm": 100, "key": "G major", "energy": 5, "peak": 8},
        "reprise": {"group": "f", "caption": "r", "bpm": 100, "key": "A major", "energy": 6.5, "peak": 10, "tier_edges": [7.5, 9.0]},
        "end": {"group": "f", "energy": 5}}}
    secs = [{"id": "a", "kind": "chapter", "start_sec": 0, "duration_sec": 40, "map": [[0, 3]], "montage": [[3, 31]],
             "narration": [[3.5, 14], [19.5, 30]], "breathing": [[14, 19.5]]},
            {"id": "reprise", "kind": "reprise", "start_sec": 40, "duration_sec": 18, "montage": [[40, 58]]},
            {"id": "end", "kind": "end", "start_sec": 58, "duration_sec": 7}]
    ch, fin = build_cue_sheet(secs, pal)
    assert [t for _, _, t in ch.tier_regions()][:3] == ["sparse", "mid", "full"]
    assert [t for _, _, t in fin.tier_regions()][:3] == ["sparse", "mid", "full"]
    assert fin.kinds == ["reprise", "end"] and ch.kinds == ["chapter"]


def test_splice_layers_takes_regions_from_their_tiers_and_joins_on_bar_lines():
    sr = assembly.SR
    n = 30 * sr
    layers = {"sparse": np.full((n, 2), 0.1, dtype="float32"), "mid": np.full((n, 2), 0.3, dtype="float32"), "full": np.full((n, 2), 0.6, dtype="float32")}
    regions = [(0.0, 8.0, "sparse"), (8.0, 16.0, "mid"), (16.0, 22.0, "full"), (22.0, 28.0, "sparse")]
    y = assembly.splice_layers(layers, regions, lead_sec=0.0, bar_sec=2.0, xf_bars=0.5)
    at = lambda s: float(y[int(s * sr), 0])
    assert at(4) == pytest.approx(0.1) and at(12) == pytest.approx(0.3) and at(19) == pytest.approx(0.6) and at(25) == pytest.approx(0.1)
    # rising join: new layer fully present on the downbeat, fading in over the half bar before it
    assert at(8.0 - 0.9) < 0.2 + 0.05 and at(8.0 + 0.01) == pytest.approx(0.3, abs=0.02)
    # falling join: dense layer rings through the downbeat and is gone half a bar later
    assert at(22.0 + 0.01) == pytest.approx(0.6, abs=0.05) and at(22.0 + 1.01) == pytest.approx(0.1, abs=0.02)
    assert y.shape == (n, 2)


def test_splice_respects_lead_sec_and_equal_power():
    sr = assembly.SR
    n = 20 * sr
    layers = {"sparse": np.ones((n, 2), dtype="float32"), "mid": np.ones((n, 2), dtype="float32")}
    y = assembly.splice_layers(layers, [(0.0, 6.0, "sparse"), (6.0, 14.0, "mid")], lead_sec=4.0, bar_sec=2.0)
    # boundary at 4 + 6 = 10 s; equal power of identical signals in the join gives sin+cos, between 1 and sqrt(2)
    seg = y[int(9.0 * sr):int(10.0 * sr), 0]
    assert seg.min() >= 0.99 and seg.max() <= 1.42


def test_level_layers_makes_dense_tiers_louder_than_sparse():
    sr = assembly.SR
    rng = np.random.default_rng(1)
    base = (0.3 * rng.standard_normal((20 * sr, 2))).astype("float32")  # all layers arrive peak-normalised alike
    layers = {"sparse": base, "mid": base * 1.0, "full": base * 1.0}
    out = assembly.level_layers(layers, lead_sec=2.0, dur_sec=16.0)
    rms = lambda x: 20 * np.log10(np.sqrt(np.mean(x[2 * sr:18 * sr].astype("float64") ** 2)))
    assert rms(out["full"]) - rms(out["sparse"]) == pytest.approx(7.0, abs=0.2)
    assert rms(out["mid"]) - rms(out["sparse"]) == pytest.approx(3.5, abs=0.2)
    custom = assembly.level_layers(layers, 2.0, 16.0, {"sparse": -3.0})
    assert rms(custom["full"]) - rms(custom["sparse"]) == pytest.approx(3.0, abs=0.2)
