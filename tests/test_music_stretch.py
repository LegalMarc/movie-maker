"""P9: a re-plan that moves one cue must regenerate only that cue (hash isolation), and a cue that moved
by up to 3 percent reuses its cached render time-stretched instead of calling ACE (fake generator that
counts calls; no model needed).

ACE jobs depend on the music and on the generation length, which is whole bars (2.4 s at 100 bpm, plus
slack), so a plan that moves a cue by less than a bar usually needs no job at all: the cached layers are
spliced again. The stretch tests therefore pick lengths on either side of a generation-length step
(chapter b: 28.5 s asks for 40.8 s of audio, 28.9 s asks for 43.2 s)."""
import copy
import json
import random
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.music import ace_generator as ag
from src.music import stretch as st
from src.music.cue_sheet import build_cue_sheet
from tests.test_music_compose import PALETTE, SR, FakePool, fake  # noqa: F401  (fake is a fixture)

B0, B1 = 28.5, 28.9  # chapter b lengths either side of a generation-length step (+1.4 percent)
A0, A1 = 28.5, 28.9  # the same for chapter a, whose cue also holds the title card (hits)


def sections(d_a=30.0, d_b=30.0):
    """The compose-test film with chapters a and b of the given lengths; everything after a chapter moves with it."""
    def ch(i, s, d):
        return {"id": i, "kind": "chapter", "start_sec": s, "duration_sec": d, "map": [[s, s + 3]], "montage": [[s + 3, s + d - 6]],
                "narration": [[s + 3.5, s + 12]], "breathing": [[s + 12, s + 17]]}
    return [
        {"id": "cold_open", "kind": "cold_open", "start_sec": 0, "duration_sec": 20, "montage": [[0, 20]]},
        {"id": "title", "kind": "title", "start_sec": 20, "duration_sec": 5},
        ch("a", 25, d_a), ch("b", 25 + d_a, d_b),
        {"id": "end", "kind": "end", "start_sec": 25 + d_a + d_b, "duration_sec": 15},
    ]


def compose(tmp_path, secs, **kw):
    cues = build_cue_sheet(secs, PALETTE)
    kw.setdefault("n_candidates", 2)
    return cues, ag.compose_score_from_cue_sheet(cues, tmp_path / "score.wav", workspace_root=tmp_path, max_extra_rounds=0, **kw)


def calls_by_cue(calls):
    out = {}
    for j in calls:
        cid = j["id"].split("_s")[0]
        out[cid] = out.get(cid, 0) + 1
    return out


def cue(secs, cid, palette=PALETTE):
    return next(c for c in build_cue_sheet(secs, palette) if c.id == cid)


# ---------------------------------------------------------------------------------------------
# part 1: only the edited cue regenerates
# ---------------------------------------------------------------------------------------------


def test_only_the_edited_cue_regenerates(tmp_path, fake):
    cues, _ = compose(tmp_path, sections(30.0, 30.0), allow_stretch=False, cfg=ag.GenConfig(arrange=False))
    assert [c.id for c in cues] == ["cold_open", "title+a", "b", "end"] and len(FakePool.calls) == 2 * 4
    FakePool.calls.clear()
    # chapter b is 3 s longer: the end cue starts 3 s later and nothing else changes
    compose(tmp_path, sections(30.0, 33.0), allow_stretch=False, cfg=ag.GenConfig(arrange=False))
    assert calls_by_cue(FakePool.calls) == {"b": 2}
    # and an edit in the middle does not touch the cues before or after it
    FakePool.calls.clear()
    compose(tmp_path, sections(33.0, 33.0), allow_stretch=False, cfg=ag.GenConfig(arrange=False))
    assert calls_by_cue(FakePool.calls) == {"title+a": 2}


def test_only_the_edited_cue_regenerates_arranged(tmp_path, fake):
    compose(tmp_path, sections(30.0, B0), allow_stretch=False)
    FakePool.calls.clear()
    compose(tmp_path, sections(30.0, 32.0), allow_stretch=False)
    assert set(calls_by_cue(FakePool.calls)) == {"b"}


def test_a_move_inside_one_generation_step_needs_no_ace_job(tmp_path, fake):
    """30.0 and 30.9 ask for the same 43.2 s of audio: the layers are cached, only the splice is redone."""
    compose(tmp_path, sections(30.0, 30.0), allow_stretch=False)
    FakePool.calls.clear()
    _, res = compose(tmp_path, sections(30.0, 30.9), allow_stretch=False)
    assert FakePool.calls == [] and res.stretched == []


def test_candidate_paths_of_other_cues_ignore_the_edit(tmp_path):
    """Cache paths are the hash of everything that decides a render. Moving one chapter by any amount,
    which shifts every later cue in absolute time, changes only the paths of the cue that holds it."""
    cfg = ag.GenConfig()
    paths = lambda secs: {c.id: [ag._candidate_path(c, s, tmp_path, cfg) for s in (1, 2)] for c in build_cue_sheet(secs, PALETTE)}
    base = paths(sections(30.0, 30.0))
    rnd = random.Random(3)
    for _ in range(80):
        d = round(rnd.uniform(24.0, 38.0), rnd.choice([1, 2, 3, 6]))
        assert {k for k, v in paths(sections(30.0, d)).items() if v != base[k]} <= {"b"}
        assert {k for k, v in paths(sections(d, 30.0)).items() if v != base[k]} <= {"title+a"}


def test_a_cue_exactly_half_a_bar_long_is_not_flipped_by_float_noise():
    """30.0 s at 100 bpm is 12.5 bars. Chapter b moved 6.152634 s later by an earlier edit has a duration of
    30.000000000000004 in absolute film floats, which rounded to 13 bars while the unmoved one rounded to 12:
    a different arc, tier regions and cache path for a cue nobody edited. Cue times are now relative and rounded."""
    cfg = ag.GenConfig()
    plain = cue(sections(30.0, 30.0), "b")
    moved = cue(sections(36.152634, 30.0), "b")
    assert moved.start_sec != plain.start_sec
    assert (moved.duration_sec, moved.bars, moved.bar_levels, moved.arc, moved.tier_regions()) == (plain.duration_sec, plain.bars, plain.bar_levels, plain.arc, plain.tier_regions())
    assert ag._candidate_path(moved, 1, Path("/x"), cfg) == ag._candidate_path(plain, 1, Path("/x"), cfg)


# ---------------------------------------------------------------------------------------------
# part 2: stretch instead of regenerate
# ---------------------------------------------------------------------------------------------


def test_small_change_reuses_the_cached_render_stretched(tmp_path, fake):
    cues1, res1 = compose(tmp_path, sections(30.0, B0))
    FakePool.calls.clear()
    assert cue(sections(30.0, B1), "b").generation_duration() > cue(sections(30.0, B0), "b").generation_duration()  # ACE would have to run
    cues2, res2 = compose(tmp_path, sections(30.0, B1))
    assert FakePool.calls == []  # ACE is never called
    assert [c["id"] for c in res2.stretched] == ["b"]
    b1 = next(c for c in res1.cues if c.id == "b")
    b2 = next(c for c in res2.cues if c.id == "b")
    ratio = B1 / B0
    assert b1.stretch_ratio == 1.0 and b2.stretch_ratio == pytest.approx(ratio, rel=1e-5)
    # bpm, beat period and bar length scale by the same ratio
    assert b2.bpm_base == 100 and b2.bpm_requested == pytest.approx(100 / ratio, rel=1e-5)
    assert b2.bar_sec == pytest.approx(b1.bar_sec * ratio, rel=1e-3)
    assert b2.beat_period_sec == pytest.approx(b1.beat_period_sec * ratio, rel=1e-3)
    assert b2.stretch_source_duration_sec == B0 and b2.stretch_method
    # everything else is untouched
    assert all(c.stretch_ratio == 1.0 for c in res2.cues if c.id != "b")
    # the plan's timeline is what the score follows
    assert res2.total_sec == pytest.approx(cues2[-1].end_sec)
    assert res2.boundaries == [c.start_sec for c in cues2]
    x, sr = sf.read(str(res2.path), dtype="float32")
    assert x.shape[0] == int(round(cues2[-1].end_sec * SR))
    # the report that goes into render.json
    d = json.loads((tmp_path / "score.score.json").read_text())
    assert d["stretched"] == [{"id": "b", "ratio": pytest.approx(ratio, rel=1e-4), "bpm_base": 100, "bpm": pytest.approx(100 / ratio, rel=1e-3),
                               "source_duration_sec": B0, "duration_sec": pytest.approx(B1), "method": b2.stretch_method}]


def test_stretched_audio_has_the_scaled_tempo(tmp_path, fake):
    """The fake generator renders a click every beat at 100 bpm. After the stretch the clicks sit 60 / (100 / ratio) apart."""
    _, res1 = compose(tmp_path, sections(30.0, B0))
    _, res2 = compose(tmp_path, sections(30.0, B1))
    wav = Path(next(c for c in res2.cues if c.id == "b").wav)
    x, _ = sf.read(str(wav), dtype="float32")
    clicks = _click_times(x[: int(20 * SR)], thr=0.3)
    assert len(clicks) > 8
    ratio = B1 / B0
    assert np.median(np.diff(clicks)) == pytest.approx(0.6 * ratio, rel=4e-3)
    src = Path(next(c for c in res1.cues if c.id == "b").wav)
    y, _ = sf.read(str(src), dtype="float32")
    assert np.median(np.diff(_click_times(y[: int(20 * SR)], thr=0.3))) == pytest.approx(0.6, rel=2e-3)
    assert x.shape[0] == pytest.approx(y.shape[0] * ratio, abs=2)


def test_stretched_cue_scales_bar_grid_arc_and_hits():
    src = cue(sections(A0, 30.0), "title+a")
    new = cue(sections(A1, 30.0), "title+a")
    r = new.duration_sec / src.duration_sec
    assert new.hits_raw == [0.0, 5.0] and src.hits_raw == [0.0, 5.0]
    eff = st.stretch_cue(src, new, r)
    assert eff.bpm == pytest.approx(100 / r) and eff.base_bpm == 100 and eff.stretch_ratio == r
    assert eff.bar_sec == pytest.approx(src.bar_sec * r) and eff.lead_sec == pytest.approx(src.lead_sec * r)
    assert [p.tag for p in eff.arc] == [p.tag for p in src.arc]
    assert [p.rel_time_sec for p in eff.arc] == [pytest.approx(p.rel_time_sec * r, abs=2e-3) for p in src.arc]
    assert eff.bar_levels == src.bar_levels and eff.bars == src.bars
    assert [(t, tier) for _, t, tier in eff.tier_regions()[:-1]] == [(pytest.approx(t * r, abs=5e-3), tier) for _, t, tier in src.tier_regions()[:-1]]
    assert eff.duration_sec == new.duration_sec and eff.start_sec == new.start_sec
    # the card hit sits on the stretched bar grid, nearest the planned card time (5.0 s)
    assert eff.hits[0] == 0.0 and abs(eff.hits[1] / eff.bar_sec - round(eff.hits[1] / eff.bar_sec)) < 2e-3 and abs(eff.hits[1] - 5.0) <= eff.bar_sec / 2
    assert eff.stretch_ratio != 1.0 and src.stretch_ratio == 1.0 and src.base_bpm is None  # the source is not modified


def test_hit_times_of_a_stretched_cue_follow_its_grid(tmp_path, fake):
    compose(tmp_path, sections(A0, 30.0))
    FakePool.calls.clear()
    cues2, res2 = compose(tmp_path, sections(A1, 30.0))
    assert FakePool.calls == [] and [c["id"] for c in res2.stretched] == ["title+a"]
    c = next(c for c in cues2 if c.id == "title+a")
    r = next(x for x in res2.cues if x.id == "title+a")
    card = [t - c.start_sec for t, kind in res2.hit_times if kind == "card" and c.start_sec <= t < c.end_sec]
    assert len(card) == 1 and abs(card[0] / r.bar_sec - round(card[0] / r.bar_sec)) < 2e-3
    peaks = [t - c.start_sec for t, kind in res2.hit_times if kind == "peak" and c.start_sec <= t < c.end_sec]
    assert all(abs(p / r.bar_sec - round(p / r.bar_sec)) < 2e-3 for p in peaks)
    assert res2.boundaries == [x.start_sec for x in cues2]


def test_change_beyond_the_limit_generates(tmp_path, fake):
    compose(tmp_path, sections(30.0, B0))
    FakePool.calls.clear()
    far = B0 * 1.06  # 30.2 s
    assert abs(far / B0 - 1) > st.MAX_STRETCH
    _, res = compose(tmp_path, sections(30.0, far))
    assert set(calls_by_cue(FakePool.calls)) == {"b"} and res.stretched == []
    assert st.MAX_STRETCH == 0.03 and ag.MAX_STRETCH == 0.03


def test_edge_of_the_limit(tmp_path, fake):
    compose(tmp_path, sections(30.0, B1))
    FakePool.calls.clear()
    _, res = compose(tmp_path, sections(30.0, B1 * 0.972))  # 2.8 percent shorter, one generation step down
    assert FakePool.calls == [] and len(res.stretched) == 1 and res.stretched[0]["ratio"] == pytest.approx(0.972, abs=1e-4)
    _, res = compose(tmp_path, sections(30.0, B1 * 0.968))  # 3.2 percent: over the limit
    assert res.stretched == [] and set(calls_by_cue(FakePool.calls)) == {"b"}


def test_a_stricter_limit_generates(tmp_path, fake):
    compose(tmp_path, sections(30.0, B0))
    FakePool.calls.clear()
    _, res = compose(tmp_path, sections(30.0, B1), max_stretch=0.01)
    assert res.stretched == [] and set(calls_by_cue(FakePool.calls)) == {"b"}


def test_allow_stretch_false_forces_generation(tmp_path, fake):
    compose(tmp_path, sections(30.0, B0))
    FakePool.calls.clear()
    _, res = compose(tmp_path, sections(30.0, B1), allow_stretch=False)
    assert set(calls_by_cue(FakePool.calls)) == {"b"} and res.stretched == []


@pytest.mark.parametrize("force", [["b"], True])
def test_force_regen_names_the_cues_to_generate(tmp_path, fake, force):
    compose(tmp_path, sections(30.0, B0))
    FakePool.calls.clear()
    _, res = compose(tmp_path, sections(30.0, B1), force_regen=force)
    assert set(calls_by_cue(FakePool.calls)) == {"b"} and res.stretched == []


def test_force_regen_of_another_cue_still_stretches(tmp_path, fake):
    compose(tmp_path, sections(30.0, B0))
    FakePool.calls.clear()
    _, res = compose(tmp_path, sections(30.0, B1), force_regen=["end"])
    assert FakePool.calls == [] and [c["id"] for c in res.stretched] == ["b"]


def test_same_length_again_is_a_plain_cache_hit_not_a_stretch(tmp_path, fake):
    compose(tmp_path, sections(30.0, B0))
    compose(tmp_path, sections(30.0, B1))
    FakePool.calls.clear()
    _, res = compose(tmp_path, sections(30.0, B0))
    assert FakePool.calls == [] and res.stretched == []


def test_stretching_never_compounds(tmp_path, fake):
    """28.5 s is rendered, 28.9 s stretches from it (1.4 percent). 29.5 s is 2.1 percent from the stretched
    one but 3.5 percent from the render, so it generates instead of stretching a stretch."""
    compose(tmp_path, sections(30.0, B0))
    _, r1 = compose(tmp_path, sections(30.0, B1))
    assert len(r1.stretched) == 1
    FakePool.calls.clear()
    _, r2 = compose(tmp_path, sections(30.0, 29.5))
    assert r2.stretched == [] and set(calls_by_cue(FakePool.calls)) == {"b"}
    reg = st.StretchRegistry(tmp_path / "ace_cues")
    durations = sorted(e["duration_sec"] for lst in reg.entries.values() for e in lst if e["cue"]["id"] == "b")
    assert B1 not in durations and B0 in durations and all(e["cue"]["stretch_ratio"] == 1.0 for lst in reg.entries.values() for e in lst)


def test_critic_rejection_falls_back_to_generation(tmp_path, fake, monkeypatch):
    compose(tmp_path, sections(30.0, B0))
    real = ag._analyze_cached

    def reject_stretched(cue, wav, cache_dir, need):
        rep = real(cue, wav, cache_dir, need)
        if cue.stretch_ratio != 1.0:
            rep.rejected = "dropout"
        return rep

    monkeypatch.setattr(ag, "_analyze_cached", reject_stretched)
    FakePool.calls.clear()
    _, res = compose(tmp_path, sections(30.0, B1))
    assert res.stretched == [] and set(calls_by_cue(FakePool.calls)) == {"b"}


def test_a_failed_stretch_falls_back_to_generation(tmp_path, fake, monkeypatch):
    compose(tmp_path, sections(30.0, B0))
    monkeypatch.setattr(st, "stretch_file", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("ffmpeg died")))
    FakePool.calls.clear()
    _, res = compose(tmp_path, sections(30.0, B1))
    assert res.stretched == [] and set(calls_by_cue(FakePool.calls)) == {"b"}


def test_a_different_palette_never_reuses(tmp_path, fake):
    compose(tmp_path, sections(30.0, B0))
    FakePool.calls.clear()
    pal = {**PALETTE, "sections": {**PALETTE["sections"], "b": {**PALETTE["sections"]["b"], "caption": "other"}}}
    cues = build_cue_sheet(sections(30.0, B1), pal)
    res = ag.compose_score_from_cue_sheet(cues, tmp_path / "score.wav", workspace_root=tmp_path, n_candidates=2, max_extra_rounds=0)
    assert res.stretched == [] and set(calls_by_cue(FakePool.calls)) == {"b"}


# ---------------------------------------------------------------------------------------------
# identity
# ---------------------------------------------------------------------------------------------


def test_family_key_ignores_length_and_sees_the_music():
    cfg = ag.GenConfig()
    b0, b1 = cue(sections(30.0, B0), "b"), cue(sections(30.0, B1), "b")
    assert st.family_key(b0, cfg) == st.family_key(b1, cfg) and st.exact_key(b0, cfg) != st.exact_key(b1, cfg)
    for change in ({"caption": "x"}, {"keyscale": "D major"}, {"bpm": 90}, {"timesignature": 3}, {"seeds": [5]}, {"layers": {"sparse": "solo"}}, {"ending": "stop"}):
        other = copy.deepcopy(b0)
        for k, v in change.items():
            setattr(other, k, v)
        assert st.family_key(other, cfg) != st.family_key(b0, cfg), change
    assert st.family_key(b0, ag.GenConfig(steps=4)) != st.family_key(b0, cfg)
    # a different tier structure is a different cue: a short chapter has no mid tier
    assert st.family_key(cue(sections(30.0, 24.0), "b"), cfg) != st.family_key(b0, cfg)


def test_registry_survives_a_damaged_file_and_a_missing_wav(tmp_path):
    (tmp_path / st.REGISTRY_NAME).write_text("{not json")
    reg = st.StretchRegistry(tmp_path)
    assert reg.entries == {}
    cfg = ag.GenConfig()
    b = cue(sections(30.0, B0), "b")
    reg.register(b, cfg, tmp_path / "gone.wav", 7)
    reg.save()
    reg = st.StretchRegistry(tmp_path)
    assert reg.has_exact(b, cfg)
    near = cue(sections(30.0, B1), "b")
    assert reg.find(near, cfg) is None  # the cached file is gone: nothing to stretch
    (tmp_path / "gone.wav").write_bytes(b"x")
    found = reg.find(near, cfg)
    assert found and found[0]["seed"] == 7 and found[1] == pytest.approx(B1 / B0)
    assert st.cue_from_dict(found[0]["cue"]) == b


# ---------------------------------------------------------------------------------------------
# the audio method
# ---------------------------------------------------------------------------------------------


def _click_track(bpm=120.0, sec=12.0, tone=440.0):
    n = int(sec * SR)
    t = np.arange(n) / SR
    x = 0.2 * np.sin(2 * np.pi * tone * t)
    beat = 60.0 / bpm
    for k in range(int(sec / beat)):
        i = int(k * beat * SR)
        m = min(n - i, 600)
        x[i:i + m] += 0.7 * np.exp(-np.arange(m) / 90.0) * np.sin(2 * np.pi * 2500 * np.arange(m) / SR)
    return np.stack([x, x], 1).astype("float32")


def _peak_hz(x):
    m = x[:, 0] * np.hanning(x.shape[0])
    sp = np.abs(np.fft.rfft(m, n=1 << 20))
    f = np.fft.rfftfreq(1 << 20, 1 / SR)
    band = (f > 200) & (f < 900)  # the tone, not the click's 2.5 kHz
    return float(f[band][np.argmax(sp[band])])


def _click_times(x, thr=0.5):
    idx = np.nonzero(np.abs(x[:, 0]) > thr)[0]
    out = []
    for i in idx:
        if not out or i - out[-1] > 0.2 * SR:
            out.append(i)
    return np.array(out) / SR


@pytest.mark.parametrize("ratio", [0.97, 1.03])
def test_stretch_keeps_pitch_and_scales_tempo(ratio):
    x = _click_track()
    y = st.time_stretch(x, ratio, SR)
    assert y.shape[0] == int(round(x.shape[0] * ratio))
    assert abs(_peak_hz(y) - 440.0) < 1.5  # pitch preserved (the tone's FFT peak stays put)
    assert abs(_peak_hz(x) - 440.0) < 1.5
    ix = np.diff(_click_times(x)).mean()
    iy = np.diff(_click_times(y)).mean()
    assert ix == pytest.approx(0.5, abs=2e-3)
    assert iy == pytest.approx(0.5 * ratio, rel=3e-3)  # beat period scales by the ratio, so bpm by 1 / ratio


def test_stretch_methods_agree_on_length_and_unknown_method_fails():
    x = _click_track(sec=3.0)
    assert st.time_stretch(x, 1.0, SR) is x
    for m in ("atempo", "librosa"):
        assert st.time_stretch(x, 1.02, SR, m).shape[0] == int(round(x.shape[0] * 1.02))
    with pytest.raises(ValueError):
        st.time_stretch(x, 1.02, SR, "nope")


def test_stretch_file_is_cached_under_its_own_key(tmp_path):
    src = tmp_path / "a.wav"
    sf.write(str(src), _click_track(sec=2.0), SR)
    a = st.stretch_file(src, 1.02, tmp_path, "atempo")
    mtime = a.stat().st_mtime_ns
    assert st.stretch_file(src, 1.02, tmp_path, "atempo") == a and a.stat().st_mtime_ns == mtime
    b = st.stretch_file(src, 0.98, tmp_path, "atempo")
    assert b != a and a.parent.name == "stretched"


# ---------------------------------------------------------------------------------------------
# wiring
# ---------------------------------------------------------------------------------------------


def test_cli_render_passes_regen_music(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    import src.cli as cli
    import src.render.render_run as rr

    seen = {}
    monkeypatch.setattr(cli, "_manifest", lambda p: type("M", (), {"output_filename": "o.mp4", "voice": {}})())
    monkeypatch.setattr(cli, "resolve_media_dir", lambda m, d: tmp_path)
    monkeypatch.setattr(cli, "_voice_sample", lambda m=None: None)
    monkeypatch.setattr(rr, "run_render", lambda *a, **k: seen.update(k) or {"output": "o", "duration_sec": 1, "shots": 1, "master": {}})
    assert CliRunner().invoke(cli.app, ["render", "--project", "p"]).exit_code == 0 and seen["regen_music"] is False
    assert CliRunner().invoke(cli.app, ["render", "--project", "p", "--regen-music"]).exit_code == 0 and seen["regen_music"] is True
