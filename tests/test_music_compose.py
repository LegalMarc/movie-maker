"""End-to-end compose_score_from_cue_sheet with a fake ACE worker pool (no model needed), plus a
real-generation test gated on the ACE install and RUN_ACE_TESTS=1."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.music import ace_generator as ag
from src.music.cue_sheet import build_cue_sheet

SR = 48000
ROOT = Path(__file__).resolve().parents[1]

PALETTE = {
    "defaults": {"timesignature": 4, "crossfade_bars": 2},
    "sections": {
        "cold_open": {"caption": "drive", "bpm": 120, "key": "A minor", "energy": 7, "peak": 10, "ending": "stop"},
        "title": {"group": "g", "transition_in": "hit", "caption": "warm", "bpm": 100, "key": "C major", "energy": 3},
        "a": {"group": "g", "energy": 5, "peak": 7},
        "b": {"caption": "pluck", "bpm": 100, "key": "G major", "energy": 5, "peak": 8},
        "end": {"caption": "close", "bpm": 100, "key": "A major", "lift": True, "energy": 6, "peak": 9, "ending": "cadence"},
    },
}


def sections():
    def ch(i, s, d=30.0):
        return {"id": i, "kind": "chapter", "start_sec": s, "duration_sec": d, "map": [[s, s + 3]], "montage": [[s + 3, s + d - 6]],
                "narration": [[s + 3.5, s + 12]], "breathing": [[s + 12, s + 17]]}
    return [
        {"id": "cold_open", "kind": "cold_open", "start_sec": 0, "duration_sec": 20, "montage": [[0, 20]]},
        {"id": "title", "kind": "title", "start_sec": 20, "duration_sec": 5},
        ch("a", 25), ch("b", 55),
        {"id": "end", "kind": "end", "start_sec": 85, "duration_sec": 15},
    ]


class FakePool:
    """Stands in for the ACE worker pool: renders a pulse train with a silent dead tail per job."""

    calls = []

    def __init__(self, gen, workers, log_dir):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def run(self, jobs):
        for j in jobs:
            FakePool.calls.append(j)
            sec = j["duration"]
            n = int(sec * SR)
            t = np.arange(n) / SR
            bpm = j["bpm"]
            x = 0.1 * np.sin(2 * np.pi * (110 + (j["seed"] % 7) * 20) * t)
            beat = 60.0 / bpm
            for k in range(int(sec / beat)):
                i = int(k * beat * SR)
                m = min(n - i, 4000)
                x[i:i + m] += 0.5 * np.exp(-np.arange(m) / 800.0)
            x[int(0.9 * n):] = 0.0  # ACE-style dead tail
            Path(j["output"]).parent.mkdir(parents=True, exist_ok=True)
            sf.write(j["output"], np.stack([x, x], 1).astype("float32"), SR)
        return {j["id"]: {"ok": True} for j in jobs}


@pytest.fixture
def fake(monkeypatch):
    FakePool.calls = []
    monkeypatch.setattr(ag, "_WorkerPool", FakePool)
    monkeypatch.setattr(ag.AceStepMusicGenerator, "is_available", lambda self: True)
    monkeypatch.setattr(ag.AceStepMusicGenerator, "sync_script", lambda self: None)
    monkeypatch.setattr("src.music.critic.vocal_report", lambda *a, **k: {"available": 0.0})
    return FakePool


def test_compose_exact_length_and_report(tmp_path, fake):
    cues = build_cue_sheet(sections(), PALETTE)
    out = tmp_path / "score.wav"
    res = ag.compose_score_from_cue_sheet(cues, out, workspace_root=tmp_path, n_candidates=2, workers=1, max_extra_rounds=0, cfg=ag.GenConfig(arrange=False))
    x, sr = sf.read(str(out), dtype="float32")
    assert sr == 48000 and x.shape == (100 * SR, 2)
    assert res.total_sec == 100.0 and [c.id for c in res.cues] == [c.id for c in cues]
    assert res.boundaries == [c.start_sec for c in cues]
    assert all(len(c.candidates) == 2 for c in res.cues)
    assert json.loads(out.with_suffix(".score.json").read_text())["total_sec"] == 100.0
    assert np.abs(x).max() <= 0.98 + 1e-6
    # final cue ends on real music, not on its dead tail (D20)
    assert np.abs(x[-int(0.2 * SR):-int(0.05 * SR)]).max() > 0.02


def test_compose_is_cached_by_parameter_hash(tmp_path, fake):
    cues = build_cue_sheet(sections(), PALETTE)
    out = tmp_path / "score.wav"
    ag.compose_score_from_cue_sheet(cues, out, workspace_root=tmp_path, n_candidates=2, max_extra_rounds=0, cfg=ag.GenConfig(arrange=False))
    first = len(FakePool.calls)
    assert first == 2 * len(cues)
    ag.compose_score_from_cue_sheet(cues, out, workspace_root=tmp_path, n_candidates=2, max_extra_rounds=0, cfg=ag.GenConfig(arrange=False))
    # the second run asks the pool for nothing: every output already exists
    assert len(FakePool.calls) == first
    # an edited caption re-renders only that cue
    cues2 = build_cue_sheet(sections(), {**PALETTE, "sections": {**PALETTE["sections"], "b": {**PALETTE["sections"]["b"], "caption": "other"}}})
    ag.compose_score_from_cue_sheet(cues2, out, workspace_root=tmp_path, n_candidates=2, max_extra_rounds=0, cfg=ag.GenConfig(arrange=False))
    assert len(FakePool.calls) == first + 2


def test_job_carries_bpm_key_meter_and_tagged_lyrics(tmp_path, fake):
    cue = build_cue_sheet(sections(), PALETTE)[2]
    job = ag._job_for(cue, 5, tmp_path / "x.wav", ag.GenConfig())
    assert job["bpm"] == 100 and job["keyscale"] == "G major" and job["timesignature"] == "4"
    assert job["duration"] == cue.generation_duration()
    assert job["lyrics"].startswith("[") and "[chorus]" in job["lyrics"] and job["thinking"] is True
    assert "dynamic contrast" in job["caption"]
    assert ag._job_hash(job) == ag._job_hash(dict(job, output="elsewhere"))
    assert ag._job_hash(job) != ag._job_hash(dict(job, seed=6))


def test_arranged_generation_renders_sparse_base_then_covers_and_splices(tmp_path, fake):
    cues = build_cue_sheet(sections(), PALETTE)
    cue = next(c for c in cues if c.id == "b")
    base_tier, _ = cue.arrangement()
    tiers = {t for _, _, t in cue.tier_regions()} - {base_tier}
    assert base_tier == "sparse" and tiers
    table = ag._generate_arranged_covers(ag.AceStepMusicGenerator(tmp_path), [cue], 2, tmp_path, ag.GenConfig(), 1)
    calls = FakePool.calls
    bases = [j for j in calls if j.get("task_type", "text2music") == "text2music"]
    covers = [j for j in calls if j.get("task_type") == "cover"]
    assert len(bases) == 2 and len(covers) == 2 * len(tiers)
    assert all(b["caption"].startswith(cue.layer_caption("sparse")[:20]) and b["lyrics"].startswith("[intro]") for b in bases)
    assert all(c["lyrics"].startswith("[" + {"mid": "verse", "full": "chorus", "peak": "chorus"}[c["id"].rsplit("_", 1)[1]] + "]") for c in covers)
    assert all(c["src_audio"].endswith(".wav") and c["thinking"] is False for c in covers)
    strengths = {c["audio_cover_strength"] for c in covers}
    assert strengths <= {0.45, 0.3, 0.25}
    assert len(table["b"]) == 2 and all(Path(w).exists() for _, w in table["b"])


def test_cue_seeds_are_distinct_and_deterministic():
    cue = build_cue_sheet(sections(), PALETTE)[0]
    a, b = ag._cue_seeds(cue, 4), ag._cue_seeds(cue, 4)
    assert a == b and len(set(a)) == 4
    cue.seeds = [7]
    assert ag._cue_seeds(cue, 3)[0] == 7 and len(set(ag._cue_seeds(cue, 3))) == 3


def test_default_concurrency_is_one():
    import inspect
    for fn in (ag._run_jobs, ag._generate_cue_candidates, ag._compose_score_from_cue_sheet):
        assert inspect.signature(fn).parameters["workers"].default == 1


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("RUN_ACE_TESTS") != "1" or not (ROOT / "external/ACE-Step-1.5/.venv/bin/python").exists(),
                    reason="real ACE-Step generation; set RUN_ACE_TESTS=1 (loads about 23 GB)")
def test_real_generation_follows_bpm_and_has_no_vocals(tmp_path):
    from src.music import critic

    cue = build_cue_sheet(sections(), PALETTE)[2]
    cands = ag.generate_cue_candidates(cue, n=1, cache_dir=tmp_path, workspace_root=ROOT, workers=1)
    seed, wav = cands[0]
    rep = critic.analyze_file(wav, cue, cache_dir=tmp_path)
    assert rep.rejected is None, rep.rejected
    assert abs(rep.metrics["bpm_eff"] - cue.bpm) / cue.bpm < 0.05
