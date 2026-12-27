"""V3 voice audition: the same passages in labelled F5 settings variants, with measurements.

Each option is announced by a macOS system voice ("Option one."), then the cloned voice reads the
passages. Every option is loudness-matched (about -20 LUFS) so volume cannot bias the choice.
Measurements (words per minute, ASR word error rate, pitch spread) are sanity checks; the owner
decides by ear. Variants come from ``src.voice.settings.PRESETS``.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.core.config import CACHE_DIR
from src.voice.lexicon import Lexicon
from src.voice.scan import project_scripts
from src.voice.settings import PRESETS, VoiceSettings
from src.voice.synthesizer import VoiceSynthesizer
from src.voice.word_render import default_voice_sample, normalize_loudness

SR = 44100
SEED = 11
OPTIONS: List[Tuple[str, str]] = [  # (preset, spoken label)
    ("current", "Option one. Current settings."),
    ("faster", "Option two. Current voice, faster."),
    ("fluent", "Option three. Fluent reference clip."),
    ("fluent_brisk", "Option four. Fluent reference, brisk."),
    ("polished", "Option five. Fluent reference, more sampling steps."),
]
def pick_passages(project_dir: Path, lexicon: Optional[Lexicon] = None) -> List[str]:
    """Three passages chosen automatically from the project's narration scripts:

    1. the first sentence of the first script (the opener, plus the next one if it is short),
    2. a sentence containing a lexicon word (so respellings are heard), else the second script's first sentence,
    3. the sentence with the most commas (a list, the hardest cadence).
    Passages are data from the project, never hardcoded.
    """
    scripts = [t for _, t in project_scripts(project_dir) if t.strip()]
    sents = [x for t in scripts for x in re.split(r"(?<=[.!?])\s+", t.strip()) if x]
    if not sents:
        return []
    out: List[str] = []
    first = scripts[0].strip()
    parts = re.split(r"(?<=[.!?])\s+", first)
    out.append(" ".join(parts[:2]) if len(parts[0].split()) < 6 and len(parts) > 1 else parts[0])
    words = [e.word for e in (lexicon.entries if lexicon else []) if e.status == "approved"]
    with_word = [x for x in sents if any(w in x for w in words) and len(x.split()) <= 25]
    out.append(with_word[0] if with_word else (sents[len(sents) // 2]))
    commas = sorted((x for x in sents if x not in out and len(x.split()) <= 30), key=lambda x: (-x.count(","), x))
    if commas:
        out.append(commas[0])
    return out


# ----------------------------------------------------------------- measurements

_BRIT = {"kilometres": "kilometers", "colour": "color", "harbour": "harbor"}
_NUM = {"forty": "40"}


def _norm(w: str) -> str:
    w = re.sub(r"[^a-z0-9']", "", w.lower())
    return _NUM.get(_BRIT.get(w, w), _BRIT.get(w, w))


def wer(reference: str, hypothesis: str, ignore: Sequence[str] = ()) -> float:
    """Word error rate after light normalisation. Words in ``ignore`` (e.g. a respelled name) are dropped from both."""
    ign = {_norm(x) for x in ignore}
    ref = [w for w in map(_norm, reference.split()) if w and w not in ign]
    hyp = [w for w in map(_norm, hypothesis.split()) if w and w not in ign]
    d = list(range(len(hyp) + 1))
    for a in ref:
        nd = [d[0] + 1]
        for j, b in enumerate(hyp):
            nd.append(min(d[j + 1] + 1, nd[j] + 1, d[j] + (a != b)))
        d = nd
    return d[-1] / max(1, len(ref))


def pitch_spread_semitones(wav: np.ndarray, sr: int) -> float:
    """Standard deviation of voiced f0 in semitones, a rough proxy for expressiveness (flat = monotone)."""
    import librosa

    y = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else wav.astype(np.float32)
    f0, voiced, _ = librosa.pyin(y, fmin=70, fmax=300, sr=16000)
    f = f0[voiced & ~np.isnan(f0)]
    return float(np.std(12 * np.log2(f / np.median(f)))) if f.size > 10 else 0.0


def _asr(path: Path) -> str:
    from src.audio.transcribe import transcribe

    return " ".join(s.text for s in transcribe(path).segments)


# ----------------------------------------------------------------- run

def run_audition(project_dir: Path, out: Path, presets: Optional[Sequence[str]] = None, with_metrics: bool = True) -> List[str]:
    import soundfile as sf

    project_dir = Path(project_dir)
    out = Path(out)
    sample = default_voice_sample()
    lex = Lexicon.load(project_dir)
    passages = pick_passages(project_dir, lex)
    lines: List[str] = []
    metrics: Dict[str, dict] = {}
    chosen = [(p, label) for p, label in OPTIONS if presets is None or p in presets]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        gap = np.zeros((int(SR * 0.6), 2), dtype=np.float32)
        parts: List[np.ndarray] = []
        for preset, label in chosen:
            settings = PRESETS[preset].with_overrides(seed=SEED)
            synth = VoiceSynthesizer(CACHE_DIR, lexicon=lex, settings=settings)
            idx_aiff, idx_wav = td / f"{preset}.aiff", td / f"{preset}_idx.wav"
            subprocess.run(["say", "-o", str(idx_aiff), label], check=True)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(idx_aiff), "-ar", str(SR), "-ac", "2", str(idx_wav)], check=True)
            pieces: List[np.ndarray] = []
            speech_sec = 0.0
            words = 0
            errs: List[float] = []
            f0s: List[float] = []
            for text in passages:
                clips = synth.synthesize_sentences(text, sample)
                datas = [sf.read(str(p), dtype="float32", always_2d=True)[0] for _, p, _ in clips]
                pause = np.zeros((int(SR * settings.pause_sec), 2), dtype=np.float32)
                joined = np.concatenate([x for d in datas for x in (d, pause)][:-1])
                pieces += [joined, gap]
                speech_sec += sum(d for *_, d in clips)
                words += len(text.split())
                if with_metrics:
                    tmp = td / f"{preset}_m.wav"
                    sf.write(tmp, joined, SR)
                    errs.append(wer(text, _asr(tmp), ignore=[e.word for e in lex.entries]))
                    f0s.append(pitch_spread_semitones(joined.mean(axis=1), SR))
            seg = np.concatenate(pieces)
            raw, normed = td / f"{preset}_raw.wav", td / f"{preset}_norm.wav"
            sf.write(raw, seg, SR)
            normalize_loudness(raw, normed)
            data, _ = sf.read(str(normed), dtype="float32", always_2d=True)
            idx, _ = sf.read(str(idx_wav), dtype="float32", always_2d=True)
            parts += [gap, idx, gap, data]
            m = {"preset": preset, "label": label, "wpm": round(words / speech_sec * 60, 1), "speech_sec": round(speech_sec, 1),
                 "settings": {k: v for k, v in asdict(settings).items() if v != asdict(VoiceSettings())[k] or k in ("speed",)}}
            if with_metrics:
                m["wer"] = round(float(np.mean(errs)), 3)
                m["pitch_spread_st"] = round(float(np.mean(f0s)), 2)
            metrics[preset] = m
            lines.append(json.dumps(m, ensure_ascii=False))
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), np.concatenate(parts + [gap]), SR)
    out.with_suffix(".json").write_text(json.dumps({"passages": passages, "options": metrics}, indent=1, ensure_ascii=False), encoding="utf-8")
    lines.append(str(out))
    return lines


# ======================================================================================
# Round 2: raw references, punctuation pauses, post chain, other models
# ======================================================================================

ROOT = Path(__file__).resolve().parents[2]
OUT_SR = 48000
ANCHOR_PRESET = "faster"
SENTENCE_PAUSE = 0.35
COMMA_PAUSE = 0.12
PARAGRAPH_PAUSE = 0.9
EXT = {"moss": (ROOT / "external/moss-nano/.venv/bin/python", ROOT / "src/voice/jobs/moss_job.py", "Apache-2.0 / Apache-2.0 (OpenMOSS-Team/MOSS-TTS-Nano)")}


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    from math import gcd

    from scipy.signal import resample_poly

    if sr_in == sr_out:
        return x
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g, axis=0).astype(np.float32)


def mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1) if x.ndim > 1 else x


def ref_text_for(path: Path, start: float, end: float) -> str:
    """ASR words of ``path`` inside [start, end] (mlx-whisper). The reference transcript the models are given."""
    from src.audio.transcribe import transcribe

    words = [w for seg in transcribe(path).segments for w in seg.words if w.start >= start - 0.05 and w.end <= end + 0.1]
    return " ".join(w.text.strip() for w in words)


def extract_ref(path: Path, start: float, end: float, out: Path, normalize: bool = False) -> Path:
    """Raw stretch as mono wav. ``normalize``: plain gain only (RMS 0.1), never denoise or EQ."""
    import soundfile as sf

    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(start), "-t", str(end - start), "-i", str(path), "-ac", "1", str(out)], check=True)
    if normalize:
        y, sr = sf.read(str(out))
        rms = float(np.sqrt(np.mean(y ** 2)))
        if rms > 0:
            sf.write(str(out), y * min(0.1 / rms, 0.95 / float(np.max(np.abs(y)))), sr)
    return out


def spectral(y: np.ndarray, sr: int) -> dict:
    """Brightness numbers on speech frames: share of energy above 4/8/12 kHz, centroid, 95 % rolloff."""
    import librosa

    S = np.abs(librosa.stft(y.astype(np.float32), n_fft=2048)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=2048)
    e = S.sum(0)
    S = S[:, e > np.percentile(e, 40)]
    p = S.sum(1)
    cum = np.cumsum(p) / p.sum()
    return {"above4k_pct": round(float(100 * p[f > 4000].sum() / p.sum()), 2), "above8k_pct": round(float(100 * p[f > 8000].sum() / p.sum()), 3),
            "above12k_pct": round(float(100 * p[f > 12000].sum() / p.sum()), 3), "centroid_hz": int(float((f * p).sum() / p.sum())),
            "rolloff95_hz": int(f[np.searchsorted(cum, 0.95)])}


def _trim(w: np.ndarray, sr: int) -> np.ndarray:
    from src.voice.synthesizer import trim_silence

    return trim_silence(w, sr)


def run_external(engine: str, ref_wav: Path, clauses: Dict[str, str], work: Path, log: Path) -> Tuple[Dict[str, np.ndarray], int, dict]:
    """Run one external model job (isolated venv, one process). Returns {id: mono array}, sample rate, timings."""
    import soundfile as sf

    py, script, _ = EXT[engine]
    work.mkdir(parents=True, exist_ok=True)
    job = {"ref_wav": str(ref_wav), "items": [{"id": k, "text": v} for k, v in clauses.items()], "out_dir": str(work), "seed": SEED}
    jf = work / "job.json"
    jf.write_text(json.dumps(job))
    with open(log, "w") as lf:
        subprocess.run([str(py), str(script), str(jf)], check=True, stdout=lf, stderr=subprocess.STDOUT)
    timings = json.loads((work / "done.json").read_text())
    out, sr = {}, 0
    for k in clauses:
        y, sr = sf.read(str(work / f"{k}.wav"), dtype="float32", always_2d=True)
        out[k] = mono(y)
    return out, sr, timings


def _join_clauses(parts: List[np.ndarray], sr: int, comma: float) -> np.ndarray:
    gap = np.zeros(int(sr * comma), dtype=np.float32)
    out = parts[0]
    for p in parts[1:]:
        out = np.concatenate([out, gap, p])
    return out


def assemble(sentence_audio: List[List[np.ndarray]], sr: int, speed: float = 1.0) -> np.ndarray:
    """sentence_audio[i] = clause arrays of sentence i. Commas short, sentence ends longer; no time-stretch here."""
    sent = [_join_clauses(c, sr, COMMA_PAUSE) for c in sentence_audio]
    gap = np.zeros(int(sr * SENTENCE_PAUSE), dtype=np.float32)
    out = sent[0]
    for s in sent[1:]:
        out = np.concatenate([out, gap, s])
    return out


def atempo(x: np.ndarray, sr: int, factor: float) -> np.ndarray:
    """Pitch-preserving time stretch (>1 faster) through ffmpeg's atempo."""
    import soundfile as sf
    import tempfile

    if abs(factor - 1) < 0.01:
        return x
    with tempfile.TemporaryDirectory() as td:
        a, b = Path(td) / "a.wav", Path(td) / "b.wav"
        sf.write(str(a), x, sr)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(a), "-af", f"atempo={factor:.4f}", str(b)], check=True)
        y, _ = sf.read(str(b), dtype="float32")
    return y


def split_clauses(sentence: str) -> List[str]:
    from src.voice.synthesizer import _clauses

    return _clauses(sentence)


def passage_sentences(passages: List[str]) -> List[List[str]]:
    from src.voice.synthesizer import split_sentences

    return [split_sentences(p) for p in passages]


def run_round2(project_dir: Path, out: Path, new_reference: Optional[Path] = None, new_start: Optional[float] = None,
               new_end: Optional[float] = None, old_stretches: Tuple[Tuple[float, float], Tuple[float, float]] = ((20.30, 29.60), (26.27, 40.86)),
               work: Optional[Path] = None, skip_external: bool = False, reuse: bool = True) -> List[str]:
    """Round 2 audition. Options:

    A anchor (round-1 option 2), B and C raw reference stretches of the old recording at A's pace, D = better of B/C plus the
    gentle post chain, G raw stretch of the new recording (plain gain only), H = G plus the chain, F and F2 Chatterbox, M and
    M2 MOSS-TTS-Nano (old and new reference). All use punctuation-aware pauses (comma 0.12 s, sentence 0.35 s, paragraph 0.9 s).
    """
    import gc
    import soundfile as sf

    from src.voice import polish
    from src.voice.settings import VoiceSettings

    project_dir, out = Path(project_dir), Path(out)
    work = Path(work or out.parent / (out.stem + "_work"))
    work.mkdir(parents=True, exist_ok=True)
    lex = Lexicon.load(project_dir)
    passages = pick_passages(project_dir, lex)
    spoken = [lex.respell(p) for p in passages]
    sent_spoken = passage_sentences(spoken)
    words_total = sum(len(p.split()) for p in passages)
    old = default_voice_sample()
    new = Path(new_reference) if new_reference else None
    if new is not None and (new_start is None or new_end is None):
        from src.voice.reference import rank_stretches

        best = rank_stretches(new, min_sec=10, max_sec=15, top=1)[0]
        new_start, new_end = best.start, best.end
    results: Dict[str, dict] = {}
    audio: Dict[str, np.ndarray] = {}  # option -> joined passages at OUT_SR mono (loudness-unmatched)
    per_passage: Dict[str, List[np.ndarray]] = {}

    def f5_option(key: str, label: str, settings: VoiceSettings, sample: Path, note: str) -> None:
        synth = VoiceSynthesizer(CACHE_DIR, lexicon=lex, settings=settings)
        ps: List[np.ndarray] = []
        speech = 0.0
        pauses = 0.0
        for text in passages:
            clips = synth.synthesize_sentences(text, sample)
            datas = [mono(sf.read(str(p), dtype="float32", always_2d=True)[0]) for _, p, _ in clips]
            speech += sum(d for *_, d in clips)
            pauses += settings.pause_sec * (len(clips) - 1)
            gap = np.zeros(int(44100 * settings.pause_sec), dtype=np.float32)
            joined = datas[0]
            for d in datas[1:]:
                joined = np.concatenate([joined, gap, d])
            ps.append(resample(joined, 44100, OUT_SR))
        per_passage[key] = ps
        results[key] = {"label": label, "engine": "F5-TTS", "note": note, "speech_sec": speech, "pause_sec": pauses,
                        "settings": {k: v for k, v in asdict(settings).items() if v != asdict(VoiceSettings())[k]}}
        del synth
        gc.collect()

    def ref_for(sample: Path, a: float, b: float, normalize: bool) -> dict:
        return dict(ref_start_sec=a, ref_duration_sec=round(b - a, 3), ref_text=ref_text_for(sample, a, b), ref_normalize=normalize)

    base = dict(seed=SEED, pause_sec=SENTENCE_PAUSE, pause_comma_sec=COMMA_PAUSE, pause_paragraph_sec=PARAGRAPH_PAUSE, trim_silence=True)
    cache = work / "state.json"
    # --- F5 options -------------------------------------------------------------------
    f5_option("A", "Option A. Anchor, round one option two.", PRESETS[ANCHOR_PRESET].with_overrides(seed=SEED), old, "round-1 option 2 as is")
    (b0, b1), (c0, c1) = old_stretches
    spec_b = ref_for(old, b0, b1, False)
    spec_c = ref_for(old, c0, c1, False)
    # speeds are tuned so the overall pace (words over time including pauses) matches A; see docs
    tune = json.loads((work / "speeds.json").read_text()) if (work / "speeds.json").exists() else {}
    f5_option("B", "Option B. Raw fluent stretch of the old recording.", VoiceSettings(speed=tune.get("B", 0.878), **base, **spec_b), old, f"ref {b0}-{b1}s raw")
    f5_option("C", "Option C. Longer raw stretch of the old recording.", VoiceSettings(speed=tune.get("C", 0.919), **base, **spec_c), old, f"ref {c0}-{c1}s raw")
    if new is not None:
        spec_g = dict(ref_file=str(new), **ref_for(new, new_start, new_end, True))
        f5_option("G", "Option G. Raw stretch of the new recording, plain gain only.", VoiceSettings(speed=tune.get("G", 0.95), **base, **spec_g), old, f"new ref {new_start}-{new_end}s, gain only")
    # --- metrics helper for pace -----------------------------------------------------------
    def overall_wpm(key: str) -> float:
        r = results[key]
        return words_total / (r["speech_sec"] + r["pause_sec"]) * 60

    target = overall_wpm("A")
    best_bc = max(("B", "C"), key=lambda k: spectral(mono(np.concatenate(per_passage[k])), OUT_SR)["above4k_pct"])
    chain = polish.CHAINS["natural"]

    def posted(src: str, key: str, label: str, note: str) -> None:
        per_passage[key] = [polish.apply_chain(p, OUT_SR, chain) for p in per_passage[src]]
        results[key] = dict(results[src], label=label, note=note, post=polish.describe(chain))

    posted(best_bc, "D", f"Option D. Option {best_bc} plus the gentle post chain.", f"{best_bc} + natural chain")
    if new is not None:
        posted("G", "H", "Option H. Option G plus the gentle post chain.", "G + natural chain")
    # --- external models ---------------------------------------------------------------------
    if not skip_external:
        jobs = [("M", "moss", "old", "Option M. MOSS-TTS-Nano, old recording.")]
        if new is not None:
            jobs += [("M2", "moss", "new", "Option M two. MOSS-TTS-Nano, new recording.")]
        refs = {"old": extract_ref(old, c0, c1, work / "ref_old.wav")}
        if new is not None:
            refs["new"] = extract_ref(new, new_start, new_end, work / "ref_new.wav", normalize=False)
        clause_map = {f"p{i}s{j}c{k}": c for i, sents in enumerate(sent_spoken) for j, s in enumerate(sents) for k, c in enumerate(split_clauses(s))}
        for key, engine, which, label in jobs:
            raw, sr, timing = run_external(engine, refs[which], clause_map, work / f"{key}_raw", work / f"{key}.log")
            trimmed = {k: _trim(v, sr) for k, v in raw.items()}
            n_pause = sum(max(0, len(split_clauses(s)) - 1) for sents in sent_spoken for s in sents)
            n_sent_gaps = sum(len(sents) - 1 for sents in sent_spoken)
            pauses = n_pause * COMMA_PAUSE + n_sent_gaps * SENTENCE_PAUSE
            speech_raw = sum(len(v) / sr for v in trimmed.values())
            speech_target = words_total / target * 60 - pauses
            factor = float(np.clip(speech_raw / speech_target, 0.6, 1.6))
            ps = []
            for i, sents in enumerate(sent_spoken):
                sa = [[atempo(trimmed[f"p{i}s{j}c{k}"], sr, factor) for k in range(len(split_clauses(s)))] for j, s in enumerate(sents)]
                ps.append(resample(assemble(sa, sr), sr, OUT_SR))
            per_passage[key] = ps
            speech = sum(len(v) / sr for v in trimmed.values()) / factor
            results[key] = {"label": label, "engine": engine, "note": f"{which} ref, native {sr} Hz, atempo {factor:.3f} to match A's pace; "
                            f"licence code/weights: {EXT[engine][2]}", "speech_sec": speech, "pause_sec": pauses, "timings": timing}
    # --- measure, loudness-match, assemble ----------------------------------------------------
    order = [k for k in ("A", "B", "C", "D", "G", "H", "M", "M2") if k in per_passage]
    gap = np.zeros(int(OUT_SR * PARAGRAPH_PAUSE), dtype=np.float32)
    parts: List[np.ndarray] = []
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for key in order:
            ps = per_passage[key]
            joined = np.concatenate([x for p in ps for x in (p, gap)][:-1])
            r = results[key]
            r["wpm_overall"] = round(overall_wpm(key), 1)
            r["wpm_speech"] = round(words_total / r["speech_sec"] * 60, 1)
            r.update(spectral(joined, OUT_SR))
            tmp = td / f"{key}.wav"
            errs, f0s = [], []
            for text, p in zip(passages, ps):
                sf.write(str(tmp), p, OUT_SR)
                errs.append(wer(text, _asr(tmp), ignore=[e.word for e in lex.entries]))
                f0s.append(pitch_spread_semitones(p, OUT_SR))
            r["wer"], r["pitch_spread_st"] = round(float(np.mean(errs)), 3), round(float(np.mean(f0s)), 2)
            raw_p, norm_p = td / f"{key}_raw.wav", td / f"{key}_n.wav"
            sf.write(str(raw_p), joined, OUT_SR)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_p), "-af", "loudnorm=I=-20:TP=-1.5:LRA=11", "-ar", str(OUT_SR), "-ac", "1", str(norm_p)], check=True)
            data, _ = sf.read(str(norm_p), dtype="float32")
            lab_a, lab_w = td / f"{key}.aiff", td / f"{key}_l.wav"
            subprocess.run(["say", "-o", str(lab_a), r["label"]], check=True)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(lab_a), "-ar", str(OUT_SR), "-ac", "1", str(lab_w)], check=True)
            lab, _ = sf.read(str(lab_w), dtype="float32")
            parts += [gap, lab, gap, data]
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), np.concatenate(parts + [gap]), OUT_SR)
    meta = {"passages": passages, "target_overall_wpm": round(target, 1), "chain": polish.describe(chain), "best_of_B_C_for_D": best_bc,
            "new_reference": str(new) if new else None, "new_stretch": [new_start, new_end], "options": results}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return [json.dumps({k: v for k, v in r.items() if k in ("label", "wpm_overall", "wer", "above4k_pct")}) for r in results.values()] + [str(out)]


# ======================================================================================
# Round 3: one identical sentence, faster, livelier ("young") levers, MOSS tuning
# ======================================================================================

TARGET_WPM = 157.0


def pick_sentence(project_dir: Path, lexicon: Optional[Lexicon] = None, lo: int = 15, hi: int = 20) -> str:
    """First script sentence of 15 to 20 words with a comma, no digits, nothing capitalised mid-sentence except 'I',
    and no detected foreign-word candidates, so pronunciation cannot confound the comparison."""
    from src.voice.detect import detect_candidates

    known = [e.word for e in (lexicon.entries if lexicon else [])]
    for _, text in project_scripts(Path(project_dir)):
        for s in re.split(r"(?<=[.!?])\s+", text.strip()):
            toks = s.split()
            if not (lo <= len(toks) <= hi) or "," not in s or re.search(r"\d", s):
                continue
            if any(t[:1].isupper() and t not in ("I", "I'm") for t in toks[1:]):
                continue
            if detect_candidates([s]) or any(w in s for w in known):
                continue
            return s
    raise RuntimeError("no suitable sentence found in the project scripts")


def articulation_wps(y: np.ndarray, sr: int, words: int) -> float:
    """Words per second of active speech (frames within 35 dB of the peak), pauses excluded."""
    fr = int(0.02 * sr)
    n = len(y) // fr
    db = 20 * np.log10(np.sqrt((y[: n * fr].reshape(n, fr) ** 2).mean(1)) + 1e-9)
    return words / max(float((db > db.max() - 35).sum() * 0.02), 1e-3)


def run_round3(project_dir: Path, out: Path, new_reference: Path, work: Optional[Path] = None, seed: int = SEED) -> List[str]:
    import gc
    import soundfile as sf
    import tempfile

    from src.voice import polish
    from src.voice.reference import rank_lively
    from src.voice.settings import VoiceSettings

    project_dir, out, new = Path(project_dir), Path(out), Path(new_reference)
    work = Path(work or out.parent / (out.stem + "_work"))
    work.mkdir(parents=True, exist_ok=True)
    lex = Lexicon.load(project_dir)
    sentence = pick_sentence(project_dir, lex)
    nwords = len(sentence.split())
    old = default_voice_sample()
    lively_ranked = rank_lively(new)
    lively = lively_ranked[0]
    lively_moss = lively_ranked[1] if len(lively_ranked) > 1 else lively   # first took atempo 1.6: its model output ran long
    ref_lively = dict(ref_file=str(new), ref_start_sec=lively.start, ref_duration_sec=round(lively.end - lively.start, 3),
                      ref_text=ref_text_for(new, lively.start, lively.end), ref_normalize=True)
    ref_g = dict(ref_file=str(new), ref_start_sec=15.29, ref_duration_sec=14.47, ref_text=ref_text_for(new, 15.29, 29.76), ref_normalize=True)
    base = dict(seed=seed, pause_sec=SENTENCE_PAUSE, pause_comma_sec=COMMA_PAUSE, trim_silence=True)
    audio: Dict[str, np.ndarray] = {}
    info: Dict[str, dict] = {}
    chain = polish.CHAINS["lift"]

    def f5_render(settings: VoiceSettings, sample: Path) -> np.ndarray:
        synth = VoiceSynthesizer(CACHE_DIR, settings=settings)
        clips = synth.synthesize_sentences(sentence, sample)
        d = mono(sf.read(str(clips[0][1]), dtype="float32", always_2d=True)[0])
        del synth
        gc.collect()
        return resample(d, 44100, OUT_SR)

    def wpm_of(y: np.ndarray) -> float:
        return nwords / (len(y) / OUT_SR) * 60

    def tuned(settings_fn, sample: Path, start_speed: float, iters: int = 3) -> Tuple[VoiceSettings, np.ndarray]:
        sp = start_speed
        for _ in range(iters):
            st = settings_fn(sp)
            y = f5_render(st, sample)
            w = wpm_of(y)
            if abs(w - TARGET_WPM) < 3:
                break
            sp = round(sp * TARGET_WPM / w, 3)
        return st, y

    # A-fast and G-fast: the round-2 settings, speed tuned to the target pace
    stA, yA = tuned(lambda sp: PRESETS[ANCHOR_PRESET].with_overrides(seed=seed, speed=sp), old, 1.12 * TARGET_WPM / 141.8)
    audio["A-fast"], info["A-fast"] = yA, {"engine": "F5-TTS", "settings": stA}
    stG, yG = tuned(lambda sp: VoiceSettings(speed=sp, **base, **ref_g, pause_paragraph_sec=PARAGRAPH_PAUSE), old, 0.95 * TARGET_WPM / 141.7)
    audio["G-fast"], info["G-fast"] = yG, {"engine": "F5-TTS", "settings": stG}

    # sampling sweep for liveliness on the lively reference (pitch spread and articulation, ASR error as a guard)
    young_base = dict(seed=seed, pause_sec=SENTENCE_PAUSE, pause_comma_sec=0.08, trim_silence=True)
    sweep: Dict[str, dict] = {}
    best_key, best_val = None, -1.0
    for key, over in {"cfg2.0_sway-1": dict(), "cfg2.5_sway-1": dict(cfg_strength=2.5), "cfg2.0_sway-0.5": dict(sway_sampling_coef=-0.5),
                      "cfg1.5_sway-1": dict(cfg_strength=1.5), "steps48_cfg2.0": dict(nfe_step=48)}.items():
        st, y = tuned(lambda sp: VoiceSettings(speed=sp, **young_base, **ref_lively, **over), old, stG.speed)
        tmp = work / "sweep.wav"
        sf.write(str(tmp), y, OUT_SR)
        w_err = wer(sentence, _asr(tmp))
        sp_st = pitch_spread_semitones(y, OUT_SR)
        sweep[key] = {"speed": st.speed, "wpm": round(wpm_of(y), 1), "pitch_spread_st": round(sp_st, 2), "wer": round(w_err, 3)}
        val = sp_st - 6 * w_err
        if val > best_val:
            best_key, best_val, best = key, val, (st, y)
    stY, yY = best
    audio["G-young"] = polish.apply_chain(yY, OUT_SR, chain)
    info["G-young"] = {"engine": "F5-TTS", "settings": stY, "post": polish.describe(chain), "sweep": sweep, "chosen": best_key,
                       "lively_reference": lively.to_dict(), "lively_reference_moss": lively_moss.to_dict(), "pitch_shift": "none"}

    # MOSS-TTS-Nano takes, new recording. Audio sampling temperature defaults to 1.7 (hot): lower temperatures for clarity.
    work_m = work / "moss"
    ref_g_wav = extract_ref(new, 15.29, 29.76, work / "ref_g.wav")
    ref_l_wav = extract_ref(new, lively_moss.start, lively_moss.end, work / "ref_lively.wav")
    # Probing: greedy decoding and audio temperatures of 0.8 never emit the stop
    # token and run to the frame cap (garbage); 1.0 to 1.7 terminate. 1.4 was the clearest. max_new_frames caps runaway takes.
    cap = dict(max_new_frames=190)
    moss_variants = {
        "M-steady": dict(ref=ref_g_wav, params=dict(do_sample=True, text_temperature=1.0, audio_temperature=1.4, audio_top_p=0.8, audio_top_k=25, **cap)),
        # text_temperature made no audible or numeric difference in probing (identical output), so this one varies the audio nucleus instead
        "M-wide": dict(ref=ref_g_wav, params=dict(do_sample=True, text_temperature=1.0, audio_temperature=1.4, audio_top_p=0.95, audio_top_k=50, **cap)),
        "M-lively-ref": dict(ref=ref_l_wav, params=dict(do_sample=True, text_temperature=1.0, audio_temperature=1.4, audio_top_p=0.8, audio_top_k=25, **cap)),
        "M-expressive": dict(ref=ref_l_wav, params=dict(do_sample=True, text_temperature=1.2, audio_temperature=1.1, audio_top_p=0.9, audio_top_k=40, **cap)),
    }
    py, script, lic = EXT["moss"]
    items = [{"id": k, "text": lex.respell(sentence), "ref_wav": str(v["ref"]), "params": v["params"]} for k, v in moss_variants.items()]
    jf = work_m / "job.json"
    work_m.mkdir(parents=True, exist_ok=True)
    jf.write_text(json.dumps({"ref_wav": str(ref_g_wav), "items": items, "out_dir": str(work_m), "seed": seed}))
    with open(work / "moss.log", "w") as lf:
        subprocess.run([str(py), str(script), str(jf)], check=True, stdout=lf, stderr=subprocess.STDOUT)
    timing = json.loads((work_m / "done.json").read_text())
    for k, v in moss_variants.items():
        y, sr = sf.read(str(work_m / f"{k}.wav"), dtype="float32", always_2d=True)
        y = _trim(mono(y), sr)
        factor = float(np.clip((len(y) / sr + 0.0) * TARGET_WPM / (nwords * 60), 0.6, 1.8))
        y = atempo(y, sr, factor)
        audio[k] = resample(y, sr, OUT_SR)
        info[k] = {"engine": "MOSS-TTS-Nano", "params": v["params"], "reference": Path(v["ref"]).name, "native_sr": sr, "atempo": round(factor, 3),
                   "note": "no native pace control found in the model API; pace by atempo", "licence": lic, "gen_sec": timing["items"][k]}

    # measure, loudness match, assemble
    order = ["A-fast", "G-fast", "G-young", "M-steady", "M-wide", "M-lively-ref", "M-expressive"]
    labels = {k: f"Option {k.replace('-', ' ')}." for k in order}
    gap = np.zeros(int(OUT_SR * 0.9), dtype=np.float32)
    results: Dict[str, dict] = {}
    parts: List[np.ndarray] = []
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for k in order:
            y = audio[k]
            tmp = td / f"{k}.wav"
            sf.write(str(tmp), y, OUT_SR)
            r = dict(info[k])
            if "settings" in r:
                r["settings"] = {a: b for a, b in asdict(r["settings"]).items() if b != asdict(VoiceSettings())[a]}
            r.update(wpm=round(wpm_of(y), 1), articulation_wps=round(articulation_wps(y, OUT_SR, nwords), 2), pitch_spread_st=round(pitch_spread_semitones(y, OUT_SR), 2),
                     wer=round(wer(sentence, _asr(tmp)), 3), duration_sec=round(len(y) / OUT_SR, 2))
            r.update(spectral(y, OUT_SR))
            results[k] = r
            normed = td / f"{k}_n.wav"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-af", "loudnorm=I=-20:TP=-1.5:LRA=11", "-ar", str(OUT_SR), "-ac", "1", str(normed)], check=True)
            data, _ = sf.read(str(normed), dtype="float32")
            la, lw = td / f"{k}.aiff", td / f"{k}_l.wav"
            subprocess.run(["say", "-o", str(la), labels[k]], check=True)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(la), "-ar", str(OUT_SR), "-ac", "1", str(lw)], check=True)
            lab, _ = sf.read(str(lw), dtype="float32")
            parts += [gap, lab, gap, data]
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), np.concatenate(parts + [gap]), OUT_SR)
    out.with_suffix(".json").write_text(json.dumps({"sentence": sentence, "words": nwords, "target_wpm": TARGET_WPM, "options": results},
                                                   indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return [f"{k}: wpm {r['wpm']} artic {r['articulation_wps']} f0 {r['pitch_spread_st']} >4k {r['above4k_pct']} wer {r['wer']}" for k, r in results.items()] + [str(out)]
