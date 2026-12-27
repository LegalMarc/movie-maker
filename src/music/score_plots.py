"""Evidence plots for a rendered cue-sheet score (the music director cannot listen, so it looks)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

TAG_COLORS = {
    "intro": "#8e9aaf", "verse": "#6c9a8b", "build": "#e9a23b", "pre-chorus": "#f2c14e", "chorus": "#d1495b",
    "drop": "#a4161a", "breakdown": "#4d7ea8", "bridge": "#7b6d8d", "outro": "#5f6c7b", "instrumental": "#999999",
}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_cue(cue, rep, out_png: Path, title_extra: str = "") -> Path:
    """Measured RMS envelope (dBFS) against the target arc, tags marked, bar lines faint."""
    plt = _plt()
    t = np.array(rep.env_times)
    db = np.array(rep.env_db)
    sel = (t >= 0) & (t <= cue.duration_sec + 0.5)
    t, db = t[sel], db[sel]
    tgt = np.array(cue.target_curve(np.clip(t, 0, cue.duration_sec), smooth_sec=1.5))
    # map target energy to dB with a least-squares line so shapes are comparable on one axis
    A = np.vstack([tgt, np.ones_like(tgt)]).T
    k, b = np.linalg.lstsq(A, np.maximum(db, -70), rcond=None)[0]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for s0, s1, p in cue.segment_spans():
        ax.axvspan(s0, s1, color=TAG_COLORS.get(p.tag, "#ccc"), alpha=0.16, lw=0)
        ax.text(s0 + 0.2, 0.97, f"[{p.tag}] {p.energy:.1f}", transform=ax.get_xaxis_transform(), va="top", fontsize=7.5, rotation=0)
    nb = int(cue.duration_sec / cue.bar_sec) + 1
    for i in range(nb):
        ax.axvline(i * cue.bar_sec, color="#999", lw=0.3, alpha=0.5)
    ax.plot(t, db, color="#1d3557", lw=1.6, label="measured RMS (dBFS)")
    ax.plot(t, k * tgt + b, color="#e63946", lw=1.4, ls="--", label=f"target arc (fit {k:.2f} dB/step)")
    for h in cue.hits:
        ax.axvline(h, color="k", lw=1.2)
    r = rep.metrics
    ax.set_title(
        f"{cue.id}  {cue.bpm} bpm {cue.keyscale}  score {rep.score:.2f}  arc corr {r.get('arc_corr', 0):.2f}  "
        f"peak err {r.get('peak_err_sec', 0):.1f}s  tempo {r.get('bpm_eff', 0):.1f}  {title_extra}",
        fontsize=9,
    )
    ax.set_xlabel("seconds from cue start (after pre-roll)")
    ax.set_ylabel("dBFS")
    ax.set_xlim(0, cue.duration_sec)
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return out_png


def energy_curve(path: Path, win: float = 2.0, hop: float = 0.5):
    from .critic import load_audio, to_mono_analysis, rms_envelope

    x, sr = load_audio(path)
    m = to_mono_analysis(x, sr)
    return rms_envelope(m, win=win, hop=hop)


def plot_score(score_wav: Path, cues: Sequence, out_png: Path, v4_wav: Optional[Path] = None, extra_wavs: Optional[dict] = None) -> Path:
    """Whole-film RMS energy (2 s window) with cue boundaries, tags, and the v4 score for contrast."""
    plt = _plt()
    t, db = energy_curve(Path(score_wav))
    fig, ax = plt.subplots(figsize=(14, 4.6))
    for c in cues:
        for s0, s1, p in c.segment_spans():
            ax.axvspan(c.start_sec + s0, c.start_sec + s1, color=TAG_COLORS.get(p.tag, "#ccc"), alpha=0.13, lw=0)
        ax.axvline(c.start_sec, color="k", lw=0.8)
        ax.text(c.start_sec + 0.5, 0.02, c.id, transform=ax.get_xaxis_transform(), rotation=90, fontsize=7, va="bottom")
    ax.plot(t, db, color="#1d3557", lw=1.5, label="v5 score RMS (dBFS, 2 s)")
    if v4_wav and Path(v4_wav).exists():
        t4, d4 = energy_curve(Path(v4_wav))
        ax.plot(t4, d4, color="#aaaaaa", lw=1.3, label="v4 score RMS (same measure)")
    for name, w in (extra_wavs or {}).items():
        te, de = energy_curve(Path(w))
        ax.plot(te, de, lw=1.0, label=name)
    ends = max(c.end_sec for c in cues)
    ax.set_xlim(0, ends)
    ax.set_xlabel("film seconds")
    ax.set_ylabel("dBFS")
    ax.set_title("Whole-film score energy: v5 cue sheet against v4. Shaded = planned structure tags")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return out_png


def dynamics_stats(path: Path) -> dict:
    """p10, p90, spread and std of the 2 s RMS curve: a plateau has a small spread."""
    t, db = energy_curve(Path(path))
    db = db[np.isfinite(db)]
    return {"p10": float(np.percentile(db, 10)), "p90": float(np.percentile(db, 90)),
            "spread_db": float(np.percentile(db, 90) - np.percentile(db, 10)), "std_db": float(db.std())}


BLOCKS = " ▁▂▃▄▅▆▇█"


def ascii_cue(cue, rep, width: int = 100) -> str:
    """Terminal rendering of measured RMS against the target arc (both min-max scaled), for
    environments where the PNG cannot be opened."""
    t = np.array(rep.env_times)
    db = np.maximum(np.array(rep.env_db), -70)
    edges = np.linspace(0, cue.duration_sec, width + 1)
    meas, targ = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (t >= a) & (t < b)
        meas.append(db[sel].mean() if sel.any() else np.nan)
        targ.append(cue.target_curve([(a + b) / 2], smooth_sec=0.0)[0])
    meas, targ = np.array(meas), np.array(targ)
    # fill gaps
    ok = ~np.isnan(meas)
    meas = np.interp(np.arange(width), np.arange(width)[ok], meas[ok])

    def row(v):
        lo, hi = np.percentile(v, 2), np.percentile(v, 98)
        z = np.clip((v - lo) / max(hi - lo, 1e-9), 0, 1)
        return "".join(BLOCKS[int(round(x * 8))] for x in z)

    tagrow = [" "] * width
    for s0, s1, p in cue.segment_spans():
        i = int(round(s0 / cue.duration_sec * width))
        label = "|" + p.tag
        for k, ch in enumerate(label):
            if i + k < width:
                tagrow[i + k] = ch
    lo_db, hi_db = float(np.percentile(meas, 2)), float(np.percentile(meas, 98))
    return (f"{cue.id}  ({cue.duration_sec:.0f}s, {cue.bpm} bpm)  corr {rep.metrics.get('arc_corr', 0):.2f}  range {lo_db:.0f}..{hi_db:.0f} dB\n"
            f"tags  {''.join(tagrow)}\ntarget {row(targ)}\nmeasd  {row(meas)}")


def final_density(cue, score_wav: Path):
    """Density report of the assembled score over the cue's film span."""
    from .critic import load_audio, to_mono_analysis, density_report, ANALYSIS_SR

    x, sr = load_audio(Path(score_wav))
    m = to_mono_analysis(x, sr)
    a, b = int(cue.start_sec * ANALYSIS_SR), int(cue.end_sec * ANALYSIS_SR)
    return density_report(m[a:b], cue)


def plot_cue_final(cue, score_wav: Path, raw_rep, out_png: Path, title_extra: str = ""):
    """Per-cue evidence, two panels. Top: RMS (dBFS) of the raw candidate (grey), the final score
    (blue) and the target arc. Bottom: textural density (0..1) of the raw candidate and the final
    score against the target arc. Returns (png, final rms corr, final density corr, raw density corr)."""
    plt = _plt()
    t, db = energy_curve(Path(score_wav), win=1.0, hop=0.25)
    sel = (t >= cue.start_sec) & (t <= cue.end_sec)
    tt, dd = t[sel] - cue.start_sec, db[sel]
    tgt = np.array(cue.target_curve(tt, smooth_sec=1.5))
    k, b = np.polyfit(tgt, np.maximum(dd, -70), 1) if tgt.std() > 1e-6 else (0.0, float(dd.mean()))
    corr = float(np.corrcoef(tgt, np.maximum(dd, -70))[0, 1]) if tgt.std() > 1e-6 and dd.std() > 1e-6 else 0.0
    fd = final_density(cue, score_wav)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True)
    for a_ in (ax, ax2):
        for s0, s1, p in cue.segment_spans():
            a_.axvspan(s0, s1, color=TAG_COLORS.get(p.tag, "#ccc"), alpha=0.16, lw=0)
        for h in cue.hits:
            a_.axvline(h, color="k", lw=1.0)
    for s0, s1, p in cue.segment_spans():
        ax.text(s0 + 0.2, 0.97, f"[{p.tag}] {p.energy:.1f}", transform=ax.get_xaxis_transform(), va="top", fontsize=7.5)
    for a0, b0, tier in cue.tier_regions():
        ax2.text(a0 + 0.2, 0.03, tier, transform=ax2.get_xaxis_transform(), va="bottom", fontsize=8, color="#444")
    rt = np.array(raw_rep.env_times)
    rs = (rt >= 0) & (rt <= cue.duration_sec)
    rd = np.array(raw_rep.env_db)[rs]
    ax.plot(rt[rs], rd - np.median(rd) + np.median(dd), color="#aaaaaa", lw=1.0, label="raw candidate RMS (level-matched)")
    ax.plot(tt, dd, color="#1d3557", lw=1.8, label="final score RMS")
    ax.plot(tt, k * tgt + b, color="#e63946", lw=1.4, ls="--", label="target arc")
    ax.set_ylabel("RMS dBFS")
    ax.legend(loc="lower right", fontsize=7)
    raw_corr = raw_rep.metrics.get("density_corr", float("nan"))
    ax.set_title(f"{cue.id}  {cue.bpm} bpm {cue.keyscale}  RMS corr final {corr:.2f} (raw {raw_rep.metrics.get('arc_corr', 0):.2f})  "
                 f"density corr final {fd['corr']:.2f} (raw {raw_corr:.2f})  critic {raw_rep.score:.2f}  {title_extra}", fontsize=9)
    ax2.plot(raw_rep.dens_t, raw_rep.dens, color="#aaaaaa", lw=1.4, label="raw candidate density")
    ax2.plot(fd["t"], fd["density"], color="#2a9d8f", lw=1.8, label="final score density")
    tg = np.array(fd["target"])
    ax2.plot(fd["t"], (tg - tg.min()) / max(tg.max() - tg.min(), 1e-9) * 0.8 + 0.1, color="#e63946", lw=1.4, ls="--", label="target arc (scaled)")
    ax2.set_ylabel("density 0..1")
    ax2.set_xlabel("seconds from cue start")
    ax2.set_xlim(0, cue.duration_sec)
    ax2.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=105)
    plt.close(fig)
    return out_png, corr, fd["corr"], raw_corr


def plot_score_density(score_wav: Path, cues: Sequence, out_png: Path, v4_wav: Optional[Path] = None) -> Path:
    """Whole film, two panels: RMS (2 s) and textural density (4 s smoothing) of v5 against v4, the
    cue boundaries, and the target arc in the density panel."""
    from .critic import load_audio, to_mono_analysis, density_features, _smooth

    plt = _plt()
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

    def dens(path):
        x, sr = load_audio(Path(path))
        ft = density_features(to_mono_analysis(x, sr))
        return ft["t"], _smooth(ft["density"], 8)

    t, db = energy_curve(Path(score_wav))
    td, dn = dens(score_wav)
    for c in cues:
        for a_ in (ax, ax2):
            a_.axvline(c.start_sec, color="k", lw=0.7)
            for s0, s1, p in c.segment_spans():
                a_.axvspan(c.start_sec + s0, c.start_sec + s1, color=TAG_COLORS.get(p.tag, "#ccc"), alpha=0.12, lw=0)
        ax2.text(c.start_sec + 0.5, 0.02, c.id, transform=ax2.get_xaxis_transform(), rotation=90, fontsize=7, va="bottom")
    ax.plot(t, db, color="#1d3557", lw=1.5, label="v5 RMS")
    ax2.plot(td, dn, color="#2a9d8f", lw=1.6, label="v5 density")
    tt = np.arange(0, max(c.end_sec for c in cues), 0.5)
    tg = np.zeros_like(tt)
    for c in cues:
        m = (tt >= c.start_sec) & (tt < c.end_sec)
        tg[m] = c.target_curve(tt[m] - c.start_sec, smooth_sec=1.5)
    ax2.plot(tt, 0.1 + 0.8 * (tg - tg.min()) / max(tg.max() - tg.min(), 1e-9), color="#e63946", lw=1.2, ls="--", label="target arc (scaled)")
    if v4_wav and Path(v4_wav).exists():
        t4, d4 = energy_curve(Path(v4_wav))
        ax.plot(t4, d4, color="#aaaaaa", lw=1.2, label="v4 RMS")
        td4, dn4 = dens(v4_wav)
        ax2.plot(td4, dn4, color="#aaaaaa", lw=1.2, label="v4 density")
    ax.set_ylabel("RMS dBFS")
    ax2.set_ylabel("textural density 0..1")
    ax2.set_xlabel("film seconds")
    ax2.set_xlim(0, max(c.end_sec for c in cues))
    ax.legend(loc="lower left", fontsize=8)
    ax2.legend(loc="upper left", fontsize=8)
    ax.set_title("Whole-film RMS and textural density, v5 against v4 (shaded = planned structure tags)")
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=105)
    plt.close(fig)
    return out_png
