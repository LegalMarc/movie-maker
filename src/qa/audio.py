"""Sound checks on the decoded master: clicks, dialogue over narration, loudness by section, narration against the bed.

The master is decoded once to 48 kHz stereo float (``decode_audio``). Every check is a function of that array and the
timeline, so tests use short synthetic signals. Thresholds were calibrated on the v6 master.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, sosfilt

from src.audio.loudness import k_weight
from src.qa.results import CheckResult, verdict
from src.qa.timeline import Narration, Timeline

try:
    from src.render.transitions import FFMPEG
except Exception:  # pragma: no cover
    FFMPEG = "ffmpeg"

SR = 48000

# ------------------------------------------------------------------ clicks (check 4)
CLICK_HP_HZ = 16000.0        # a click is broadband, music is not: above 16 kHz a score and a voice are quiet, so an isolated
CLICK_HP_ORDER = 6           # spike stands out. Tried 4, 5, 8, 12, 14, 18 and 20 kHz on v6 (see the report): 3 to 5 kHz finds
                             # hundreds of notes and consonants; 18 and 20 kHz find more but depend on the encoder's low-pass.
CLICK_CTX_SEC = 0.025        # local reference: RMS of the band over +-25 ms ...
CLICK_GAP_SEC = 0.002        # ... leaving out +-2 ms around the candidate
CLICK_MAX_SEC = 0.005        # a click is shorter than this (burst above a quarter of its peak)
CLICK_WARN_RATIO = 80.0      # band peak over local RMS. v6 has four events at 80 or more; a -26 dBFS spike reads 40 to 400
CLICK_FAIL_RATIO = 250.0
CLICK_FAIL_PEAK = 0.03       # and at least -30 dBFS in the band to fail
CLICK_MIN_PEAK = 0.003       # under -50 dBFS in the band is inaudible
CLICK_MID_LO, CLICK_MID_HI = 1000.0, 8000.0
CLICK_MID_GUARD = 20.0       # a transient that also stands out 20 times in 1 to 8 kHz is a note or a hit, not a click
CLICK_BLOCK_SEC = 30.0
CLICK_EDGE_SEC = 0.02        # the first and last 20 ms of the file: the signal starting is not a click

# ------------------------------------------------------------------ dialogue (check 5)
DIALOGUE_FAIL_SEC = 0.25
DIALOGUE_WARN_SEC = 0.05

# ------------------------------------------------------------------ loudness (check 6)
SECTION_WARN_LU = 6.0        # short-term loudness of a section against the programme
SECTION_FAIL_LU = 9.0
END_FADE_SEC = 2.5          # the final fade-out (2 s) and a little margin, left out of the end section
NARRATION_MIN_ABOVE_BED_LU = 1.0   # a sentence quieter than the open music bed by less than this is flagged
NARRATION_SILENT_LUFS = -50.0


def decode_audio(master: Path, sr: int = SR) -> np.ndarray:
    """The master's audio as an (n, 2) float32 array at ``sr``."""
    r = subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-i", str(master), "-vn", "-f", "f32le", "-ac", "2", "-ar", str(sr), "-"],
                       capture_output=True)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(f"cannot decode the audio of {master}: {r.stderr.decode(errors='replace')[-300:]}")
    return np.frombuffer(r.stdout, dtype=np.float32).reshape(-1, 2)


# ===================================================================== clicks

@dataclass
class Click:
    t: float
    ratio: float            # peak over local RMS in the high band
    peak: float             # high-band peak amplitude
    mid_ratio: float        # the same measure in 1 to 8 kHz
    channel: int

    @property
    def severe(self) -> bool:
        return self.ratio >= CLICK_FAIL_RATIO and self.peak >= CLICK_FAIL_PEAK


def _local_ref(power_cumsum: np.ndarray, idx: np.ndarray, ctx: int, gap: int) -> np.ndarray:
    n = len(power_cumsum) - 1
    lo, hi = np.clip(idx - ctx, 0, n), np.clip(idx + ctx + 1, 0, n)
    clo, chi = np.clip(idx - gap, 0, n), np.clip(idx + gap + 1, 0, n)
    cnt = np.maximum((hi - lo) - (chi - clo), 1)
    return np.sqrt(np.maximum((power_cumsum[hi] - power_cumsum[lo]) - (power_cumsum[chi] - power_cumsum[clo]), 0.0) / cnt)


def _burst_sec(a: np.ndarray, i: int, sr: int) -> float:
    """Length of the stretch around sample i where the (0.25 ms peak-held) envelope stays above a quarter of its peak."""
    hold = max(int(0.00025 * sr), 1)
    lo, hi = max(i - int(0.01 * sr), 0), min(i + int(0.01 * sr), len(a))
    env = maximum_filter1d(a[lo:hi], size=hold)
    thr = 0.25 * a[i]
    c = i - lo
    s = c
    while s > 0 and env[s - 1] > thr:
        s -= 1
    e = c
    while e < len(env) - 1 and env[e + 1] > thr:
        e += 1
    return (e - s + 1) / sr


def detect_clicks(x: np.ndarray, sr: int = SR, warn_ratio: float = CLICK_WARN_RATIO) -> List[Click]:
    """Isolated, very short spikes in the high band that no note or hit explains.

    Per channel: high-pass at 16 kHz, take the sample peak of the filtered signal against the RMS of the band over
    +-25 ms (leaving out +-2 ms), keep local maxima above ``warn_ratio``, drop those with a burst longer than 5 ms
    (cymbals, sibilants) and those that also stand out in 1 to 8 kHz (a note onset or a hit; a click laid over music
    barely moves that band). The signal is processed in 30 s blocks with filter run-in, so memory stays small."""
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[:, None]
    hp = butter(CLICK_HP_ORDER, CLICK_HP_HZ, "highpass", fs=sr, output="sos")
    mid = butter(4, [CLICK_MID_LO, CLICK_MID_HI], "bandpass", fs=sr, output="sos")
    block, runin = int(CLICK_BLOCK_SEC * sr), int(0.4 * sr)
    ctx, gap, half = int(CLICK_CTX_SEC * sr), int(CLICK_GAP_SEC * sr), int(0.001 * sr)
    out: List[Click] = []
    n = x.shape[0]
    for ch in range(x.shape[1]):
        for core0 in range(0, n, block):
            core1 = min(core0 + block, n)
            lo, hi = max(core0 - runin, 0), min(core1 + runin, n)
            seg = x[lo:hi, ch].astype(np.float64)
            v = sosfilt(hp, seg)
            a = np.abs(v)
            pk = maximum_filter1d(a, size=2 * int(0.0005 * sr) + 1)
            cand = np.nonzero((a == pk) & (a >= CLICK_MIN_PEAK))[0]
            edge = int(CLICK_EDGE_SEC * sr)
            cand = cand[(cand + lo >= max(core0, edge)) & (cand + lo < min(core1, n - edge))]
            if cand.size == 0:
                continue
            c = np.concatenate([[0.0], np.cumsum(v * v)])
            ref = _local_ref(c, cand, ctx, gap) + 1e-9
            ratio = a[cand] / ref
            sel = ratio >= warn_ratio
            keep, keep_ratio = cand[sel], ratio[sel]
            if keep.size == 0:
                continue
            m = sosfilt(mid, seg)
            ma = np.abs(m)
            mc = np.concatenate([[0.0], np.cumsum(m * m)])
            mref = _local_ref(mc, keep, ctx, gap) + 1e-9
            for i, r, mr_ref in zip(keep, keep_ratio, mref):
                mid_ratio = float(ma[max(i - half, 0):i + half + 1].max() / mr_ref)
                if _burst_sec(a, int(i), sr) > CLICK_MAX_SEC:
                    continue
                click = Click((lo + int(i)) / sr, float(r), float(a[i]), mid_ratio, ch)
                if click.severe or mid_ratio < CLICK_MID_GUARD:
                    out.append(click)
    out.sort(key=lambda k: k.t)
    merged: List[Click] = []
    for k in out:   # the same event in both channels
        if merged and k.t - merged[-1].t < 0.003:
            if k.ratio > merged[-1].ratio:
                merged[-1] = k
        else:
            merged.append(k)
    return merged


def where(tl: Optional[Timeline], t: float, tol: float = 0.02) -> str:
    """What the timeline puts at time t (a narration sentence end or start, a cut), for the click report."""
    if tl is None:
        return ""
    marks = [(n.end, f"end of narration {n.chapter_id} sentence {n.index}") for n in tl.narration]
    marks += [(n.start, f"start of narration {n.chapter_id} sentence {n.index}") for n in tl.narration]
    marks += [(s.start, f"cut to {s.clip_id}") for s in tl.shots]
    near = [(abs(t - m), label) for m, label in marks if abs(t - m) <= tol]
    return f", at the {min(near)[1]}" if near else ""


def check_clicks(clicks: Sequence[Click], duration: float, name: str = "clicks", tl: Optional[Timeline] = None) -> CheckResult:
    fails = [(f"click at {c.t:.3f} s (peak {c.peak:.3f}, {c.ratio:.0f}x the local level{where(tl, c.t)})", [c.t]) for c in clicks if c.severe]
    warns = [(f"possible click at {c.t:.3f} s ({c.ratio:.0f}x the local level{where(tl, c.t)})", [c.t]) for c in clicks if not c.severe]
    res = verdict(name, fails, warns, f"no isolated high-band spike in {duration:.0f} s of audio", events=len(clicks))
    res.data["events"] = [{"t": round(c.t, 3), "ratio": round(c.ratio, 1), "peak": round(c.peak, 4), "mid_ratio": round(c.mid_ratio, 1)} for c in clicks]
    return res


# ================================================================ dialogue over narration

def narration_dialogue_overlap(narration: Sequence[Narration], dialogue: Sequence[Tuple[float, float, str]]) -> List[Tuple[str, float, float, str]]:
    """(clip id, overlap seconds, time of the first overlap, the sentence) for each dialogue clip that narration talks over."""
    out = []
    for a, b, clip in dialogue:
        total, first, text = 0.0, None, ""
        for n in narration:
            ov = min(b, n.end) - max(a, n.start)
            if ov > 0:
                total += ov
                if first is None:
                    first, text = max(a, n.start), n.text
        if total > 0:
            out.append((clip, total, first, text))
    return out


def check_dialogue_overlap(tl: Timeline, name: str = "dialogue over narration") -> CheckResult:
    over = narration_dialogue_overlap(tl.narration, tl.dialogue)
    fails = [(f"{clip}: narration speaks over the clip's own voice for {sec:.2f} s from {t:.1f} s ({text[:40]!r})", [t])
             for clip, sec, t, text in over if sec > DIALOGUE_FAIL_SEC]
    warns = [(f"{clip}: {sec:.2f} s of narration overlaps the clip's voice at {t:.1f} s", [t])
             for clip, sec, t, _ in over if DIALOGUE_WARN_SEC < sec <= DIALOGUE_FAIL_SEC]
    return verdict(name, fails, warns, f"{len(tl.dialogue)} dialogue clip(s) against {len(tl.narration)} narration sentence(s), no overlap",
                   dialogue_clips=len(tl.dialogue), sentences=len(tl.narration))


# ======================================================================= loudness

@dataclass
class LoudnessSeries:
    """K-weighted mean-square power per 100 ms block (summed over channels) and the figures built from it."""
    block_power: np.ndarray
    hop: float = 0.1

    @classmethod
    def of(cls, x: np.ndarray, sr: int = SR) -> "LoudnessSeries":
        hop = int(0.1 * sr)
        n = (x.shape[0] // hop) * hop
        y = k_weight(np.asarray(x[:n], dtype=np.float64))
        p = (y * y).reshape(n // hop, hop, -1).mean(axis=1).sum(axis=1)
        return cls(p)

    @staticmethod
    def lufs(power) -> np.ndarray:
        return -0.691 + 10.0 * np.log10(np.maximum(power, 1e-12))

    def window(self, a: float, b: float, win_sec: float) -> np.ndarray:
        """Loudness (LUFS) of windows of ``win_sec`` that lie inside [a, b], hop 0.1 s."""
        w = int(round(win_sec / self.hop))
        i0, i1 = max(int(np.ceil(a / self.hop - 1e-9)), 0), min(int(np.floor(b / self.hop + 1e-9)), len(self.block_power))
        if i1 - i0 < w:
            return np.array([])
        c = np.concatenate([[0.0], np.cumsum(self.block_power)])
        starts = np.arange(i0, i1 - w + 1)
        return self.lufs((c[starts + w] - c[starts]) / w)

    def integrated(self) -> float:
        """BS.1770 gated programme loudness."""
        z = self.window(0.0, len(self.block_power) * self.hop, 0.4)
        z = z[z > -70.0]
        if z.size == 0:
            return float("-inf")
        mean_power = lambda v: float(np.mean(10 ** ((v + 0.691) / 10)))
        rel = -0.691 + 10 * np.log10(mean_power(z)) - 10.0
        z = z[z > max(rel, -70.0)]
        return float(-0.691 + 10 * np.log10(mean_power(z))) if z.size else float("-inf")


def section_loudness(ls: LoudnessSeries, a: float, b: float) -> Optional[float]:
    """Median short-term (3 s) loudness over the section; the momentary (0.4 s) median for a section under 3 s."""
    vals = ls.window(a, b, 3.0)
    if vals.size == 0:
        vals = ls.window(a, b, 0.4)
    vals = vals[vals > -70.0]
    return float(np.median(vals)) if vals.size else None


def check_section_loudness(tl: Timeline, ls: LoudnessSeries, name: str = "section loudness") -> CheckResult:
    prog = ls.integrated()
    fails, warns, rows = [], [], []
    for sec in tl.sections:
        if sec["kind"] == "title":
            continue   # a 4.5 s card on a sparse score: not a section to balance
        a, b = float(sec["start_sec"]), float(sec["start_sec"]) + float(sec["duration_sec"])
        if sec["kind"] == "end":
            b -= END_FADE_SEC   # the film fades out here by design
        v = section_loudness(ls, a, b)
        if v is None:
            continue
        diff = v - prog
        rows.append({"section": sec["id"], "start": round(a, 1), "lufs": round(v, 1), "vs_programme": round(diff, 1)})
        item = (f"{sec['id']} ({a:.0f} to {b:.0f} s) is {v:.1f} LUFS short-term, {diff:+.1f} LU from the programme", [a])
        if abs(diff) > SECTION_FAIL_LU:
            fails.append(item)
        elif abs(diff) > SECTION_WARN_LU:
            warns.append(item)
    res = verdict(name, fails, warns, f"{len(rows)} sections within {SECTION_WARN_LU:g} LU of the programme ({prog:.1f} LUFS)",
                  programme_lufs=round(prog, 2), sections=rows)
    return res


def bed_windows(tl: Timeline, chapter_id: str) -> List[Tuple[float, float]]:
    """Stretches of a chapter where only the music bed plays: the map before the narration and the time after it."""
    sents = [n for n in tl.narration if n.chapter_id == chapter_id]
    if not sents or chapter_id not in tl.chapters:
        return []
    c0, c1 = tl.chapters[chapter_id]
    first, last = min(n.start for n in sents), max(n.end for n in sents)
    wins = [(c0 + 0.3, first - 0.3), (last + 1.5, c1 - 0.5)]
    return [(a, b) for a, b in wins if b - a >= 0.8]


def check_narration_level(tl: Timeline, ls: LoudnessSeries, min_above_bed: float = NARRATION_MIN_ABOVE_BED_LU,
                          name: str = "narration level") -> CheckResult:
    """Each narration sentence against the music bed of its chapter, both read from the master.

    The stems are not kept, so the bed is the master's momentary level in the music-only stretches of the same chapter
    (before the narration starts and after it ends, outside any featured dialogue). That bed is not ducked, so the figure
    is conservative: under the narration the mix lowers the music further."""
    fails, warns, rows = [], [], []
    skipped = 0
    for cid in tl.chapters:
        wins = [w for w in bed_windows(tl, cid)]
        excl = [(a - 0.5, b + 0.5) for a, b, _ in tl.dialogue]
        vals: List[float] = []
        for a, b in wins:
            v = ls.window(a, b, 0.4)
            if v.size:
                t = a + np.arange(v.size) * ls.hop
                ok = np.array([not any(e0 <= tt + 0.4 and tt <= e1 for e0, e1 in excl) for tt in t])
                vals += [float(z) for z in v[ok] if z > -70.0]
        bed = float(np.median(vals)) if len(vals) >= 3 else None
        for n in [n for n in tl.narration if n.chapter_id == cid]:
            v = ls.window(n.start, n.end, 0.4)
            v = v[v > -70.0] if v.size else v
            if v.size == 0:
                if n.end - n.start >= 0.4:
                    fails.append((f"{cid} sentence {n.index} ({n.start:.1f} s) has no sound", [n.start]))
                continue
            lvl = float(np.median(v))
            if lvl < NARRATION_SILENT_LUFS:
                fails.append((f"{cid} sentence {n.index} at {n.start:.1f} s is silent ({lvl:.0f} LUFS)", [n.start]))
                continue
            if bed is None:
                skipped += 1
                continue
            rows.append({"chapter": cid, "sentence": n.index, "start": round(n.start, 1), "level": round(lvl, 1),
                         "bed": round(bed, 1), "above_bed": round(lvl - bed, 1)})
            if lvl - bed < min_above_bed:
                warns.append((f"{cid} sentence {n.index} at {n.start:.1f} s is {lvl - bed:+.1f} LU against the music bed ({lvl:.1f} against {bed:.1f} LUFS)", [n.start]))
    worst_row = min(rows, key=lambda r: r["above_bed"]) if rows else None
    ok = (f"{len(rows)} sentences, all at least {min_above_bed:g} LU above the music bed (lowest {worst_row['above_bed']:+.1f} LU at {worst_row['start']} s)"
          if worst_row else "no narration to judge")
    if skipped:
        ok += f"; {skipped} sentence(s) had no music-only stretch to compare with"
    return verdict(name, fails, warns, ok, sentences=rows)
