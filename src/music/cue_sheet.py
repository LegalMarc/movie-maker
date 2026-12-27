"""
Cue sheet model: turns the planned film (sections with absolute times and hints) plus a
per-section musical palette (data from the project manifest) into a list of score cues.

The engine is asset agnostic. Nothing in this module knows a place, a person or a trip fact;
musical intent (caption, bpm, key, energy) arrives as data in ``palette``.

How structure tags become time
------------------------------
ACE-Step has no timeline input. Its only temporal control is the lyrics field: a sequence of
structure tags ([intro], [build], [chorus] ...), each followed by lyric lines. The DiT attends to
the lyric token sequence against the latent time axis, so *the share of lyric lines a section
owns* decides how much of the clip it gets, and the tag decides its character. A bare tag with no
lines gets an arbitrary short slot; padding each tag with a filler line ("...") per
``SEC_PER_LINE`` seconds gave the best arc following in listening probes.
``Cue.lyrics()`` therefore renders every arc segment as its tag
plus ``round(duration / SEC_PER_LINE)`` filler lines. The filler is "..." because words produce
singing (the critic rejects singing).
"""

from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

TAGS = ("intro", "verse", "build", "pre-chorus", "chorus", "drop", "breakdown", "bridge", "outro", "instrumental")
TRANSITIONS = ("crossfade_bars", "hit", "segue")
ENDINGS = ("fade", "stop", "cadence")
SEC_PER_LINE = 4.0
FILLER = "..."
MIN_GEN_SEC = 12.0
MIN_RUN_BARS = 2
TIER_MID, TIER_FULL = 4.2, 7.0
TIER_NAMES = ("sparse", "mid", "full", "peak")
TIER_ORDER = {n: i for i, n in enumerate(TIER_NAMES)}
TIER_TAG = {"sparse": "intro", "mid": "verse", "full": "chorus", "peak": "chorus"}  # structure tag that matches each texture tier
TAIL_SLACK_SEC = 5.0
SLOW_EXTRA_SLACK_SEC = 6.0  # slow, soft cues end their music up to 10 s before the requested length
CADENCE_SLACK_SEC = 2.0  # cue that must end on its own cadence: ask for little slack so the natural end lands near the film end

Span = Tuple[float, float]


# ---------------------------------------------------------------------------------------------
# data classes
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ArcPoint:
    """Start of an arc segment: relative time inside the cue, structure tag, target energy 1..10."""

    rel_time_sec: float
    tag: str
    energy: float


@dataclass
class Section:
    """One planned film section. Times are absolute film seconds."""

    id: str
    kind: str  # cold_open | title | chapter | reprise | end
    start_sec: float
    duration_sec: float
    montage: List[Span] = field(default_factory=list)
    narration: List[Span] = field(default_factory=list)
    breathing: List[Span] = field(default_factory=list)
    map: List[Span] = field(default_factory=list)
    card_sec: Optional[float] = None  # entrance of the title/chapter card; defaults to start

    @property
    def end_sec(self) -> float:
        return self.start_sec + self.duration_sec

    @staticmethod
    def from_dict(d: Mapping) -> "Section":
        def spans(key):
            return [(float(a), float(b)) for a, b in d.get(key, []) or []]

        return Section(
            id=str(d["id"]), kind=str(d["kind"]), start_sec=float(d["start_sec"]),
            duration_sec=float(d["duration_sec"]), montage=spans("montage"),
            narration=spans("narration"), breathing=spans("breathing"), map=spans("map"),
            card_sec=None if d.get("card_sec") is None else float(d["card_sec"]),
        )


@dataclass
class Cue:
    id: str
    start_sec: float
    duration_sec: float
    caption: str
    bpm: float  # an int from the palette; a float after a time-stretch (base_bpm / stretch_ratio)
    keyscale: str
    timesignature: int
    energy: float
    arc: List[ArcPoint]
    transition_in: str = "crossfade_bars"
    crossfade_bars: int = 2
    ending: str = "fade"
    section_ids: List[str] = field(default_factory=list)
    hits: List[float] = field(default_factory=list)  # relative times of card entrances to accent
    lift: bool = False
    requested_bpm: Optional[int] = None
    grid_error_sec: float = 0.0  # bars*bar_sec - duration_sec after BPM fitting
    seeds: List[int] = field(default_factory=list)  # optional pinned candidate seeds from the manifest
    tier_edges: List[float] = field(default_factory=list)  # absolute energy edges between texture tiers (2 or 3); empty = relative to the cue's own range
    cover_strengths: Dict[str, float] = field(default_factory=dict)  # optional per-tier cover strength overrides (lower = further from the sparse base)
    tier_db: Dict[str, float] = field(default_factory=dict)  # optional per-tier level offsets in dB (defaults in assembly.TIER_DB)
    layers: Dict[str, str] = field(default_factory=dict)  # texture captions per tier: sparse / mid / full
    bar_levels: List[float] = field(default_factory=list)  # planned energy per bar (drives the arrangement)
    kinds: List[str] = field(default_factory=list)  # section kinds covered by this cue
    level_bias_db: float = 0.0  # manifest mix hint added to the level plan (e.g. keep the cold open under the finale)
    hits_raw: List[float] = field(default_factory=list)  # relative card entrance times before bar quantisation (a time-stretched cue re-quantises them to its own bar grid)
    base_bpm: Optional[float] = None  # bpm of the render before any time-stretch; None = not stretched
    stretch_ratio: float = 1.0  # new length / cached render length when the cue reuses a stretched render (1.0 = rendered for this length)

    @property
    def bar_sec(self) -> float:
        return self.timesignature * 60.0 / self.bpm

    @property
    def end_sec(self) -> float:
        return self.start_sec + self.duration_sec

    @property
    def bars(self) -> int:
        return max(1, int(round(self.duration_sec / self.bar_sec)))

    def segment_spans(self) -> List[Tuple[float, float, ArcPoint]]:
        out = []
        for i, p in enumerate(self.arc):
            end = self.arc[i + 1].rel_time_sec if i + 1 < len(self.arc) else self.duration_sec
            out.append((p.rel_time_sec, end, p))
        return out

    @property
    def pre_bars(self) -> int:
        """Bars rendered before the cue start. The incoming cue fades in under the outgoing cue's
        last bars and lands its first downbeat exactly on ``start_sec``. Hits and the first cue
        have no pre-roll."""
        if self.transition_in == "crossfade_bars":
            return self.crossfade_bars
        if self.transition_in == "segue":
            return max(self.crossfade_bars, 4)
        return 0

    @property
    def lead_sec(self) -> float:
        return self.pre_bars * self.bar_sec

    def generation_duration(self) -> float:
        """Seconds to request from ACE: pre-roll + cue, in whole bars, plus tail slack. The model
        ends its music 2 to 5 seconds before the requested length (natural cadence then a fade), so
        the slack is at least ``TAIL_SLACK_SEC``."""
        slack = CADENCE_SLACK_SEC if self.ending == "cadence" else TAIL_SLACK_SEC + (SLOW_EXTRA_SLACK_SEC if self.bpm < 90 else 0.0)
        bars = math.ceil(self.duration_sec / self.bar_sec - 1e-6) + self.pre_bars + math.ceil(slack / self.bar_sec)
        return max(MIN_GEN_SEC, round(bars * self.bar_sec, 3))

    def lyrics(self, sec_per_line: float = SEC_PER_LINE, descriptors: bool = False, gen_duration: Optional[float] = None) -> str:
        """Structure-tagged lyrics. Each segment owns lines in proportion to its time."""
        parts = []
        segs = self.segment_spans()
        for i, (a, b, p) in enumerate(segs):
            span = b - a
            if i == len(segs) - 1 and gen_duration:
                span = max(span, gen_duration - a)  # the crossfade tail extends the last segment
            if i == 0:
                span += self.lead_sec  # pre-roll belongs to the opening segment
            n = max(1, int(round(span / sec_per_line)))
            tag = f"[{p.tag}" + (f" - {_descriptor(p.energy, p.tag)}" if descriptors else "") + "]"
            parts.append(tag + "\n" + "\n".join([FILLER] * n))
        return "\n\n".join(parts)

    def target_curve(self, times: Sequence[float], smooth_sec: float = 0.0) -> List[float]:
        """Target energy (1..10) at relative ``times``. Build segments ramp linearly from the
        previous level to their level; other segments hold their level."""
        import numpy as np

        times = np.asarray(times, dtype=float)
        segs = self.segment_spans()
        xs, ys = [], []
        prev = segs[0][2].energy
        for a, b, p in segs:
            if p.tag in ("build", "pre-chorus"):
                xs += [a, b]
                ys += [prev, p.energy]
            else:
                xs += [a, b]
                ys += [p.energy, p.energy]
            prev = p.energy
        # np.interp needs non-decreasing xs; duplicates give a step
        out = np.interp(times, xs, ys)
        if smooth_sec > 0 and len(times) > 2:
            dt = float(np.median(np.diff(times)))
            k = max(1, int(round(smooth_sec / dt)))
            ker = np.ones(k) / k
            pad = np.pad(out, (k, k), mode="edge")
            out = np.convolve(pad, ker, mode="same")[k:-k]
        return out.tolist()

    def arc_prose(self) -> str:
        """Plain-language description of the arc for the caption. In probes the tag lines alone
        barely moved the loudness contour; adding this prose roughly doubled the dynamic range of
        the renders."""
        tags = [p.tag for p in self.arc]
        en = [p.energy for p in self.arc]
        parts = []
        parts.append("opens driving and powerful" if en[0] >= 6.5 else "opens sparse and quiet")
        if any(t in ("build", "pre-chorus") for t in tags):
            parts.append("builds in intensity")
        if any(t in ("chorus", "drop") for t in tags) and max(en) >= 6.5:
            parts.append("reaches a full loud climax")
        if "breakdown" in tags:
            parts.append("then drops back to a sparse quiet passage")
        if tags[-1] == "outro":
            parts.append("and winds down to a gentle ending")
        elif self.ending == "stop":
            parts.append("and ends abruptly on a hit")
        return ", " + ", ".join(parts) + ", strong dynamic contrast"

    # -- arrangement (D36): texture comes from repainting denser captions over a sparse base ------

    def tier_of(self, level: float, lo: Optional[float] = None, hi: Optional[float] = None) -> str:
        """Texture tier of a planned energy level. With ``tier_edges`` the edges are absolute;
        otherwise they sit at 35 % and 70 % of the cue's own range, so every cue has a sparse base
        and denser peaks, whatever its absolute energy. A cue with a flat plan stays on one tier."""
        if self.tier_edges:
            return TIER_NAMES[sum(1 for e in self.tier_edges if level >= e)]
        lo = min(self.bar_levels) if lo is None else lo
        hi = max(self.bar_levels) if hi is None else hi
        if hi - lo < 1.5:
            return "mid" if level >= TIER_MID else "sparse"
        f = (level - lo) / (hi - lo)
        return "full" if f >= 0.70 else "mid" if f >= 0.35 else "sparse"

    def tier_regions(self) -> List[Tuple[float, float, str]]:
        """Bar-quantised [(t0, t1, tier)] covering the cue, runs shorter than MIN_RUN_BARS folded
        into the stronger neighbour so every repaint region is at least two bars."""
        n = len(self.bar_levels) or max(1, int(round(self.duration_sec / self.bar_sec)))
        lv = self.bar_levels or [self.energy] * n
        order = TIER_ORDER
        tiers = [self.tier_of(l) for l in lv]
        runs: List[List] = []
        for i, t in enumerate(tiers):
            if runs and runs[-1][2] == t:
                runs[-1][1] = i + 1
            else:
                runs.append([i, i + 1, t])
        changed = True
        while changed and len(runs) > 1:
            changed = False
            for k, r in enumerate(runs):
                if r[1] - r[0] < MIN_RUN_BARS:
                    nb = [runs[j] for j in (k - 1, k + 1) if 0 <= j < len(runs)]
                    tgt = max(nb, key=lambda q: order[q[2]]) if order[r[2]] < max(order[q[2]] for q in nb) else min(nb, key=lambda q: abs(order[q[2]] - order[r[2]]))
                    if tgt[0] > r[0]:
                        tgt[0] = r[0]
                    else:
                        tgt[1] = r[1]
                    runs.pop(k)
                    # merge equal neighbours
                    j = 0
                    while j + 1 < len(runs):
                        if runs[j][2] == runs[j + 1][2]:
                            runs[j][1] = runs[j + 1][1]
                            runs.pop(j + 1)
                        else:
                            j += 1
                    changed = True
                    break
        return [(round(a * self.bar_sec, 3), round(min(b * self.bar_sec, self.duration_sec), 3), t) for a, b, t in runs]

    def layer_caption(self, tier: str) -> str:
        """Caption for a texture tier: the manifest's `layers` entry, else derived from `caption`."""
        if self.layers.get(tier):
            return self.layers[tier]
        parts = [p.strip() for p in self.caption.split(",") if p.strip()]
        head = ", ".join(parts[:3])
        if tier == "sparse":
            first = parts[0] if parts else "instrument"
            return f"a single {first} playing slow sparse notes and nothing else, extremely sparse, minimal, very quiet, no percussion, no drums, instrumental"
        if tier == "mid":
            return f"{head}, light drums and percussion enter, extra layers joining, building, instrumental"
        if tier == "peak":
            return f"{self.caption}, climactic, maximum intensity, every instrument at full power, soaring, huge"
        return f"{self.caption}, full dense arrangement, every instrument playing together, driving drums, powerful, loud"

    def tier_lyrics(self, tier: str, gen_duration: Optional[float] = None, sec_per_line: float = SEC_PER_LINE) -> str:
        """Lyrics for a whole-cue render at one texture tier: a single structure tag that matches the
        tier, with filler lines for the full length. Using the cue's multi-section tag list for a tier
        render made the sparse base build and the dense covers relax (probe: sparse perc ratio 0.126
        vs 0.055 with an [intro]-only lyric and the 'single instrument' caption)."""
        g = gen_duration or self.generation_duration()
        return f"[{TIER_TAG[tier]}]\n" + "\n".join([FILLER] * max(1, int(round(g / sec_per_line))))

    def arrangement(self) -> Tuple[str, List[Tuple[str, float, float]]]:
        """(base tier, repaint passes). The base render carries the lowest tier present; passes go
        mid first, then full, each repainting the contiguous regions at or above that tier."""
        regions = self.tier_regions()
        order = TIER_ORDER
        base = min((r[2] for r in regions), key=lambda t: order[t])
        passes: List[Tuple[str, float, float]] = []
        for tier in TIER_NAMES[1:]:
            if order[tier] <= order[base]:
                continue
            run = None
            for a, b, t in regions:
                if order[t] >= order[tier]:
                    run = [a, b] if run is None else [run[0], b]
                else:
                    if run:
                        passes.append((tier, run[0], run[1]))
                    run = None
            if run:
                passes.append((tier, run[0], run[1]))
        # a region repainted at 'mid' that is entirely 'full' is repainted again at 'full' over it
        return base, passes

    def params(self) -> dict:
        """Everything that decides what ACE renders for this cue (used in cache hashes)."""
        return {
            "caption": self.caption, "bpm": self.bpm, "keyscale": self.keyscale,
            "timesignature": self.timesignature, "lead_sec": round(self.lead_sec, 3),
            "arc": [(round(p.rel_time_sec, 3), p.tag, round(p.energy, 2)) for p in self.arc],
            "gen_duration": self.generation_duration(),
        }


def _descriptor(energy: float, tag: str) -> str:
    if energy <= 2.5:
        return "sparse, quiet, intimate"
    if energy <= 4.5:
        return "gentle, light"
    if energy <= 6.5:
        return "steady groove"
    if energy <= 8.5:
        return "full, driving"
    return "full ensemble, climactic"


# ---------------------------------------------------------------------------------------------
# keys and bpm
# ---------------------------------------------------------------------------------------------

_NOTE_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def parse_key(key: str) -> Tuple[int, str]:
    """'D minor', 'Am', 'F# Major', 'Bb' -> (pitch class 0..11, 'major'|'minor')."""
    s = key.strip()
    m = re.match(r"^([A-Ga-g])([#b♯♭]?)\s*(.*)$", s)
    if not m:
        raise ValueError(f"cannot parse key {key!r}")
    pc = _NOTE_PC[m.group(1).upper()]
    if m.group(2) in ("#", "♯"):
        pc += 1
    elif m.group(2) in ("b", "♭"):
        pc -= 1
    rest = m.group(3).strip().lower()
    mode = "minor" if rest in ("m", "min", "minor") else "major"
    return pc % 12, mode


def relative_major_pc(key: str) -> int:
    pc, mode = parse_key(key)
    return (pc + 3) % 12 if mode == "minor" else pc


def key_distance(a: str, b: str) -> int:
    """Circle-of-fifths distance between the relative-major tonics. Relative pairs are 0."""
    pa, pb = relative_major_pc(a), relative_major_pc(b)
    fa, fb = (pa * 7) % 12, (pb * 7) % 12
    d = abs(fa - fb)
    return min(d, 12 - d)


def check_key_plan(keys: Sequence[str], lifts: Iterable[int] = (), max_distance: int = 2) -> List[str]:
    """Return a list of problems. Entry ``i`` in ``lifts`` marks cue ``i`` as a deliberate lift:
    it may sit 1 to 3 semitones above cue ``i-1`` (relative-major tonic) instead of obeying the
    circle-of-fifths rule."""
    lifts = set(lifts)
    problems = []
    for i in range(1, len(keys)):
        d = key_distance(keys[i - 1], keys[i])
        if i in lifts:
            up = (relative_major_pc(keys[i]) - relative_major_pc(keys[i - 1])) % 12
            if not (1 <= up <= 3 or d == 0):
                problems.append(f"cue {i}: lift {keys[i-1]} -> {keys[i]} is {up} semitones up, want 1..3")
        elif d > max_distance:
            problems.append(f"cue {i}: {keys[i-1]} -> {keys[i]} is {d} fifths apart (max {max_distance})")
    return problems


_SIMPLE_RATIOS = ((1, 1), (2, 1), (3, 2), (4, 3))


def bpm_ratio_ok(a: float, b: float, tol: float = 0.03) -> bool:
    lo, hi = sorted((float(a), float(b)))
    r = hi / lo
    return any(abs(r - n / d) <= tol * (n / d) for n, d in _SIMPLE_RATIOS)


def check_bpm_plan(cues: Sequence[Cue]) -> List[str]:
    """Consecutive cues must share a BPM or a simple ratio, unless the second is a hit/segue entry."""
    problems = []
    for i in range(1, len(cues)):
        a, b = cues[i - 1], cues[i]
        if b.transition_in in ("hit", "segue"):
            continue
        if not bpm_ratio_ok(a.bpm, b.bpm):
            problems.append(f"cue {b.id}: {a.bpm} -> {b.bpm} bpm is not a simple ratio and the entry is a crossfade")
    return problems


def fit_bpm_to_bars(duration_sec: float, bpm: int, beats: int = 4, tol: float = 0.04) -> Tuple[int, float]:
    """Pick an integer bpm within ``tol`` of ``bpm`` that makes the cue an integer number of bars.
    Returns (bpm, bars*bar_sec - duration_sec). Ties go to the bpm nearest the request."""
    best = None
    lo, hi = int(math.floor(bpm * (1 - tol))), int(math.ceil(bpm * (1 + tol)))
    for b in range(lo, hi + 1):
        bar = beats * 60.0 / b
        bars = max(1, round(duration_sec / bar))
        err = bars * bar - duration_sec
        key = (round(abs(err), 3), abs(b - bpm))
        if best is None or key < best[0]:
            best = (key, b, err)
    return best[1], best[2]


# ---------------------------------------------------------------------------------------------
# energy plan and arc construction
# ---------------------------------------------------------------------------------------------


def _clip(x: float, lo: float = 1.0, hi: float = 10.0) -> float:
    return max(lo, min(hi, x))


def _overlap(a: Span, b: Span) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


Level = Tuple[float, float, float, float]  # (t0, t1, level at t0, level at t1), absolute seconds


def _section_levels(sec: Section, e: float, peak: float, bar_sec: float, shape: Optional[str] = None) -> List[Level]:
    """Energy plan for one section as piecewise-linear [(t0, t1, l0, l1)] in absolute time.

    chapter: map = entrance level, narration = sparse groove under the voice, gaps in the montage
    lift, a breathing window peaks (preceded by a one-to-two bar ramp so the music builds into
    it), the closing beat resolves.
    cold_open: a held driving level, a ramp, then the peak to the end.
    reprise: ramps to the peak and holds.  title: a soft, spare level.  end: resolution to 1.
    """
    s0, s1 = sec.start_sec, sec.end_sec
    d = sec.duration_sec
    kind = shape or sec.kind
    if kind == "cold_open":
        m = (e + peak) / 2.0
        return [(s0, s0 + 0.20 * d, e, e), (s0 + 0.20 * d, s0 + 0.28 * d, e, m), (s0 + 0.28 * d, s0 + 0.52 * d, m, m),
                (s0 + 0.52 * d, s0 + 0.60 * d, m, peak), (s0 + 0.60 * d, s1, peak, peak)]
    if kind == "reprise":
        # entry step, a middle step, then the climax: two steps up, each at least two bars at 100 bpm
        m = e + (peak - e) / 2.0
        return [(s0, s0 + 0.26 * d, e, e), (s0 + 0.26 * d, s0 + 0.30 * d, e, m), (s0 + 0.30 * d, s0 + 0.52 * d, m, m),
                (s0 + 0.52 * d, s0 + 0.56 * d, m, peak), (s0 + 0.56 * d, s1, peak, peak)]
    if kind == "title":
        return [(s0, s1, e, e)]
    if kind == "end":
        return [(s0, s0 + 0.25 * d, e, e), (s0 + 0.25 * d, s1, e, 1.5)]
    # chapter
    montage = sec.montage or [(s0 + (sec.map[-1][1] - s0 if sec.map else 0.0), s1)]
    m0 = min(a for a, _ in montage)
    m1 = max(b for _, b in montage)
    narr_lvl, gap_lvl, close_lvl = _clip(e - 1.0), e, _clip(e - 2.0)
    cuts = {s0, s1, m0, m1}
    for sp in list(sec.narration) + list(sec.breathing):
        cuts.update(x for x in sp if s0 <= x <= s1)
    pts = sorted(cuts)
    flat: List[Tuple[float, float, float]] = []
    for a, b in zip(pts, pts[1:]):
        if b - a < 1e-6:
            continue
        mid = (a + b) / 2
        if mid < m0:
            lvl = _clip(e - 0.5)
        elif mid >= m1:
            lvl = close_lvl
        elif any(sp[0] <= mid < sp[1] for sp in sec.breathing):
            lvl = peak
        elif any(sp[0] <= mid < sp[1] for sp in sec.narration):
            lvl = narr_lvl
        else:
            lvl = gap_lvl
        if flat and abs(flat[-1][2] - lvl) < 1e-6:
            flat[-1] = (flat[-1][0], b, lvl)
        else:
            flat.append((a, b, lvl))
    out: List[Level] = []
    for i, (a, b, lvl) in enumerate(flat):
        prev = flat[i - 1][2] if i else lvl
        if lvl - prev >= 1.5 and i:
            avail = (a - flat[i - 1][0]) / bar_sec
            if avail >= 4.0:      # two-step build: ramp to a middle plateau, hold two bars, ramp to the peak
                mid = (prev + lvl) / 2.0
                t0 = a - 4 * bar_sec
                out[-1] = (out[-1][0], t0, out[-1][2], out[-1][3])
                out += [(t0, t0 + bar_sec, prev, mid), (t0 + bar_sec, a - bar_sec, mid, mid), (a - bar_sec, a, mid, lvl)]
            elif avail >= 2.5:    # short build: ramp, hold, ramp in two bars each side
                mid = (prev + lvl) / 2.0
                t0 = a - 2 * bar_sec
                out[-1] = (out[-1][0], t0, out[-1][2], out[-1][3])
                out += [(t0, t0 + bar_sec, prev, mid), (t0 + bar_sec, a, mid, lvl)]
            else:
                ramp = min(1.5 * bar_sec, (b - a) * 0.6, avail * bar_sec - 1e-6)
                if ramp > 0.1:
                    out[-1] = (out[-1][0], a - ramp, out[-1][2], out[-1][3])
                    out.append((a - ramp, a, prev, lvl))
        out.append((a, b, lvl, lvl))
    return out


def _tag_for_bar(i: int, lv: Sequence[float], peak: float, ending: str) -> str:
    n = len(lv)
    cur = lv[i]
    ahead1 = lv[min(i + 1, n - 1)] - cur
    ahead2 = lv[min(i + 2, n - 1)] - cur
    if i == 0:
        return "chorus" if cur >= 7.5 else "intro"
    if i < n - 1 and (ahead1 >= 0.8 or ahead2 >= 1.4):
        return "build" if lv[min(i + 2, n - 1)] >= 5.5 else "pre-chorus"
    prev = lv[i - 1]
    if cur >= peak - 0.75 and cur >= 6.5:
        return "drop" if cur - prev >= 3.0 else "chorus"
    if max(lv[max(0, i - 4):i]) - cur >= 1.8:
        return "breakdown"
    return "verse"


def build_arc_levels(
    cue_sections: Sequence[Section],
    entries: Sequence[Mapping],
    cue_start: float,
    cue_duration: float,
    bar_sec: float,
    ending: str,
) -> List[ArcPoint]:
    """Energy plan -> bar-quantised, tag-labelled arc (every segment starts on a bar line)."""
    levels: List[Level] = []
    for sec, ent in zip(cue_sections, entries):
        e = float(ent.get("energy", 5))
        peak = float(ent.get("peak", _clip(e + 3)))
        levels += _section_levels(sec, e, peak, bar_sec, ent.get("shape"))
    nbars = max(1, int(round(cue_duration / bar_sec)))
    peak_all = max(float(ent.get("peak", _clip(float(ent.get("energy", 5)) + 3))) for ent in entries)

    def level_at(rel: float) -> float:
        t = cue_start + rel
        for a, b, l0, l1 in levels:
            if a - 1e-6 <= t < b + 1e-9:
                return l0 + (l1 - l0) * ((t - a) / (b - a) if b > a else 0.0)
        return levels[-1][3]

    lv = []
    for i in range(nbars):
        a, b = i * bar_sec, min((i + 1) * bar_sec, cue_duration)
        n = 8
        lv.append(sum(level_at(a + (b - a) * (k + 0.5) / n) for k in range(n)) / n)
    tags = [_tag_for_bar(i, lv, peak_all, ending) for i in range(nbars)]
    # runs of one tag; split a run whose level drifts by 1.2 or more from the run's first bar
    runs: List[List] = []
    for i, (tg, l) in enumerate(zip(tags, lv)):
        ramp = tg in ("build", "pre-chorus")
        if runs and runs[-1][2] == tg and (ramp or tg in ("breakdown", "outro") or abs(l - runs[-1][3]) < 1.2):
            runs[-1][1] = i + 1
            runs[-1][4].append(l)
        else:
            runs.append([i, i + 1, tg, l, [l]])
    # ACE cannot resolve one-bar sections: fold runs shorter than MIN_RUN_BARS into a neighbour
    while len(runs) > 1:
        short = next((k for k, r in enumerate(runs) if r[1] - r[0] < MIN_RUN_BARS), None)
        if short is None:
            break
        r = runs[short]
        mean = lambda q: sum(q[4]) / len(q[4])
        if short == 0:
            tgt = runs[1]
        elif short == len(runs) - 1:
            tgt = runs[short - 1]
        else:
            tgt = min((runs[short - 1], runs[short + 1]), key=lambda q: abs(mean(q) - mean(r)))
        if tgt[0] > r[0]:  # merge forward
            tgt[0] = r[0]
            tgt[4] = r[4] + tgt[4]
        else:
            tgt[1] = r[1]
            tgt[4] = tgt[4] + r[4]
        runs.pop(short)
    # the closing run of a cue that fades or cadences is the outro when it sits below the cue's body
    if ending in ("fade", "cadence") and len(runs) > 1:
        last = runs[-1]
        body_max = max(max(r[4]) for r in runs[:-1])
        if sum(last[4]) / len(last[4]) <= body_max - 1.0 and last[2] in ("verse", "breakdown"):
            last[2] = "outro"
    arc: List[ArcPoint] = []
    for b0, b1, tg, _, ls in runs:
        en = max(ls) if tg in ("build", "pre-chorus") else sum(ls) / len(ls)  # builds carry the level they climb to
        arc.append(ArcPoint(round(b0 * bar_sec, 3), tg, round(_clip(en), 2)))
    return arc, lv


def build_arc(*a, **k) -> List[ArcPoint]:
    """Arc only (see ``build_arc_levels``)."""
    return build_arc_levels(*a, **k)[0]


# ---------------------------------------------------------------------------------------------
# palette lookup and cue building
# ---------------------------------------------------------------------------------------------

_DEFAULT_TRANSITION = {"cold_open": "crossfade_bars", "title": "hit", "chapter": "crossfade_bars", "reprise": "crossfade_bars", "end": "crossfade_bars"}


REL_DECIMALS = 6  # microseconds: times inside a cue are rounded to this so a cue does not depend on where it sits in the film


def _rel_sections(secs: Sequence[Section], origin: float) -> List[Section]:
    """Copies of ``secs`` with every time measured from ``origin`` and rounded to ``REL_DECIMALS``. Absolute film
    times carry float noise that depends on how far into the film a cue sits (30.000000000000004 against 30.0);
    left alone it flips ``round(bars)`` at a half bar and rounding of arc energies, so moving an earlier chapter
    changed the hashes of every later cue (P9). Relative, rounded times are the same wherever the cue sits."""
    def r(x: float) -> float:
        return round(x - origin, REL_DECIMALS)

    def spans(v):
        return [(r(a), r(b)) for a, b in v]

    return [dataclasses.replace(
        s, start_sec=r(s.start_sec), duration_sec=round(s.duration_sec, REL_DECIMALS), montage=spans(s.montage), narration=spans(s.narration),
        breathing=spans(s.breathing), map=spans(s.map), card_sec=None if s.card_sec is None else r(s.card_sec)) for s in secs]


def _entry_for(sec: Section, palette: Mapping) -> dict:
    """palette: {'defaults': {...}, 'sections': {id_or_kind: {...}}} or the sections mapping itself."""
    sections = palette.get("sections", palette) if isinstance(palette, Mapping) else {}
    defaults = palette.get("defaults", {}) if isinstance(palette, Mapping) else {}
    ent = {}
    ent.update(defaults)
    if sec.kind in sections:
        ent.update(sections[sec.kind])
    if sec.id in sections:
        ent.update(sections[sec.id])
    return ent


def build_cue_sheet(sections: Sequence[Mapping | Section], palette: Mapping, fit_bpm: bool = False) -> List[Cue]:
    """Generic cue sheet from planned sections and the manifest palette.

    Consecutive sections that share a palette ``group`` become one cue. Cue start/duration come from
    the plan; with ``fit_bpm`` the integer BPM is nudged (within 4 percent) so the cue is a whole number of bars,
    and every arc segment boundary sits on a bar line from the cue start. Card entrances become
    ``hits`` quantised to the nearest bar line."""
    secs = [s if isinstance(s, Section) else Section.from_dict(s) for s in sections]
    secs.sort(key=lambda s: s.start_sec)
    entries = [_entry_for(s, palette) for s in secs]
    groups: List[List[int]] = []
    for i, ent in enumerate(entries):
        g = ent.get("group")
        if groups and g and entries[groups[-1][0]].get("group") == g:
            groups[-1].append(i)
        else:
            groups.append([i])
    cues: List[Cue] = []
    for idxs in groups:
        cs = [secs[i] for i in idxs]
        ce = [entries[i] for i in idxs]
        first = ce[0]
        for need in ("caption", "bpm", "key"):
            if not first.get(need):
                raise KeyError(f"palette entry for {cs[0].id!r} (kind {cs[0].kind!r}) has no {need!r}; the first section of a cue carries it")
        start, end = cs[0].start_sec, cs[-1].end_sec
        dur = round(end - start, REL_DECIMALS)
        beats = int(first.get("timesignature", 4))
        req_bpm = int(first["bpm"])
        bpm, err = fit_bpm_to_bars(dur, req_bpm, beats) if fit_bpm and not first.get("lock_bpm") else (req_bpm, 0.0)
        bar = beats * 60.0 / bpm
        ending = first.get("ending") if len(ce) == 1 else ce[-1].get("ending", first.get("ending"))
        ending = ending or ("cadence" if cs[-1].kind == "end" else "fade")
        arc, bar_lv = build_arc_levels(_rel_sections(cs, start), ce, 0.0, dur, bar, ending)
        hits, hits_raw = [], []
        for s in cs:
            if s.kind not in ("title", "chapter"):
                continue
            c = s.card_sec if s.card_sec is not None else s.start_sec
            rel = round(c - start, REL_DECIMALS)
            if rel > 0.2:
                hits.append(round(round(rel / bar) * bar, 3))
                hits_raw.append(round(rel, 3))
            elif s is cs[0] and first.get("hit_on_entry", s.kind == "title"):
                hits.append(0.0)  # accent the downbeat on the card entrance
                hits_raw.append(0.0)
        cue_id = first.get("cue_id") or "+".join(s.id for s in cs)
        cue = Cue(
            id=str(cue_id), start_sec=start, duration_sec=dur, caption=str(first["caption"]), bpm=bpm,
            keyscale=str(first["key"]), timesignature=beats,
            energy=sum(float(e.get("energy", 5)) for e in ce) / len(ce), arc=arc,
            transition_in=first.get("transition_in") or _DEFAULT_TRANSITION.get(cs[0].kind, "crossfade_bars"),
            crossfade_bars=int(first.get("crossfade_bars", 2)), ending=ending,
            section_ids=[s.id for s in cs], hits=hits, hits_raw=hits_raw, lift=bool(first.get("lift", False)),
            requested_bpm=req_bpm, grid_error_sec=round(err, 3),
            level_bias_db=float(first.get("level_bias_db", 0.0)), layers=dict(first.get("layers") or {}), tier_db={k: float(v) for k, v in (first.get("tier_db") or {}).items()},
            cover_strengths={k: float(v) for k, v in (first.get("cover_strengths") or {}).items()}, tier_edges=[float(v) for v in (first.get("tier_edges") or [])],
            bar_levels=[round(v, 3) for v in bar_lv], kinds=[x.kind for x in cs],
            seeds=[int(x) for x in (first.get("seeds") or ([] if first.get("seed") is None else [first["seed"]]))],
        )
        cues.append(cue)
    return cues


def validate_cue_sheet(cues: Sequence[Cue]) -> List[str]:
    """Plan-level checks: contiguous coverage, key plan, bpm plan, bar-aligned tags."""
    problems = []
    for a, b in zip(cues, cues[1:]):
        if abs(a.end_sec - b.start_sec) > 1e-3:
            problems.append(f"gap or overlap between {a.id} and {b.id}")
    problems += check_key_plan([c.keyscale for c in cues], lifts=[i for i, c in enumerate(cues) if c.lift])
    problems += check_bpm_plan(cues)
    for c in cues:
        for p in c.arc:
            k = p.rel_time_sec / c.bar_sec
            if abs(k - round(k)) > 0.01:
                problems.append(f"{c.id}: tag {p.tag}@{p.rel_time_sec} is off the bar grid")
    return problems
