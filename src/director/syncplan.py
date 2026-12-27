"""Place shots under narration units (V6).

``make_units`` turns timed sentences into *units*: a sentence, or the clauses of a long sentence, each with its
span on the chapter timeline. ``segments`` cuts the montage timeline at the quiet moment between units, so a shot
change falls between sentences and the shot under a sentence stays under it. ``assign`` then picks the shots:

1. anchors first, strongest unit first: for each unit the best shots whose match reaches ``min_conf`` (a
   shot for the robes under the robes sentence), so an early weak unit cannot take a later unit's shot
2. context next, in narrative order: shots near the unit's anchor in capture time and similar enough to belong,
   different from what is already used, so the chapter reads in order of time and place
3. a unit with no match at all gets context only and is flagged for the human

The functions are generic over candidate objects; the planner supplies callbacks for match, relevance,
similarity and capture time, which keeps this module free of the planner's types and easy to test.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Generic, List, Optional, Sequence, Tuple, TypeVar

from src.core.models import SentenceSpan
from src.director import sentences as SE
from src.director.sync import Match, Term

C = TypeVar("C")


STRONG_MATCH = 0.6     # a match this good is shown in preference to filler
CONTEXT_MIN_MATCH = 0.25   # filler under a unit that has anchors must still relate to its words


@dataclass
class Unit:
    index: int
    sentence: int
    text: str
    start: float            # chapter timeline seconds when the first word starts
    end: float
    n: int = 1              # shots planned under it
    terms: List[Term] = field(default_factory=list)


@dataclass
class Pick(Generic[C]):
    cand: C
    match: float
    role: str               # "anchor" | "context"
    why: str = ""
    term_pos: float = 0.5   # where in the unit the matched word is (0..1), for placing the shot


@dataclass
class UnitResult(Generic[C]):
    unit: Unit
    picks: List[Pick] = field(default_factory=list)
    confidence: float = 0.0
    needs_review: bool = False
    note: str = ""
    coverage: float = 1.0
    missing: List[str] = field(default_factory=list)
    alternatives: List[str] = field(default_factory=list)


def make_units(spans: Sequence[SentenceSpan], t0: float, max_unit_sec: float = 6.5) -> List[Unit]:
    """Units on the chapter timeline; ``t0`` is the timeline second at which the voiceover starts. A sentence longer
    than ``max_unit_sec`` is split at clause boundaries, the time shared by syllable weight."""
    units: List[Unit] = []
    for s in spans:
        a, b = t0 + s.start_sec, t0 + s.end_sec
        parts = SE.split_clauses(s.text) if (b - a) > max_unit_sec else [s.text]
        if len(parts) == 1:
            units.append(Unit(len(units), s.index, s.text, a, b))
            continue
        w = [sum(0.17 + 0.075 * SE.syllables(x) for x in SE.words_of(p)) for p in parts]
        tot = sum(w) or 1.0
        t = a
        for p, wi in zip(parts, w):
            d = (b - a) * wi / tot
            units.append(Unit(len(units), s.index, p, round(t, 3), round(t + d, 3)))
            t += d
    return units


def segments(units: Sequence[Unit], first: float, last_end: float) -> List[Tuple[float, float]]:
    """Timeline segment of each unit: the first starts at ``first`` (the montage start), the last ends at ``last_end``,
    and each cut falls in the middle of the silence between two units."""
    cuts = [first]
    for u, v in zip(units, units[1:]):
        cuts.append(max(cuts[-1] + 0.2, (u.end + v.start) / 2.0))
    cuts.append(max(last_end, cuts[-1] + 0.2))
    return list(zip(cuts, cuts[1:]))


def shots_for(seconds: float, mean_dur: float, min_dur: float = 1.3, max_dur: float = 8.0) -> int:
    """How many shots a segment of ``seconds`` holds at the given pace."""
    if seconds <= max_dur * 0.95 and seconds <= mean_dur * 1.45:
        return 1
    return max(1, int(round(seconds / mean_dur)))


def assign(units: Sequence[Unit], pool: Sequence[C], match_fn: Callable[[Unit, C], Match], rel_fn: Callable[[C], float],
           sim_fn: Callable[[C, C], float], time_fn: Callable[[C], Optional[float]], min_conf: float, review_below: float,
           must: Sequence[C] = (), term_pos_fn: Optional[Callable[[Unit, str], float]] = None,
           partner_fn: Optional[Callable[[C], Optional[C]]] = None,
           between: Optional[Callable[..., Sequence[C]]] = None,
           moment_fn: Optional[Callable[[C], object]] = None, moment_cap: int = 99, moment_taken: Optional[Dict[object, int]] = None,
           exempt_match: float = 2.0, must_unit_fn: Optional[Callable[[C], Optional[int]]] = None) -> List[UnitResult]:
    """Choose shots for every unit (see the module docstring). ``units[i].n`` is the number of shots wanted.
    Every candidate is used at most once. ``must`` candidates are placed under their best-matching unit regardless of
    the confidence. ``partner_fn(c)`` names a shot that must sit right after ``c`` (a reaction pair: both shots go
    under the same unit, scene first). ``between(free, room, take)`` runs after the anchors are reserved and returns shots to set
    aside (``room`` and ``take`` keep the moment rule) (the planner takes its closing beat there, so the closers cannot steal an anchor)."""
    results = [UnitResult(u) for u in units]
    free = list(pool)
    counts: Dict[object, int] = dict(moment_taken or {})

    def room(c: C, score: float, role: str) -> bool:
        """The moment rule: a moment shows at most ``moment_cap`` times, except for shots the narration asks for
        (a match of ``exempt_match`` or better) and reaction pairs, which do not count."""
        if getattr(c, "extra", False) and role != "anchor":
            return False                       # kept past the cap for its match only
        if moment_fn is None or getattr(c, "pair", None) or (role == "anchor" and score >= exempt_match):
            return True
        return counts.get(moment_fn(c), 0) < moment_cap

    def take(c: C, score: float, role: str) -> None:
        if moment_fn is not None and not (getattr(c, "pair", None) or (role == "anchor" and score >= exempt_match)):
            k = moment_fn(c)
            counts[k] = counts.get(k, 0) + 1

    chosen: List[C] = []
    scores: Dict[Tuple[int, int], Match] = {}

    def m(u: Unit, c: C) -> Match:
        k = (u.index, id(c))
        if k not in scores:
            scores[k] = match_fn(u, c)
        return scores[k]

    def sim_to_chosen(c: C) -> float:
        return max((sim_fn(c, x) for x in chosen), default=0.0)

    # --- must-use shots: under their best unit, whatever the score
    for c in must:
        if c not in free or not units:
            continue
        forced = must_unit_fn(c) if must_unit_fn else None
        u = units[forced] if forced is not None and 0 <= forced < len(units) else max(units, key=lambda u: m(u, c).key)
        res = results[u.index]
        take(c, 0.0, "context")
        res.picks.append(Pick(c, m(u, c).score, "anchor", "human must-use", 0.5))
        u.n = max(u.n, len(res.picks))
        free.remove(c)
        chosen.append(c)

    # --- pass 1a: one anchor per unit, chosen together so a sentence with a unique shot (robes) is not robbed by a
    # sentence with many (harbour): optimal assignment of units to shots on the match score
    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        rows = [u for u in units if u.terms]
        cols = [c for c in free]
        if rows and cols:
            big = 1e6
            cost = np.full((len(rows), len(cols)), big)
            for i, u in enumerate(rows):
                for j, c in enumerate(cols):
                    sc = m(u, c).score
                    if sc >= min_conf and room(c, sc, "anchor"):
                        cost[i, j] = -(m(u, c).key + 0.04 * rel_fn(c))
            ri, ci = linear_sum_assignment(cost)
            for i, j in sorted(zip(ri, ci), key=lambda ij: cost[ij[0], ij[1]]):
                if cost[i, j] >= big / 2:
                    continue
                u, c = rows[i], cols[j]
                partner = partner_fn(c) if partner_fn else None
                if c not in free or (partner is not None and partner not in free):
                    continue
                mt = m(u, c)
                pos = term_pos_fn(u, mt.term) if term_pos_fn else 0.5
                res = results[u.index]
                res.picks.append(Pick(c, mt.score, "anchor", mt.reasons[0] if mt.reasons else "", pos))
                take(c, mt.score, "anchor")
                free.remove(c)
                chosen.append(c)
                if partner is not None:
                    res.picks.append(Pick(partner, m(u, partner).score, "anchor", "reaction pair: the other camera's view of the same moment", pos))
                    free.remove(partner)
                    chosen.append(partner)
    except ImportError:
        pass

    # --- pass 1b: further anchors, strongest unit first
    order = sorted(units, key=lambda u: -max((m(u, c).score for c in free), default=0.0))
    for u in order:
        res = results[u.index]
        strong = sum(1 for c in free if m(u, c).score >= STRONG_MATCH)
        want = max(1, math.ceil(u.n / 2), min(u.n, strong))      # when the footage has the pictures, the unit is filled with them
        have = sum(1 for p in res.picks if p.role == "anchor")
        cands = [c for c in free if m(u, c).score >= min_conf and room(c, m(u, c).score, "anchor")]
        covered: set = {t for p_ in res.picks for t in m(u, p_.cand).terms}

        def anchor_key(c: C) -> float:
            mt = m(u, c)
            new_terms = [t for t in mt.terms if t not in covered]
            novelty = (len(new_terms) / len(mt.terms)) if mt.terms else 1.0   # a second anchor should show something else the line says
            return -(mt.key + 0.04 * rel_fn(c) - 0.25 * sim_to_chosen(c) + 0.15 * novelty)

        ranked = sorted(cands, key=anchor_key)
        for c in ranked:
            if have >= want:
                break
            if covered and not any(t not in covered for t in m(u, c).terms) and m(u, c).terms:
                continue                       # adds nothing the first anchor did not already show
            mt = m(u, c)
            # a second anchor must differ from the first, otherwise it is the same picture twice
            if any(sim_fn(c, p.cand) >= 0.62 for p in res.picks):
                continue
            term = mt.reasons[0] if mt.reasons else ""
            partner = partner_fn(c) if partner_fn else None
            if partner is not None and partner not in free:
                continue          # the pair was broken up already: keep the rest intact
            pos = term_pos_fn(u, mt.term) if term_pos_fn else 0.5
            res.picks.append(Pick(c, mt.score, "anchor", term, pos))
            take(c, mt.score, "anchor")
            free.remove(c)
            chosen.append(c)
            have += 1
            covered.update(mt.terms)
            if partner is not None:
                res.picks.append(Pick(partner, m(u, partner).score, "anchor", "reaction pair: the other camera's view of the same moment", pos))
                free.remove(partner)
                chosen.append(partner)
                have += 1
        res.alternatives = [c.asset.id for c in ranked if c not in [p.cand for p in res.picks]][:4]
        res.unit.n = max(res.unit.n, len(res.picks))

    if between is not None:
        for c in between(list(free), lambda c: room(c, 0.0, "context"), lambda c: take(c, 0.0, "context")):
            if c in free:
                free.remove(c)

    # --- pass 2: context, in narrative order
    anchor_time: List[Optional[float]] = []
    for r in results:
        ts = [time_fn(p.cand) for p in r.picks if p.role == "anchor" and time_fn(p.cand) is not None]
        anchor_time.append(sum(ts) / len(ts) if ts else None)
    prev_t: Optional[float] = None
    for i, r in enumerate(results):
        ref = anchor_time[i]
        if ref is None:
            nxt = next((t for t in anchor_time[i + 1:] if t is not None), None)
            ref = prev_t if prev_t is not None else nxt
        need = r.unit.n - len(r.picks)
        for _ in range(max(0, need)):
            best, best_s = None, -1e9
            has_anchor = anchor_time[i] is not None
            for c in free:
                if not room(c, 0.0, "context"):
                    continue
                if has_anchor and m(r.unit, c).score < CONTEXT_MIN_MATCH:
                    continue          # a shot that has nothing to do with the words does not fill a sentence that has its pictures
                t = time_fn(c)
                prox = 0.0 if (ref is None or t is None) else math.exp(-abs(t - ref) / 1800.0)
                s = 0.30 * rel_fn(c) + 0.40 * prox - 0.55 * sim_to_chosen(c) + 0.60 * m(r.unit, c).key
                if s > best_s:
                    best, best_s = c, s
            if best is None:
                break
            free.remove(best)
            take(best, 0.0, "context")
            chosen.append(best)
            partner = partner_fn(best) if partner_fn else None
            if partner is not None and partner in free:
                free.remove(partner)
                chosen.append(partner)
                r.picks.append(Pick(best, m(r.unit, best).score, "context", "reaction pair: what one camera shot", 0.5))
                r.picks.append(Pick(partner, m(r.unit, partner).score, "context", "reaction pair: the other camera shooting it", 0.5))
                continue
            why = "context: same time and place as the anchor shot" if anchor_time[i] is not None else \
                  ("context: near the neighbouring sentences in time" if ref is not None else "context")
            r.picks.append(Pick(best, m(r.unit, best).score, "context", why))
        if anchor_time[i] is not None:
            prev_t = anchor_time[i]
        elif ref is not None:
            prev_t = ref
        anchors = [p for p in r.picks if p.role == "anchor"]
        r.confidence = max((p.match for p in anchors), default=0.0)
        concrete = any(t.kind in ("thing", "time") for t in r.unit.terms)
        if not r.unit.text:                      # the silent tail after the narration
            r.needs_review = False
        elif not concrete:                       # a line about feeling, not a picture: context shots are right
            r.needs_review = False
            r.note = "abstract line (nothing to show): context shots from the same time and place"
        else:
            r.needs_review = (not anchors) or r.confidence < review_below
            if not anchors:
                r.note = "no shot matched these words; filled from the same time and place"

    # --- order inside each unit: the anchor where its word is spoken, the rest by capture time
    for r in results:
        ctx = sorted((p for p in r.picks if p.role == "context"), key=lambda p: (time_fn(p.cand) or 0.0, p.cand.asset.id))
        anc = sorted((p for p in r.picks if p.role == "anchor"), key=lambda p: p.term_pos)
        pairs = {}
        if partner_fn:
            for pk in r.picks:
                q = partner_fn(pk.cand)
                if q is not None and any(x.cand is q for x in r.picks):
                    pairs[id(pk.cand)] = q
        early = bool(anc) and anc[0].term_pos <= 0.55   # the matched word comes early: show it first, else lead into it
        seq = (anc + ctx) if early else (ctx + anc)
        if pairs:   # a reaction pair stays back to back: scene first, then the person shooting it
            out: List[Pick] = []
            for pk in seq:
                if pk in out or (id(pk.cand) in pairs and getattr(pk.cand, "pair_role", "") == "shooter"):
                    continue          # the shooter follows its scene
                out.append(pk)
                q = pairs.get(id(pk.cand))
                if q is not None:
                    out.extend(x for x in seq if x.cand is q and x not in out)
            seq = out
        r.picks = seq
    return results
