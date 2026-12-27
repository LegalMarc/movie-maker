"""Narration-picture sync: which shot belongs under which words (V6).

A narration unit (a sentence or, for long sentences, a clause) is reduced to *terms*: content words with
a stem, a weight and a kind (thing, time of day, people). Each term is looked for in a shot's tags
(``curate.tags.ShotTags``) and earns evidence in 0..1 from the strongest of:

* a Vision label that contains the term ("robes" in the label "bathrobe")
* OCR or caption text that contains it, allowing one typo for longer words
* a semantic neighbour: the term and a strong label (or caption word) are close in a word embedding
  (Apple NaturalLanguage, offline; skipped when unavailable)

Time of day words (morning, evening, dinner) are checked against the capture hour, and people words
(we, the two principals, couple) against the number of recurring faces in the frame.

The unit's match is a noisy-OR of the terms, so one specific hit (a robe) is enough and several hits
beat one. The score is the confidence recorded on the shot; under ``review_below`` a spot is flagged for
the human, and under ``min_confidence`` no shot is claimed to match at all.

The module knows nothing about any project: it sees strings and tag dictionaries.
"""

from __future__ import annotations

import logging
import math
import re
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from src.curate.tags import ShotTags

logger = logging.getLogger(__name__)

STOP = set("""a about above after again all also am an and any are as at be because been before being below between both but by
can could did do does doing down during each few for from further had has have having he her here hers herself him himself his
how i if in into is it its itself just me more most my myself no nor not now of off on once only or other our ours ourselves out
over own same she should so some such than that the their theirs them themselves then there these they this those through to too
under until up very was we were what when where which while who whom why will with would you your yours yourself s t d ll m re ve
us got get gets one two three four five six seven eight nine ten yes obviously honestly still even much many little long
began become became sits sit stood stand found find came come went go going made make took take let looked look""".split())
# words that read like content but carry no picture
WEAK = set("""day days time times year years hour hours way thing things bit lot first last next back there somewhere
sunlight dappled golden hour glow dust motes light shadows shadow warm soft hand hands grip fingers palm view beside near inside outside across around along behind lowered raised gone stood hours minutes story promise promised says heavier feels feel sounds looked looks good great old young big small nice fine best real whole sure right wrong little perfectly pretty quite really actually""".split())

EXPECTED_RANK_W = 0.3   # weight of an imagined visual in the ranking score (a spoken noun weighs 1.0)
EXPECTED_W = 0.8   # weight of a term inferred from the line rather than spoken in it
COLOR = set("blue green red yellow pink purple orange white black gray grey dark pale golden gold silver brown bright".split())
TIME_WORDS = {  # word -> (hour from, hour to) on a 24 h clock
    "morning": (5, 12), "breakfast": (6, 11), "noon": (11, 14), "lunch": (11.5, 15), "afternoon": (12, 18),
    "evening": (17, 22), "dinner": (18, 23), "supper": (18, 23), "sunset": (17, 21), "night": (20, 24),
    "dusk": (17, 21), "dawn": (4.5, 8), "sunrise": (5, 9),
}
PEOPLE_COUPLE = {"we", "us", "our", "couple", "together", "both"}
PEOPLE_SELF = {"i", "me", "my", "myself"}


@lru_cache(maxsize=None)    # a pure function of a small vocabulary, called some 10 million times in one plan
def stem(w: str) -> str:
    """A light stemmer: plural, past and gerund endings, enough to meet a label word halfway."""
    w = w.lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("es") and w[:-2].endswith(("s", "x", "z", "ch", "sh", "o")):
        return w[:-2]
    for suf in ("ingly", "edly", "ing", "ed"):
        if len(w) - len(suf) >= 3 and w.endswith(suf):
            base = w[: -len(suf)]
            if len(base) > 2 and base[-1] == base[-2] and base[-1] not in "lsz":
                base = base[:-1]
            return base
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


# --------------------------------------------------------------------- semantics

class Semantic:
    """Word closeness from Apple's on-device English word embedding. Disabled quietly when unavailable."""

    def __init__(self) -> None:
        self._emb = None
        self._ok = False
        self._cache: Dict[Tuple[str, str], float] = {}
        self._known: Dict[str, bool] = {}
        self._lock = threading.Lock()
        try:
            import objc
            objc.loadBundle("NaturalLanguage", globals(), bundle_path="/System/Library/Frameworks/NaturalLanguage.framework")
            self._emb = globals()["NLEmbedding"].wordEmbeddingForLanguage_("en")
            self._ok = self._emb is not None
        except Exception:
            self._ok = False

    @property
    def available(self) -> bool:
        return self._ok

    def knows(self, w: str) -> bool:
        if not self._ok:
            return False
        try:
            return self._known[w]
        except KeyError:
            self._known[w] = known = bool(self._emb.containsString_(w))   # asked millions of times for a few thousand words
            return known

    def distance(self, a: str, b: str) -> float:
        """Cosine distance 0..2 (2 when either word is unknown). Related words sit under about 1.0."""
        if not self._ok or a == b:
            return 0.0 if a == b else 2.0
        k = (a, b) if a < b else (b, a)
        with self._lock:
            if k in self._cache:
                return self._cache[k]
        try:
            d = float(self._emb.distanceBetweenString_andString_distanceType_(a, b, 0))
        except Exception:
            d = 2.0
        with self._lock:
            self._cache[k] = d
        return d

    def closeness(self, a: str, b: str) -> float:
        """0..1: 1 for the same word, falling to 0 at distance 1.05."""
        if a == b:
            return 1.0
        d = self.distance(a, b)
        return float(max(0.0, min(1.0, (1.05 - d) / 0.30)))


_semantic: Optional[Semantic] = None


def semantic() -> Semantic:
    global _semantic
    if _semantic is None:
        _semantic = Semantic()
    return _semantic


# ------------------------------------------------------------------------ terms

@dataclass
class Term:
    word: str
    stem: str
    weight: float = 1.0
    kind: str = "thing"   # thing | time | couple | self
    imagined: bool = False   # inferred from the line (expected visuals), not spoken in it


def terms_of(text: str, names: Sequence[str] = (), expand: bool = True) -> List[Term]:
    """Content terms of a unit of narration. ``names`` (the cast) become person terms. With ``expand`` the cached expected
    visuals of the line (``director.concepts``) join as lower-weight terms."""
    cast = {n.lower() for n in names}
    out: List[Term] = []
    seen = set()
    for m in re.finditer(r"[A-Za-zÀ-ÿ]+(?:['’][a-z]+)?", text):
        raw = m.group(0)
        w = raw.lower().replace("’", "'")
        if "'" in w:
            w = w.split("'")[0]
        if not w or w in seen:
            continue
        if w in cast:
            seen.add(w)
            out.append(Term(w, w, 0.0, "name"))
            continue
        if w in TIME_WORDS:
            seen.add(w)
            out.append(Term(w, w, 0.9, "time"))
        elif w in PEOPLE_COUPLE:
            seen.add(w)
            out.append(Term(w, w, 0.0, "couple"))
        elif w in PEOPLE_SELF:
            seen.add(w)
            out.append(Term(w, w, 0.0, "self"))
        elif w in STOP or w in WEAK or len(w) < 3:
            continue
        else:
            seen.add(w)
            out.append(Term(w, stem(w), 0.35 if w in COLOR else (1.0 if raw[0].islower() or m.start() == 0 else 0.6), "thing"))
    spoken = [t for t in out if t.kind == "thing"]
    if expand and len(spoken) >= 2:   # a line with next to nothing to show gets no imagined pictures
        from src.director import concepts
        have = {t.stem for t in out}
        for w in concepts.expected_visuals(text):
            st = stem(w)
            if st not in have and w not in STOP and w not in WEAK and w not in COLOR and len(w) >= 3:
                have.add(st)
                out.append(Term(w, st, EXPECTED_W, "thing", True))
    return out


# --------------------------------------------------------------------- evidence

def _typo_in(word: str, text_words: Iterable[str]) -> bool:
    """True when ``word`` (>= 6 letters) is within one edit of a word of the text (for noisy OCR)."""
    if len(word) < 6:
        return False
    for t in text_words:
        if abs(len(t) - len(word)) > 1 or len(t) < 5:
            continue
        if t[:3] != word[:3] and t[-3:] != word[-3:]:
            continue
        if _edit1(word, t):
            return True
    return False


def _edit1(a: str, b: str) -> bool:
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    if len(a) == len(b):
        return a[i + 1:] == b[i + 1:]
    if len(a) > len(b):
        a, b = b, a
    return a[i:] == b[i + 1:]


def term_evidence(term: Term, tags: ShotTags, sem: Optional[Semantic] = None) -> Tuple[float, str]:
    """Evidence 0..1 that ``term`` is visible in the shot, with a short reason ("" when none)."""
    best, why = 0.0, ""
    s = term.stem
    # lexical: a label whose words contain the term (robes ~ bathrobe)
    for label, conf in tags.label_words.items():
        for tok in label.split():
            tk = stem(tok)
            hit = tk == s or (len(s) >= 4 and tok.endswith(s) and tok != s) or (len(s) >= 5 and (tok.startswith(s) or (len(tk) >= 5 and term.word.startswith(tk))))
            if hit:
                ev = min(1.0, 0.50 + 0.9 * min(conf, 0.55))
                if ev > best:
                    best, why = ev, f'label "{label}" {conf:.2f}'
    # text: OCR and caption
    cap_words = [stem(w) for w in re.findall(r"[a-zà-ÿ]+", tags.caption.lower())]
    ocr_words = [w for w in re.findall(r"[a-zà-ÿ]+", tags.ocr.lower())]
    if s in cap_words or (len(s) >= 5 and any(w.startswith(s) or w.endswith(s) for w in cap_words)):
        if 0.92 > best:
            best, why = 0.92, "caption mentions it"
    if ocr_words and (term.word in ocr_words or (len(s) >= 5 and any(w.startswith(s) for w in ocr_words)) or _typo_in(term.word, ocr_words)):
        if 1.0 > best:
            best, why = 1.0, f'text in the frame ("{term.word}")'
    # semantic neighbours of the strongest labels and the caption words
    if sem is not None and sem.available and best < 0.8 and sem.knows(term.word):
        cands = [(w.split()[-1], c) for w, c in sorted(tags.label_words.items(), key=lambda kv: -kv[1])[:6] if c >= 0.30]
        cands += [(w, 0.7) for w in cap_words if w not in STOP and len(w) >= 4][:12]
        for w, c in cands:
            if not sem.knows(w):
                continue
            cl = sem.closeness(term.word, w)
            ev = 0.55 * cl * min(1.0, 0.5 + c)
            if ev > best and cl >= 0.5:
                best, why = ev, f'"{term.word}" is close to "{w}"'
    return best, why


def _hour_in(h: Optional[float], lo: float, hi: float) -> bool:
    if h is None:
        return False
    return lo <= h < hi or (hi > 24 and (h >= lo or h < hi - 24))


@dataclass
class Match:
    score: float
    reasons: List[str] = field(default_factory=list)
    term: str = ""       # the narration word that carries the match
    terms: List[str] = field(default_factory=list)   # the strongest matched words, best first
    rank: float = -1.0   # unsaturated ranking score: rarity weighted share of the unit's words the shot shows (-1: use score)

    @property
    def key(self) -> float:
        return self.score if self.rank < 0 else self.rank


def match_unit(terms: Sequence[Term], tags: ShotTags, sem: Optional[Semantic] = None,
               idf: Optional[Dict[str, float]] = None) -> Match:
    """Match of a narration unit against one shot: the strongest term plus a damped bonus for further hits. ``idf`` (term stem -> 0.4..1.4) down-weights terms that
    nearly every shot of the chapter would match."""
    reasons: List[Tuple[float, str, str]] = []
    rnum = rden = 0.0
    for t in terms:
        ev, why = 0.0, ""
        w = t.weight
        if t.kind == "thing":
            ev, why = term_evidence(t, tags, sem)
            w *= (idf or {}).get(t.stem, 1.0) ** 2     # a rare concrete noun (rainbow) pulls much harder than a common one (street)
        elif t.kind == "time":
            lo, hi = TIME_WORDS[t.word]
            if _hour_in(tags.hour, lo, hi):
                ev, why = 0.55, f'taken at {tags.hour:04.1f} h ("{t.word}")'
            elif t.word in tags.label_words or any(t.word in l for l in tags.label_words):
                ev, why = 0.5, f'label "{t.word}"'
            if t.word in ("night", "dinner", "supper", "dusk", "evening") and tags.luma and tags.luma < 70 and ev:
                ev = min(0.7, ev + 0.1)
        elif t.kind in ("couple", "name"):
            if tags.principals >= 2 or (tags.faces >= 2 and tags.principals >= 1):
                ev, why, w = 0.55, "both of them are in frame", 0.5
            elif tags.principals == 1 and t.kind == "name":
                ev, why, w = 0.45, "a recurring person is in frame", 0.5
        elif t.kind == "self":
            if tags.principals >= 1:
                ev, why, w = 0.30, "a recurring person is in frame", 0.35
        if t.kind in ("thing", "time") and t.weight > 0:
            rw = (t.weight if t.weight >= 0.9 else EXPECTED_RANK_W) * ((idf or {}).get(t.stem, 1.0) ** 2 if t.kind == "thing" else 1.0)
            rnum += rw * ev
            rden += rw
        if ev > 0 and w > 0:
            p = min(0.9, ev * min(w, 1.7) * 0.9)
            reasons.append((p, why, t.word))
    reasons.sort(reverse=True)
    ps = [r[0] for r in reasons]
    score = 1.0 - math.exp(-sum(ps) / 1.6)   # one specific hit is evidence (0.5), several agreeing hits are convincing (0.8 and up)
    return Match(round(score, 4), [f"{r[2]}: {r[1]}" for r in reasons[:3]], reasons[0][2] if reasons else "", [r[2] for r in reasons[:4]], round(rnum / rden, 4) if rden > 0 else 0.0)


def idf_for(unit_terms: Sequence[Term], all_tags: Sequence[ShotTags], sem: Optional[Semantic] = None) -> Dict[str, float]:
    """How informative each term is across the chapter's candidate shots: a term every shot matches says little."""
    n = max(1, len(all_tags))
    out: Dict[str, float] = {}
    for t in unit_terms:
        if t.kind != "thing":
            continue
        df = sum(1 for tg in all_tags if term_evidence(t, tg, sem)[0] >= 0.5)
        out[t.stem] = 0.3 if df == 0 else float(max(0.45, min(1.3, 1.3 - 1.2 * (df / n))))   # a word nothing shows (arrived) carries no weight
    return out


def best_matches(terms: Sequence[Term], candidates: Dict[str, ShotTags], sem: Optional[Semantic] = None,
                 top: int = 5) -> List[Tuple[str, Match]]:
    idf = idf_for(terms, list(candidates.values()), sem)
    ranked = [(aid, match_unit(terms, tg, sem, idf)) for aid, tg in candidates.items()]
    ranked.sort(key=lambda x: -x[1].score)
    return ranked[:top]


def term_coverage(terms: Sequence[Term], shown: Sequence[ShotTags], pool: Sequence[ShotTags], sem: Optional[Semantic] = None,
                  idf: Optional[Dict[str, float]] = None, seen: float = 0.5) -> Tuple[float, List[str], List[str]]:
    """How much of what a unit says is visible in the shots under it.

    Only concrete spoken terms count (not the imagined visuals, not generic words with idf under 0.6), weighted by how rare
    they are. A term is *showable* when some shot of the chapter's pool shows it, *covered* when a shot under the unit does.
    Returns (coverage over showable terms, uncovered showable terms, terms no shot anywhere shows)."""
    idf = idf or {}
    key = [t for t in terms if t.kind == "thing" and not t.imagined and t.weight >= 0.6 and idf.get(t.stem, 1.0) >= 0.6]
    num = den = 0.0
    missing: List[str] = []
    unshowable: List[str] = []
    for t in key:
        w = idf.get(t.stem, 1.0) ** 2
        if max((term_evidence(t, tg, sem)[0] for tg in pool), default=0.0) < seen:
            unshowable.append(t.word)
            continue
        den += w
        if max((term_evidence(t, tg, sem)[0] for tg in shown), default=0.0) >= seen:
            num += w
        else:
            missing.append(t.word)
    return (num / den if den > 0 else 1.0), missing, unshowable
