from dataclasses import dataclass, field
from typing import List

from src.director import dialogue as D


@dataclass
class W_:
    start: float
    end: float
    text: str
    prob: float = 0.95


@dataclass
class Seg_:
    words: List[W_]
    avg_logprob: float = -0.2
    no_speech_prob: float = 0.02
    confident: bool = True


@dataclass
class Tr_:
    segments: List[Seg_]
    language: str = "en"


def words(spec, t0=0.0, gap=0.08):
    out, t = [], t0
    for w, d in spec:
        out.append(W_(round(t, 3), round(t + d, 3), w))
        t += d + gap
    return out


def test_trim_never_cuts_a_word_and_stays_clear_of_neighbours():
    ws = [D.W(w.start, w.end, w.text) for w in words([("Look,", 0.3), ("the", 0.2), ("last", 0.3), ("boat", 0.3), ("leaves", 0.3), ("early?", 0.5)])]
    a, b = D.trim_on_words(ws, 1, 4)   # the middle words only
    assert a <= ws[1].start and b >= ws[4].end            # no word is cut
    assert a >= ws[0].end + D.MIN_GAP_TO_NEIGHBOUR - 1e-9 # does not reach into the previous word
    assert b <= ws[5].start - D.MIN_GAP_TO_NEIGHBOUR + 1e-9


def test_trim_at_the_clip_edges_stays_inside_the_file():
    ws = [D.W(0.05, 0.4, "Hello"), D.W(0.5, 0.9, "there")]
    a, b = D.trim_on_words(ws, 0, 1, source_len=1.0)
    assert a == 0.0 and b <= 1.0 and b >= 0.9


def test_sentence_units_split_at_terminal_punctuation_and_long_pauses():
    ws = [D.W(0, .3, "I"), D.W(.4, .8, "agree."), D.W(.9, 1.3, "Really"), D.W(3.0, 3.4, "yes")]
    assert D.sentence_units(ws) == [[0, 1], [2], [3]]


def test_candidates_are_complete_sentences_trimmed_on_word_boundaries():
    ws = words([("Look,", .3), ("does", .2), ("the", .3), ("last", .3), ("ferry", .3), ("leave", .4), ("early?", .5),
                ("I", .15), ("think", .3), ("soup", .3), ("and", .2), ("bread", .4), ("will", .2), ("be", .2), ("the", .15), ("best", .3), ("of", .2), ("the", .15), ("island.", .5)])
    ws[6].text, ws[-1].text = "early?", "island."
    tr = Tr_([Seg_(ws)])
    c = D.candidates_from_transcript("clip.mov", tr, source_len=9.0, script_terms=["ferry", "island"])
    assert c
    best = c[0]
    assert best.text.endswith(("early?", "island.")) and best.text.startswith(("Look,", "I"))
    first_w, last_w = best.words[0], best.words[-1]
    assert best.start <= first_w.start and best.end >= last_w.end
    # the in point lies in a gap or at the file start, never inside a word
    for w in ws:
        assert not (w.start + 1e-6 < best.start < w.end - 1e-6) and not (w.start + 1e-6 < best.end < w.end - 1e-6)


def test_fragments_and_fillers_do_not_earn_a_place():
    ws = words([("Yeah.", .3), ("Oh.", .2), ("Mm.", .2)])
    assert D.candidates_from_transcript("c", Tr_([Seg_(ws)]), 5.0, min_words=2, min_sec=0.5) == [] or \
        all(x.score < 0.55 for x in D.candidates_from_transcript("c", Tr_([Seg_(ws)]), 5.0, min_words=2, min_sec=0.5))


def test_hallucinated_segments_are_skipped():
    ws = words([("Thank", .3), ("you", .3), ("for", .2), ("watching", .4), ("everyone", .5), ("today.", .5)])
    tr = Tr_([Seg_(ws, confident=False)])
    assert D.candidates_from_transcript("c", tr, 8.0) == []


def test_other_language_is_discounted_and_private_lines_stay_out():
    ws = words([("Eu", .2), ("gosto", .3), ("muito", .3), ("desta", .3), ("praia", .4), ("bonita.", .5)])
    pt = D.candidates_from_transcript("c", Tr_([Seg_(ws)], language="pt"), 8.0, min_words=5, min_sec=1.5)
    en = D.candidates_from_transcript("c", Tr_([Seg_(ws)], language="en"), 8.0, min_words=5, min_sec=1.5)
    assert en and pt and en[0].score > pt[0].score
    rude = words([("Stop", .3), ("the", .2), ("car", .4), ("I", .2), ("need", .3), ("to", .1), ("pee", .3), ("very", .3), ("soon.", .4)])
    assert D.candidates_from_transcript("c", Tr_([Seg_(rude)]), 9.0)[0].score < 0.4


def test_selection_keeps_the_best_per_clip_and_caps_chapters():
    mk = lambda a, ch, s: D.DialogueCandidate(a, 0, 4, "t", [], s, chapter=ch)
    cands = [mk("a", "c1", .9), mk("a", "c1", .7), mk("b", "c1", .8), mk("c", "c1", .75), mk("d", "c1", .74), mk("e", "c2", .6), mk("f", "c2", .4)]
    sel = D.select(cands, max_total=10, max_per_chapter=3, min_score=0.55)
    assert [c.asset_id for c in sel] == ["a", "b", "c", "e"]


def test_asr_misspellings_of_the_cast_are_corrected():
    assert D.fix_names("Wait, John, what? Ellen said so.", ["John", "Ellen"], ["Jon", "Elin"]) == "Wait, Jon, what? Elin said so."
