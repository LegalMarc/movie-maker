from dataclasses import dataclass

from src.editorial import alignment as A


@dataclass
class W:
    start: float
    end: float
    text: str


def words(texts, step=0.5, t0=0.0):
    return [W(t0 + i * step, t0 + (i + 1) * step - 0.05, t) for i, t in enumerate(texts)]


def test_split_sentences_handles_abbreviations_and_quotes():
    s = A.split_sentences('We met Dr. Silva at St. Peter. "It was nice." Then we left.')
    assert s == ["We met Dr. Silva at St. Peter.", '"It was nice."', "Then we left."]
    assert A.split_sentences("") == []
    assert A.split_sentences("No full stop") == ["No full stop"]


def test_norm_spells_numbers_and_strips_diacritics():
    assert A.norm("São") == "sao"
    assert A.norm("50") == "fifty"
    assert A.norm("2026,") == "twentytwentysix"


def test_align_matches_fuzzy_and_numbers():
    script = "Forty years old. The harbour woke up".split()
    heard = "50 years old the harbor woke up".split()
    pairing = A.align(script, heard)
    assert pairing == [0, 1, 2, 3, 4, 5, 6]


def test_align_survives_a_dropped_and_an_extra_word():
    script = "we landed on the island".split()
    heard = "um we landed the island".split()
    p = A.align(script, heard)
    assert p[0] == 1 and p[1] == 2 and p[2] is None and p[3] == 3 and p[4] == 4


def test_align_narration_times_sentences_with_offset_and_flags_mismatch():
    script = "We landed on Ilha Verde today. Then we ate."
    heard = words("we landed on Elya Verde today then we ate".split())
    out = A.align_narration(script, heard, offset=10.0)
    assert [s.text for s in out] == ["We landed on Ilha Verde today.", "Then we ate."]
    assert out[0].start == 10.0 and out[1].end > out[1].start
    assert out[1].start > out[0].end - 0.01
    bad = [w for w in out[0].words if not w.ok]
    assert [(w.text, w.heard) for w in bad] == [("Ilha", "Elya")]
    assert out[0].match_ratio < 1 and out[1].match_ratio == 1.0


def test_respelling_is_recorded_per_word_when_token_counts_match():
    out = A.align_narration("Alex and I.", words(["Alec", "and", "I"]), respell=lambda s: s.replace("Alex", "Allex"))
    assert out[0].spoken_text == "Allex and I."
    assert out[0].words[0].spoken == "Allex"


def test_unaligned_words_get_interpolated_times():
    out = A.align_narration("a b c d e f", words(["a", "b", "e", "f"]))
    w = out[0].words
    assert w[2].start >= w[1].end - 1e-6 and w[3].end <= w[4].start + 1e-6
    assert all(x.end >= x.start for x in w)


def test_numbers_spelled_out_in_the_script_are_not_flagged_when_heard_as_digits():
    out = A.align_narration("It opened in the fourteen hundreds and turned a profit in fifteen forty-six.",
                            words("it opened in the 1400s and turned a profit in 1546".split()))
    assert all(w.ok for w in out[0].words)
    out = A.align_narration("We counted fifteen boats.", words("we counted fifty boats".split()))
    assert [w.text for w in out[0].words if not w.ok] == ["fifteen"], "no digits heard: a real mismatch stays flagged"
