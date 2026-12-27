from src.director import sentences as SE


def test_split_sentences_keeps_abbreviations_and_numbers():
    t = "We met Dr. Smith at 3.5 km. Then it rained! Did we mind? No."
    assert SE.split_sentences(t) == ["We met Dr. Smith at 3.5 km.", "Then it rained!", "Did we mind?", "No."]


def test_split_clauses_merges_short_pieces():
    parts = SE.split_clauses("Behind the mill, ducks wait for old bread, and the boat is pulled onto the stones.")
    assert len(parts) >= 2 and all(len(p.split()) >= 3 for p in parts)
    assert " ".join(parts).replace("  ", " ") == "Behind the mill, ducks wait for old bread, and the boat is pulled onto the stones."


def test_estimated_spans_cover_the_voiceover_in_order():
    sents = ["Seven boats home.", "The ferry was later than usual.", "We stopped at the last of the seven harbours."]
    spans = SE.estimate_spans(sents, 12.0)
    assert spans[0][0] == 0.0 and abs(spans[-1][1] - 12.0) < 1e-6
    assert all(a < b for a, b in spans) and all(spans[i][1] <= spans[i + 1][0] for i in range(2))
    # the longest sentence gets the longest span
    d = [b - a for a, b in spans]
    assert d[2] == max(d)


def test_align_words_reads_sentence_spans_from_asr_stamps():
    sents = ["We landed on the island.", "It was green."]
    words = "we landed on the island it was green".split()
    stamps = [SE.WordStamp(i * 0.4, i * 0.4 + 0.35, w) for i, w in enumerate(words)]
    spans = SE.align_words(sents, stamps)
    assert spans[0] == (0.0, round(4 * 0.4 + 0.35, 3))
    assert spans[1] == (round(5 * 0.4, 3), round(7 * 0.4 + 0.35, 3))


def test_align_words_gives_up_when_the_transcript_does_not_match():
    sents = ["We landed on the island.", "It was green."]
    stamps = [SE.WordStamp(i, i + 0.5, w) for i, w in enumerate("completely different words here".split())]
    assert SE.align_words(sents, stamps) is None


def test_time_sentences_uses_the_estimate_without_audio():
    out = SE.time_sentences("One two three. Four five six seven.", 6.0)
    assert [s.timing_source for s in out] == ["estimate", "estimate"]
    assert out[1].end_sec <= 6.0 + 1e-6
