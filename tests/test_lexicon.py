"""Pronunciation lexicon: respell matching, migration, detection, IPA respelling, scan."""

import shutil

import pytest
import yaml

from src.voice.detect import detect_candidates
from src.voice.lexicon import Entry, Lexicon
from src.voice.phonetics import WiktionaryIPA, parse_wiktionary_ipa, respellings_from_ipa


def _lex(*entries):
    return Lexicon(entries=list(entries))


def test_respell_whole_word_only_and_case_preserving():
    lex = _lex(Entry("Elin", respelling="Eelin", status="approved"))
    assert lex.respell("Thank you, Elin. Elin smiled.") == "Thank you, Eelin. Eelin smiled."
    assert lex.respell("ELIN!") == "EELIN!"
    assert lex.respell("elin") == "eelin"
    assert lex.respell("Elinsky and Akelin") == "Elinsky and Akelin"
    assert lex.respell("Elin's day") == "Eelin's day"


def test_respell_phrase_longest_first_beats_single_word():
    lex = _lex(
        Entry("Sete", respelling="Set", status="approved"),
        Entry("Sete Verdades", respelling="Set vayrdahdsh", status="approved"),
    )
    assert lex.respell("Sete Verdades is a village. Sete is seven.") == "Set vayrdahdsh is a village. Set is seven."
    assert lex.respell("sete   verdades") == "set vayrdahdsh"


def test_respell_multiword_matches_across_whitespace_and_lowercase():
    lex = _lex(Entry("Sete Verdades", respelling="Set vayrdahdsh", status="approved"))
    assert lex.respell("near sete  verdades today") == "near set vayrdahdsh today"
    assert lex.respell("SETE VERDADES") == "SET VAYRDAHDSH"


def test_status_controls_what_applies():
    e = [Entry("A", respelling="Ay", status="approved"), Entry("B", respelling="Bee", status="needs_review"),
         Entry("C", respelling="See", status="rejected"), Entry("D", respelling="Dee", status="auto")]
    lex = _lex(*e)
    assert lex.respell("A B C D") == "Ay B C Dee"
    assert lex.respell("A B C D", include_unreviewed=True) == "Ay Bee C Dee"


def test_respell_empty_lexicon_is_identity():
    assert _lex().respell("Hello Elin") == "Hello Elin"


def test_upsert_never_replaces_approved():
    lex = _lex(Entry("Elin", respelling="Eelin", status="approved"))
    lex.upsert(Entry("Elin", respelling="Ellen", status="needs_review"))
    assert lex.get("elin").respelling == "Eelin"


def test_invalid_status_rejected():
    with pytest.raises(ValueError):
        Entry("x", status="maybe")


def test_save_load_round_trip(tmp_path):
    lex = Lexicon(tmp_path / "lexicon.yaml", languages=["pt-pt"])
    lex.upsert(Entry("Sete Verdades", "pt-pt", "sˈɛtɨ", "Set vayrdahdsh", ["Set vayr dodge"], "needs_review", "espeak", "n"))
    lex.save()
    again = Lexicon.load(tmp_path)
    assert again.languages == ["pt-pt"]
    e = again.get("Sete Verdades")
    assert (e.ipa, e.respelling, e.alternatives, e.status, e.source) == ("sˈɛtɨ", "Set vayrdahdsh", ["Set vayr dodge"], "needs_review", "espeak")


def test_manifest_pronunciations_migrate_as_approved(tmp_path):
    (tmp_path / "story.yaml").write_text(yaml.safe_dump({"title": "t", "pronunciations": {"Elin": "Eelin"}}))
    lex = Lexicon.load(tmp_path)
    e = lex.get("Elin")
    assert (e.respelling, e.status, e.source) == ("Eelin", "approved", "manifest")
    assert lex.respell("Hi Elin") == "Hi Eelin"
    lex.save()
    assert (tmp_path / "lexicon.yaml").exists()


def test_lexicon_yaml_wins_over_manifest_map(tmp_path):
    (tmp_path / "story.yaml").write_text(yaml.safe_dump({"title": "t", "pronunciations": {"Elin": "Eelin"}}))
    (tmp_path / "lexicon.yaml").write_text(yaml.safe_dump({"entries": [{"word": "Elin", "respelling": "Ehlin", "status": "approved"}]}))
    assert Lexicon.load(tmp_path).respell("Elin") == "Ehlin"


# ---------------------------------------------------------------- detection

TEXT = ("We landed in São Vicente. By evening Jon and I walked to Ribeira Brava harbour. "
        "Sete Verdades is a crater. The Pico do Facho was in cloud. Then lunch, and a slow train to London.")


def test_detect_finds_foreign_names_and_not_english():
    words = {c.word: c for c in detect_candidates([TEXT])}
    assert "São Vicente" in words
    assert "Pico do Facho" in words
    assert "Sete Verdades" in words
    assert "Ribeira Brava" in words
    assert not any(w in words for w in ("Then", "We", "By", "The", "Jon"))
    assert words["São Vicente"].language_guess == "pt"
    assert words["Pico do Facho"].language_guess == "pt"


def test_detect_propagates_dominant_language_to_bare_names():
    words = {c.word: c for c in detect_candidates([TEXT])}
    assert words["Ribeira Brava"].language_guess == "pt"  # no spelling evidence of its own


def test_detect_counts_occurrences_and_skips_known():
    t = "Elin laughed. Then Elin left. Elin's coat."
    c = {x.word: x for x in detect_candidates([t])}
    assert c["Elin"].occurrences == 3
    assert detect_candidates([t], skip=["Elin"]) == []


def test_detect_other_languages_without_lists():
    c = {x.word: x.language_guess for x in detect_candidates(["We ate at Plaza de Armas, near Zürich and Düsseldorf. Jalapeño was spicy."])}
    assert c["Jalapeño"] == "es"
    assert c["Zürich"] == "de"
    assert c["Düsseldorf"] == "de"


def test_detect_nothing_in_plain_english():
    assert detect_candidates(["The harbour woke up. We drove for twelve kilometres and ate ice cream."]) == []


# ---------------------------------------------------------------- IPA to respelling

def test_ipa_mapping_portuguese_matches_a_reader_hint():
    alts = respellings_from_ipa("sˈɛtɨ vˌeɾədˈadɨʃ", "pt-pt")
    assert alts[0] == "set vayr dahdsh"       # unstressed final vowel dropped, final -s as sh
    assert "set vayrdahdsh" in alts and "set vayr dodge" in alts           # an English reader's approximation
    assert all(not a.endswith("s") for a in alts)  # no trailing s
    assert all("uh" not in a.split()[0] for a in alts)  # no extra vowel on "Sete"


def test_ipa_mapping_portuguese_nasal_and_diphthong():
    assert respellings_from_ipa("sɐ̃ʊ̃ miɡˈɛl", "pt")[0] == "sow mee gel"


def test_ipa_mapping_spanish():
    assert respellings_from_ipa("seβˈiʎa", "es")[0] == "say bee lyah"
    assert respellings_from_ipa("θˌaɾaɣˈoθa", "es")[0] == "thah rah goh thah"


def test_ipa_mapping_french_drops_nothing_needed():
    out = respellings_from_ipa("mɔ̃ʁeˈal", "fr")[0]
    assert out.startswith("mawn")


def test_ipa_mapping_empty():
    assert respellings_from_ipa("", "pt") == []


@pytest.mark.skipif(shutil.which("espeak-ng") is None, reason="espeak-ng not installed")
def test_derive_sete_verdades_end_to_end():
    e = Lexicon().derive("Sete Verdades", "pt-pt")
    assert e.source == "espeak" and e.ipa
    assert e.status == "needs_review"
    assert e.respelling.lower() == "set vayr dahdsh"
    assert "Set vayr dodge" in e.alternatives


def test_derive_unknown_language_has_no_respelling():
    e = Lexicon().derive("Harwell", "und")
    assert e.respelling == "" and e.language == "und"


def test_wiktionary_offline_falls_back_and_online_is_cached(tmp_path):
    calls = []

    def boom(url):
        calls.append(url)
        raise OSError("offline")

    w = WiktionaryIPA(tmp_path / "c.json", fetcher=boom)
    assert w.lookup("espetada", "pt") is None
    assert w.lookup("outro", "pt") is None  # offline once: no further network attempts
    assert len(calls) <= 2

    html = '<h2 id="Portuguese">Portuguese</h2><ul><li>(Portugal) IPA<sup>(key)</sup>: <span class="IPA">[kuˈzid(ɨ)]</span></li></ul><h2 id="Spanish">'
    import json

    w2 = WiktionaryIPA(tmp_path / "d.json", fetcher=lambda url: json.dumps({"parse": {"text": {"*": html}}}))
    assert w2.lookup("espetada", "pt") == "kuˈzidɨ"
    w3 = WiktionaryIPA(tmp_path / "d.json", fetcher=boom)  # cache hit, no network
    assert w3.lookup("espetada", "pt") == "kuˈzidɨ"


def test_parse_wiktionary_prefers_region():
    html = ('<h2 id="Portuguese">x</h2><ul><li>(Brazil) <span class="IPA">/a/</span></li>'
            '<li>(Portugal) <span class="IPA">/b/</span></li></ul>')
    assert parse_wiktionary_ipa(html, "Portuguese", "Portugal") == "b"
    assert parse_wiktionary_ipa(html, "Portuguese") == "a"
    assert parse_wiktionary_ipa(html, "Spanish") is None


# ---------------------------------------------------------------- scan

@pytest.mark.skipif(shutil.which("espeak-ng") is None, reason="espeak-ng not installed")
def test_scan_adds_needs_review_and_never_overwrites_approved(tmp_path):
    from src.voice.scan import scan_project

    (tmp_path / "story.yaml").write_text(yaml.safe_dump({
        "title": "t", "pronunciations": {"Elin": "Eelin"},
        "chapters": [{"id": "c1", "script": "Elin walked to Sete Verdades. Elin smiled at Pico do Facho."}],
    }, allow_unicode=True))
    res = scan_project(tmp_path)
    lex = Lexicon.load(tmp_path)
    assert lex.get("Elin").status == "approved" and lex.get("Elin").respelling == "Eelin"
    sc = lex.get("Sete Verdades")
    assert sc.status == "needs_review" and sc.respelling and sc.alternatives
    assert {e.word for e in res.added} >= {"Sete Verdades", "Pico do Facho"}
    # second scan is a no-op for existing entries
    assert scan_project(tmp_path).added == []


def test_english_exonyms_are_not_flagged():
    got = {c.word for c in detect_candidates(["We flew to Madeira and Lisbon, then drove to São Vicente."])}
    assert got == {"São Vicente"}
