from datetime import datetime

from src.core.models import MediaAsset, MediaType
from src.curate.tags import ShotTags
from src.director import sync as Sy
from src.director import syncplan as SP


def tags(i, labels=None, ocr="", caption="", hour=None, principals=0, faces=0):
    return ShotTags(asset_id=i, labels=labels or {}, ocr=ocr, caption=caption, hour=hour, principals=principals, faces=faces)


def test_robes_sentence_prefers_the_robe_shot():
    terms = Sy.terms_of("At night Elin and I sat in bath robes by the window.", ["Elin"])
    robe = tags("robe", {"bathrobe": 0.42, "people": 0.88}, hour=19.5, principals=2, faces=2)
    harbour = tags("harbour", {"harbour": 0.8, "sky": 0.9}, hour=7.9)
    mr, mh = Sy.match_unit(terms, robe), Sy.match_unit(terms, harbour)
    assert mr.score > mh.score
    assert mr.term == "robes" or "robe" in " ".join(mr.reasons)


def test_ocr_with_one_typo_matches_a_longer_word():
    terms = Sy.terms_of("the espetada is carried to the table", [])
    sign = tags("sign", {"sign": 0.3}, ocr="CASA ESPETADO REGIONAL")
    plain = tags("plain", {"rocks": 0.8})
    assert Sy.match_unit(terms, sign).score > Sy.match_unit(terms, plain).score


def test_caption_words_count_as_evidence():
    terms = Sy.terms_of("steam vents hiss in the mud", [])
    vents = tags("v", {"rocks": 0.8}, caption="steam rises from vents in a barren volcanic field. keywords: steam, vents, mud")
    other = tags("o", {"rocks": 0.8}, caption="two people at a restaurant table")
    assert Sy.match_unit(terms, vents).score > 0.4 > Sy.match_unit(terms, other).score


def test_time_of_day_words_use_the_capture_hour():
    terms = Sy.terms_of("Then dinner.", [])
    late, early = tags("l", hour=21.4), tags("e", hour=9.0)
    assert Sy.match_unit(terms, late).score > Sy.match_unit(terms, early).score


def test_terms_drop_stop_words_and_mark_names():
    ts = Sy.terms_of("We found Elin in the garden", ["Elin"])
    kinds = {t.word: t.kind for t in ts}
    assert kinds["elin"] == "name" and kinds["garden"] == "thing" and "the" not in kinds


class FakeCand:
    def __init__(self, i, t=0, pair=None, role=""):
        self.asset = MediaAsset(id=i, file_path=f"/x/{i}", media_type=MediaType.PHOTO)
        self.t, self.pair, self.pair_role = t, pair, role

    def __repr__(self):
        return self.asset.id


def _units():
    return [SP.Unit(0, 0, "robes on the balcony", 1.0, 5.0, n=2, terms=[Sy.Term("robes", "robe")]),
            SP.Unit(1, 1, "nothing recognisable here", 6.0, 9.0, n=1, terms=[Sy.Term("recognisable", "recognis")])]


def test_assign_puts_the_matching_shot_under_its_sentence_and_flags_the_unmatched_one():
    cands = [FakeCand("robe", 100), FakeCand("harbour", 90), FakeCand("misc", 5000)]
    score = {("robes on the balcony", "robe"): 0.9}

    def match(u, c):
        return Sy.Match(score.get((u.text, c.asset.id), 0.0), ["x: y"], "robes")

    res = SP.assign(_units(), cands, match, lambda c: 0.0, lambda a, b: 0.0, lambda c: c.t, 0.3, 0.45)
    assert res[0].picks[0].cand.asset.id == "robe" and res[0].picks[0].role == "anchor"
    assert res[0].confidence == 0.9 and not res[0].needs_review
    assert res[1].needs_review and res[1].confidence == 0.0 and "no shot matched" in res[1].note
    used = [p.cand.asset.id for r in res for p in r.picks]
    assert len(used) == len(set(used))   # every shot once


def test_strongest_unit_claims_a_contested_shot():
    cands = [FakeCand("shared", 10), FakeCand("other", 20)]
    units = [SP.Unit(0, 0, "a", 0, 3, n=1), SP.Unit(1, 1, "b", 4, 7, n=1)]
    scores = {("a", "shared"): 0.5, ("b", "shared"): 0.9}
    res = SP.assign(units, cands, lambda u, c: Sy.Match(scores.get((u.text, c.asset.id), 0.0)), lambda c: 0, lambda a, b: 0, lambda c: c.t, 0.3, 0.45)
    assert res[1].picks[0].cand.asset.id == "shared"


def test_reaction_pair_goes_under_one_unit_back_to_back_scene_first():
    scene = FakeCand("scene", 100, pair="p", role="scene")
    shooter = FakeCand("shooter", 110, pair="p", role="shooter")
    other = FakeCand("other", 5000)
    partner = {id(scene): shooter, id(shooter): scene}
    units = [SP.Unit(0, 0, "flowers", 0, 6, n=2)]
    res = SP.assign(units, [other, shooter, scene], lambda u, c: Sy.Match(0.8 if c is shooter else 0.0), lambda c: 0, lambda a, b: 0,
                    lambda c: c.t, 0.3, 0.45, partner_fn=lambda c: partner.get(id(c)))
    ids = [p.cand.asset.id for p in res[0].picks]
    assert ids == ["scene", "shooter"]


def test_must_use_is_placed_under_its_best_unit_whatever_the_score():
    must = FakeCand("must", 1)
    res = SP.assign(_units(), [must, FakeCand("x", 2)], lambda u, c: Sy.Match(0.0), lambda c: 0, lambda a, b: 0, lambda c: c.t, 0.3, 0.45, must=[must])
    assert any(p.cand is must for r in res for p in r.picks)


def test_units_and_segments_cut_between_sentences():
    from src.core.models import SentenceSpan
    spans = [SentenceSpan(index=0, text="One two three four.", start_sec=0.0, end_sec=4.0),
             SentenceSpan(index=1, text="Five six seven.", start_sec=4.5, end_sec=8.0)]
    units = SP.make_units(spans, 0.8)
    assert units[0].start == 0.8 and units[1].start == 5.3
    segs = SP.segments(units, 0.0, 9.0)
    assert segs[0][1] == segs[1][0] and 4.8 < segs[0][1] < 5.3 and segs[-1][1] == 9.0


def test_an_abstract_line_is_not_flagged_for_the_human():
    cands = [FakeCand("a", 1), FakeCand("b", 2)]
    units = [SP.Unit(0, 0, "Lunch was better than that.", 0, 3, n=1, terms=[])]
    res = SP.assign(units, cands, lambda u, c: Sy.Match(0.0), lambda c: 0, lambda a, b: 0, lambda c: c.t, 0.3, 0.45)
    assert not res[0].needs_review and "abstract" in res[0].note and len(res[0].picks) == 1


def test_one_specific_hit_beats_many_weak_ones_without_saturating():
    terms = Sy.terms_of("hotel robes on a balcony above the harbour at sunset", [])
    strong = tags("s", {"bathrobe": 0.5, "harbour": 0.6, "balcony": 0.4})
    weak = tags("w", {"sky": 0.9})
    ms, mw = Sy.match_unit(terms, strong), Sy.match_unit(terms, weak)
    assert ms.score > mw.score + 0.2 and ms.score < 0.99


def test_a_sentence_with_one_matching_shot_is_not_robbed_by_a_sentence_with_many():
    cands = [FakeCand("robe", 10), FakeCand("harbour1", 20), FakeCand("harbour2", 30)]
    units = [SP.Unit(0, 0, "harbour wakes", 0, 4, n=1, terms=[Sy.Term("harbour", "harbour")]),
             SP.Unit(1, 1, "robes", 5, 9, n=1, terms=[Sy.Term("robes", "robe")])]
    scores = {("harbour wakes", "robe"): 1.0, ("harbour wakes", "harbour1"): 0.9, ("harbour wakes", "harbour2"): 0.8, ("robes", "robe"): 0.95}

    res = SP.assign(units, cands, lambda u, c: Sy.Match(scores.get((u.text, c.asset.id), 0.0), ["x: y"], "w", ["w"]),
                    lambda c: 0.0, lambda a, b: 0.0, lambda c: c.t, 0.3, 0.45)
    assert res[1].picks[0].cand.asset.id == "robe"          # the unique robes shot goes under the robes sentence
    assert res[0].picks[0].cand.asset.id == "harbour1"


def test_shots_past_the_moment_cap_serve_only_as_anchors():
    cands = [FakeCand(f"m{i}", i) for i in range(4)]
    for c in cands:
        c.moment = 7
    units = [SP.Unit(0, 0, "a", 0, 4, n=4, terms=[Sy.Term("a", "a")])]
    res = SP.assign(units, cands, lambda u, c: Sy.Match(0.4, ["x"], "a", ["a"]), lambda c: 0.0, lambda a, b: 0.0, lambda c: c.t, 0.3, 0.45,
                    moment_fn=lambda c: c.moment, moment_cap=2, exempt_match=0.75)
    assert len(res[0].picks) == 2                          # a moment shows at most twice


def test_a_rare_concrete_noun_outweighs_common_words():
    terms = Sy.terms_of("Then came wet streets and one rainbow.", [], expand=False)
    pool = [tags(f"s{i}", {"street": 0.7}, caption="a wet street. keywords: street, wet") for i in range(9)]
    rainbow = tags("rb", {"street": 0.6}, caption="a wet street under a faint rainbow. keywords: rainbow, street, wet")
    idf = Sy.idf_for(terms, pool + [rainbow])
    assert idf["rainbow"] > idf["street"]
    best = max(pool + [rainbow], key=lambda t: Sy.match_unit(terms, t, None, idf).score)
    assert best.asset_id == "rb"
    gap = Sy.match_unit(terms, rainbow, None, idf).score - Sy.match_unit(terms, pool[0], None, idf).score
    assert gap > 0.15


def test_coverage_counts_showable_nouns_on_screen_and_flags_the_missing_one():
    terms = Sy.terms_of("wet streets and one rainbow", [], expand=False)
    street = tags("s", {"street": 0.7}, caption="a wet street. keywords: street, wet")
    rainbow = tags("rb", {}, caption="a faint rainbow. keywords: rainbow")
    pool = [street, rainbow] + [tags(f"x{i}", {"street": 0.7}, caption="a street") for i in range(6)]
    idf = Sy.idf_for(terms, pool)
    cov, missing, _ = Sy.term_coverage(terms, [street], pool, None, idf)
    assert "rainbow" in missing and cov < 0.7
    cov2, missing2, _ = Sy.term_coverage(terms, [street, rainbow], pool, None, idf)
    assert cov2 > cov and not missing2


def test_nouns_no_shot_shows_do_not_count_against_coverage():
    terms = Sy.terms_of("a unicorn beside the street", [], expand=False)
    street = tags("s", {"street": 0.7}, caption="a street")
    cov, missing, unshowable = Sy.term_coverage(terms, [street], [street], None, {"unicorn": 1.3, "street": 0.9})
    assert unshowable == ["unicorn"] and cov == 1.0


def test_filler_unrelated_to_the_words_is_left_out_when_the_unit_has_its_pictures():
    cands = [FakeCand("steam", 1), FakeCand("villa", 2), FakeCand("tree", 3)]
    units = [SP.Unit(0, 0, "vents hiss", 0, 6, n=3, terms=[Sy.Term("vents", "vent")])]
    score = {"steam": 0.9}
    res = SP.assign(units, cands, lambda u, c: Sy.Match(score.get(c.asset.id, 0.0), ["x: y"], "vents", ["vents"]), lambda c: 0.5,
                    lambda a, b: 0.0, lambda c: c.t, 0.3, 0.45)
    assert [p.cand.asset.id for p in res[0].picks] == ["steam"]
