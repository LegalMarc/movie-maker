import pytest

from src.core.models import (Chapter, MapSceneSpec, MediaAsset, MediaType, NarrativeStoryboard, SentenceSpan, TimelineClip, VoiceoverSegment)
from src.director import layout as L
from src.director.planner import StoryPlanner


def clip(i, dur, dlg=False, pair=None, breathing=False, tin="cut"):
    return TimelineClip(clip_id=f"c{i}", asset_id=f"a{i}", source_path="/x", media_type=MediaType.PHOTO, duration_sec=dur,
                        dialogue_feature=dlg, pair_id=pair, is_breathing=breathing, transition_in=tin)


def chapter(clips, vo_dur=10.0):
    return Chapter(chapter_id="c", title="c", location_name="c", clips=clips,
                   voiceover=VoiceoverSegment(segment_id="v", chapter_id="c", timeline_start_sec=0, duration_sec=vo_dur, script_text="x"))


def test_voiceover_starts_after_a_leading_dialogue_feature():
    sb = NarrativeStoryboard(title="t", theme="", user_prompt="")
    sb.chapters = [chapter([clip(0, 4.0, dlg=True), clip(1, 3.0), clip(2, 3.0)])]
    L.apply_layout(sb)
    assert sb.chapters[0].voiceover.timeline_start_sec == pytest.approx(4.0 + L.VO_DELAY_SEC)
    sb.chapters = [chapter([clip(0, 3.0), clip(1, 3.0)])]
    L.apply_layout(sb)
    assert sb.chapters[0].voiceover.timeline_start_sec == pytest.approx(L.VO_DELAY_SEC)


def _asset_map(n):
    return {f"a{i}": MediaAsset(id=f"a{i}", file_path=f"/x{i}", media_type=MediaType.PHOTO) for i in range(n)}


def test_dialogue_overlapping_the_narration_is_refused():
    sb = NarrativeStoryboard(title="t", theme="", user_prompt="")
    sb.chapters = [chapter([clip(0, 3.0), clip(1, 3.0, dlg=True), clip(2, 8.0, breathing=True)], vo_dur=5.0)]
    L.apply_layout(sb)
    with pytest.raises(AssertionError, match="overlaps the narration"):
        StoryPlanner.assert_clean(sb, _asset_map(3), None, None, None)


def test_dialogue_after_the_narration_is_fine():
    sb = NarrativeStoryboard(title="t", theme="", user_prompt="")
    sb.chapters = [chapter([clip(0, 3.0), clip(1, 3.0), clip(2, 3.0, dlg=True), clip(3, 8.0, breathing=True)], vo_dur=3.5)]
    L.apply_layout(sb)
    StoryPlanner.assert_clean(sb, _asset_map(4), None, None, None)


def test_a_split_reaction_pair_is_moved_back_to_back_or_dissolved():
    sb = NarrativeStoryboard(title="t", theme="", user_prompt="")
    sb.chapters = [chapter([clip(0, 2.0, pair="p"), clip(1, 2.0), clip(2, 2.0, pair="p"), clip(3, 2.0)])]
    StoryPlanner._repair_pairs(sb)
    ids = [c.asset_id for c in sb.chapters[0].clips]
    assert ids == ["a0", "a2", "a1", "a3"] and sb.chapters[0].clips[0].pair_id == "p"
    sb.chapters = [chapter([clip(0, 2.0, pair="q"), clip(1, 2.0)])]       # the partner is missing: the pair is dissolved
    StoryPlanner._repair_pairs(sb)
    assert sb.chapters[0].clips[0].pair_id is None


def test_reaction_pairs_do_not_count_against_the_moment_cap():
    sb = NarrativeStoryboard(title="t", theme="", user_prompt="")
    sb.chapters = [chapter([clip(0, 2.0, pair="p"), clip(1, 2.0, pair="p"), clip(2, 2.0), clip(3, 2.0), clip(4, 8.0, breathing=True)], vo_dur=1.0)]
    L.apply_layout(sb)
    moments = {"a0": 1, "a1": 1, "a2": 1, "a3": 1, "a4": 2}   # four shots of one moment: only two non-pair ones count
    StoryPlanner.assert_clean(sb, _asset_map(5), None, moments, None)
    sb.chapters[0].clips[0].pair_id = sb.chapters[0].clips[1].pair_id = None
    with pytest.raises(AssertionError, match="more than twice"):
        StoryPlanner.assert_clean(sb, _asset_map(5), None, moments, None)


def test_sentences_record_their_shots_and_flag_only_when_nothing_matched():
    from src.director.planner import ChapterPlan
    from src.director import syncplan as SP
    from src.director.sync import Term
    from src.core.models import LocationCluster

    class C:
        def __init__(self, i):
            self.asset = MediaAsset(id=i, file_path="/x", media_type=MediaType.PHOTO)

    sents = [SentenceSpan(index=0, text="robes", start_sec=0, end_sec=3), SentenceSpan(index=1, text="nothing", start_sec=3.5, end_sec=6)]
    p = ChapterPlan(LocationCluster(cluster_id="c", name="c", lat=0, lon=0), [])
    p.sentences = sents
    u0 = SP.UnitResult(SP.Unit(0, 0, "robes", 0, 3, terms=[Term("robes", "robe")]), [SP.Pick(C("a0"), 0.8, "anchor", "x: y")], 0.8, False)
    u1 = SP.UnitResult(SP.Unit(1, 1, "nothing", 3.5, 6, terms=[Term("nothing", "noth")]), [SP.Pick(C("a1"), 0.0, "context", "c")], 0.0, True, "no shot matched")
    p.unit_results = [u0, u1]
    clips = [clip(0, 3.0), clip(1, 3.0)]
    StoryPlanner._link_sentences(p, clips)
    assert sents[0].clip_ids == ["c0"] and sents[0].best_asset_id == "a0" and sents[0].confidence == 0.8 and not sents[0].needs_review
    assert sents[1].needs_review and sents[1].best_asset_id is None


def test_keep_pairs_together_when_the_shooter_comes_first():
    from src.director.planner import Cand, StoryPlanner as SP
    import numpy as np
    def c(i, role=None):
        a = MediaAsset(id=i, file_path="/x", media_type=MediaType.PHOTO)
        k = Cand(a, "detail", 3.0, 0, 0, 1.5, 0, 0, 0, np.ones(4, dtype="float32"), None, 2, 1.6, 3.0)
        if role:
            k.pair, k.pair_role = "p", role
        return k
    S_, A_, C_, D_ = c("shooter", "shooter"), c("a"), c("scene", "scene"), c("d")
    order = [S_, A_, C_, D_]
    SP._keep_pairs_together(order)
    ids = [x.asset.id for x in order]
    assert ids.index("scene") + 1 == ids.index("shooter") or ids.index("shooter") + 1 == ids.index("scene")


def test_dialogue_that_would_overlap_the_narration_is_dropped_not_fatal():
    sb = NarrativeStoryboard(title="t", theme="", user_prompt="")
    sb.chapters = [chapter([clip(0, 3.0), clip(1, 3.0, dlg=True), clip(2, 8.0, breathing=True)], vo_dur=5.0)]
    StoryPlanner(450)._drop_overlapping_dialogue(sb)
    assert [c.asset_id for c in sb.chapters[0].clips] == ["a0", "a2"]


def test_moment_exempt_flag_is_what_the_cap_check_reads():
    sb = NarrativeStoryboard(title="t", theme="", user_prompt="")
    clips = [clip(i, 2.0) for i in range(3)] + [clip(3, 8.0, breathing=True)]
    clips[2].decision.moment_exempt = True
    sb.chapters = [chapter(clips, vo_dur=1.0)]
    L.apply_layout(sb)
    StoryPlanner.assert_clean(sb, _asset_map(4), None, {"a0": 1, "a1": 1, "a2": 1, "a3": 2}, None)
