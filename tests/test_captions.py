import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from src.audio import transcribe as T
from src.core.models import Chapter, MediaType, NarrativeStoryboard, SentenceSpan, TimelineClip, VoiceoverSegment
from src.director import layout as L
from src.render import captions as C
from src.voice.synthesizer import VoiceSynthesizer

LONG = ("We sailed to São Vicente, the last of the seven stops on the old mail route, and from a wooden bench in Porto Moniz "
        "I counted the painted boats as they came home at dusk.")


def _rules_hold(cues, total=None):
    assert C.validate_cues(cues, total) == []
    for c in cues:
        lines = c.text.split("\n")
        assert 1 <= len(lines) <= 2 and all(len(x) <= 42 for x in lines)
        assert 1.0 - 1e-6 <= c.duration <= 7.0 + 1e-6


# ----------------------------------------------------------------------------- splitting

def test_a_short_sentence_is_one_cue_of_one_line():
    cues, bad = C.build_cues([C.CaptionItem("narration", 10.0, 12.0, "The ferry was later than usual.")])
    assert bad == [] and len(cues) == 1
    assert cues[0].text == "The ferry was later than usual." and (cues[0].start, cues[0].end) == (10.0, 12.0)


def test_a_long_sentence_splits_into_cues_that_obey_every_rule():
    cues, bad = C.build_cues([C.CaptionItem("narration", 3.647, 15.081, LONG)])
    assert bad == [] and len(cues) >= 2
    _rules_hold(cues)
    assert " ".join(c.text.replace("\n", " ") for c in cues) == LONG        # nothing lost, nothing reordered
    assert cues[0].start == pytest.approx(3.647) and cues[-1].end <= 15.081 + 1e-6
    # time is shared out in proportion to characters: the cue with more text gets more time
    a, b = cues[0], cues[1]
    assert (len(a.text) > len(b.text)) == (a.duration > b.duration) or abs(len(a.text) - len(b.text)) < 6


def test_two_lines_break_after_punctuation_when_possible():
    atoms = C.proportional_atoms("Behind the old stone mill, ducks wait for stale bread", 0, 5)
    lines = C.wrap_atoms(atoms)
    assert lines[0].endswith("mill,") and all(len(x) <= 42 for x in lines)
    # no punctuation: the lines are balanced and do not strand a preposition
    lines = C.wrap_atoms(C.proportional_atoms("We found a painted door above the shop with copper hinges", 0, 5))
    assert len(lines) == 2 and not lines[0].endswith((" the", " a", " with", " above"))


def test_cues_break_at_clause_boundaries_not_mid_phrase():
    text = "We walked to a small library behind it, past vegetable gardens, bicycles, and a few overloaded carts."
    cues, bad = C.build_cues([C.CaptionItem("narration", 0, 6.0, text)])
    assert bad == [] and len(cues) == 2
    assert cues[0].text.replace("\n", " ").endswith(("gardens,", "bicycles,"))
    assert cues[1].text.endswith("and a few overloaded carts.")


def test_a_cue_never_ends_on_an_article_or_preposition():
    cues, _ = C.build_cues([C.CaptionItem("narration", 0, 11.4, LONG)])
    for c in cues[:-1]:
        assert c.text.split()[-1].lower().strip(",") not in C._WEAK_END or c.text.rstrip().endswith(",")


@pytest.mark.parametrize("lead", ["", "A", "We walked and", "Then in the morning we walked slowly through", "At dusk Elin and I wandered all over"])
def test_a_name_is_never_split_across_lines_or_cues(lead):
    names = ["Porto Moniz", "Câmara de Lobos", "São Vicente", "Sete Verdades", "Edward Harwell", "Água de Pena"]
    for name in names:
        text = f"{lead} {name} was the place where the harbour woke up and the whole long morning light poured in over {name} again.".strip()
        cues, bad = C.build_cues([C.CaptionItem("narration", 0, 14.0, text)])
        assert bad == []
        whole = " ".join(c.text.replace("\n", " ") for c in cues)
        on_one_line = sum(x.count(name) for c in cues for x in c.text.split("\n"))
        assert on_one_line == whole.count(name) == 2, (name, [c.text for c in cues])


def test_names_given_by_the_manifest_stay_whole_even_in_lower_case():
    atoms = C.proportional_atoms("we met the red tea farm people", 0, 3, names=["red tea"])
    assert [a.text for a in atoms] == ["we", "met", "the", "red tea", "farm", "people"]


def test_a_capitalised_sentence_opener_is_not_glued_to_the_name_after_it():
    assert [a.text for a in C.proportional_atoms("Then Elin laughed", 0, 2)] == ["Then", "Elin", "laughed"]
    assert [a.text for a in C.proportional_atoms("Porto Moniz began", 0, 2)] == ["Porto Moniz", "began"]
    assert [a.text for a in C.proportional_atoms("Sete Verdades, Madeira", 0, 2)] == ["Sete Verdades,", "Madeira"]


def test_no_cue_is_longer_than_seven_seconds_and_none_wider_than_two_lines():
    text = " ".join(["The path wound up through the cloud and past a line of sleepy goats,"] * 4)
    cues, bad = C.build_cues([C.CaptionItem("narration", 0, 40.0, text)])
    assert bad == [] and len(cues) >= 6
    _rules_hold(cues)


# ------------------------------------------------------------------------------ timing

def test_a_short_cue_stretches_into_the_silence_after_it():
    cues, bad = C.build_cues([C.CaptionItem("narration", 5.0, 5.7, "He waved."),
                              C.CaptionItem("narration", 7.0, 10.0, "Some days do not need an itinerary.")])
    assert bad == [] and cues[0].duration == pytest.approx(1.0) and cues[1].start == 7.0


def test_a_short_cue_with_no_room_merges_with_its_neighbour():
    cues, bad = C.build_cues([C.CaptionItem("narration", 5.0, 5.65, "He waved."),
                              C.CaptionItem("narration", 5.9, 10.2, "Some days do not need an itinerary, though naturally I made one.")])
    assert bad == [] and len(cues) == 1
    assert cues[0].text.replace("\n", " ") == "He waved. Some days do not need an itinerary, though naturally I made one."
    assert (cues[0].start, cues[0].end) == (5.0, 10.2)


def test_neighbouring_cues_keep_at_least_80_ms_between_them():
    out = C.enforce_timing([C.Cue(0, 3.0, "a"), C.Cue(3.0, 6.0, "b"), C.Cue(5.0, 8.0, "c")])
    assert out[0].end == pytest.approx(2.92) and out[1].end == pytest.approx(4.92)
    assert C.validate_cues([C.Cue(0, 3.0, "a"), C.Cue(3.01, 6.0, "b")]) != []


def test_cues_end_before_the_film_does():
    out = C.enforce_timing([C.Cue(9.5, 12.0, "last")], total=10.0)
    assert out[0].end == 10.0


def test_validation_names_each_broken_rule():
    bad = C.validate_cues([C.Cue(0, 0.5, "x"), C.Cue(1, 9.0, "a\nb\nc"), C.Cue(10, 12, "y" * 50)])
    text = " | ".join(bad)
    assert "under" in text and "over" in text and "3 lines" in text and "50 characters" in text


# --------------------------------------------------------------------------- formatting

CUES = [C.Cue(29.1, 30.145, "Seven boats home."), C.Cue(3661.5, 3665.0, "Line one & <two>\nline two", "dialogue")]


def test_srt_has_numbered_blocks_and_comma_timestamps():
    assert C.format_srt(CUES) == ("1\n00:00:29,100 --> 00:00:30,145\nSeven boats home.\n\n"
                                  "2\n01:01:01,500 --> 01:01:05,000\nLine one & <two>\nline two\n")


def test_vtt_has_the_header_dot_timestamps_and_escaped_text():
    out = C.format_vtt(CUES)
    assert out.startswith("WEBVTT\n\n1\n00:00:29.100 --> 00:00:30.145\nSeven boats home.\n")
    assert "2\n01:01:01.500 --> 01:01:05.000\nLine one &amp; &lt;two&gt;\nline two\n" in out
    assert re.search(r"\d,\d{3} -->", out) is None


def test_timestamps_round_to_the_millisecond():
    assert C.format_srt([C.Cue(1.0004, 2.9996, "x")]).splitlines()[1] == "00:00:01,000 --> 00:00:03,000"


# ------------------------------------------------------------- narration display text

def _chapter(sentences, script, clip_start=10.0, *, with_sentences=True):
    clips = [TimelineClip(clip_id="c1", asset_id="a1", source_path="/x/a1.jpg", media_type=MediaType.PHOTO, duration_sec=20.0),
             TimelineClip(clip_id="c2", asset_id="a2", source_path="/x/a2.jpg", media_type=MediaType.PHOTO, duration_sec=20.0)]
    vo = VoiceoverSegment(segment_id="vo1", chapter_id="ch1", timeline_start_sec=0.0, duration_sec=12.0, script_text=script,
                          sentences=sentences if with_sentences else [])
    return Chapter(chapter_id="ch1", title="T", location_name="L", voiceover=vo, clips=clips)


def _sb(chapter):
    return NarrativeStoryboard(title="t", theme="t", user_prompt="t", chapters=[chapter], opening_card=None, end_card=None)


SPANS = [SentenceSpan(index=0, text="Elin walked to Sete Verdades.", start_sec=0.0, end_sec=2.5, timing_source="synthesize"),
         SentenceSpan(index=1, text="Lunch was better than that.", start_sec=2.75, end_sec=4.7, timing_source="synthesize")]


def test_captions_show_the_script_spelling_not_the_voice_respelling(tmp_path):
    script = "Elin walked to Sete Verdades. Lunch was better than that."
    synth = VoiceSynthesizer(tmp_path, pronunciations={"Elin": "Eelin", "Sete Verdades": "Set Vairdadesh"})
    assert synth.spoken_text(script).startswith("Eelin walked to Set Vairdadesh")      # what the voice was given
    sb = _sb(_chapter(SPANS, script))
    res = C.build_captions(sb)
    shown = " ".join(c.text.replace("\n", " ") for c in res.cues)
    assert shown == script and "Eelin" not in shown and "Vairdadesh" not in shown


def test_delivery_markup_is_not_shown():
    sp = [SentenceSpan(index=0, text="Seven [pause 0.6] boats *home*.", start_sec=0.0, end_sec=2.0)]
    res = C.build_captions(_sb(_chapter(sp, "Seven [pause 0.6] boats *home*.")))
    assert res.cues[0].text == "Seven boats home."


def test_sentence_times_are_the_voiceover_start_plus_the_span():
    sb = _sb(_chapter(SPANS, "x"))
    starts = L.segment_starts(sb)
    t0 = L.vo_start(sb.chapters[0], starts)
    items = C.narration_items(sb)
    assert t0 == pytest.approx(0.8)
    assert [(round(i.start, 3), round(i.end, 3)) for i in items] == [(t0, t0 + 2.5), (t0 + 2.75, t0 + 4.7)]


def test_render_json_start_and_sentences_win_over_the_storyboard():
    sb = _sb(_chapter(SPANS, "x"))
    render = {"duration_sec": 60.0, "audio": {"vo": [{"chapter": "ch1", "start": 30.0, "dur": 5.0}]}}
    items = C.narration_items(sb, render)
    assert items[0].start == pytest.approx(30.0) and items[1].end == pytest.approx(34.7)
    render["audio"]["vo"][0]["sentences"] = [{"text": "From the render.", "start": 31.0, "end": 33.0, "source": "synthesize"}]
    items = C.narration_items(sb, render)
    assert [(i.text, i.start, i.end) for i in items] == [("From the render.", 31.0, 33.0)]


def test_a_voiceover_without_stored_sentences_is_estimated_and_noted():
    sb = _sb(_chapter([], "Seven boats home. The ferry was later than usual.", with_sentences=False))
    res = C.build_captions(sb)
    assert len(res.cues) == 2 and any("estimated" in n for n in res.notes)
    assert res.cues[0].text == "Seven boats home."


def test_a_chapter_with_no_clips_gets_no_narration_like_build_audio():
    ch = _chapter(SPANS, "x")
    ch.clips = []
    assert C.narration_items(_sb(ch), starts={}) == []


# --------------------------------------------------------------------------- dialogue

class _W:
    def __init__(self, s, e, t):
        self.start, self.end, self.text, self.prob = s, e, t, 1.0


class _Seg:
    confident, avg_logprob, no_speech_prob = True, 0.0, 0.0

    def __init__(self, words):
        self.words = words


class _Tr:
    def __init__(self, words, language="en", translation=None):
        self.segments = [_Seg(words)]
        self.language = language
        if translation:
            self.translation = translation


def _dialogue_sb(text="The goats are on the roof!", source_in=2.0, speed=1.0, dur=3.0):
    clip = TimelineClip(clip_id="d1", asset_id="d1", source_path="/x/d1.mov", media_type=MediaType.VIDEO, source_in_sec=source_in,
                        duration_sec=dur, speed=speed, dialogue_feature=True, dialogue_text=text)
    ch = Chapter(chapter_id="ch1", title="T", location_name="L", clips=[clip])
    return _sb(ch)


WORDS = [_W(2.2, 2.5, "The"), _W(2.5, 2.9, "goats"), _W(2.9, 3.1, "are"), _W(3.1, 3.2, "on"), _W(3.2, 3.4, "the"), _W(3.4, 4.0, "roof!"),
         _W(9.0, 9.3, "Later")]


def test_dialogue_uses_word_times_mapped_onto_the_timeline():
    sb = _dialogue_sb()
    t0 = L.segment_starts(sb)["clip:d1"]
    items = C.dialogue_items(sb, transcripts=lambda p: _Tr(WORDS))
    assert len(items) == 1 and items[0].kind == "dialogue"
    assert items[0].start == pytest.approx(t0 + 0.2) and items[0].end == pytest.approx(t0 + 2.0)
    assert items[0].text == "The goats are on the roof!"          # the word outside the clip's range is not captioned


def test_dialogue_follows_clip_speed():
    sb = _dialogue_sb(speed=2.0, dur=1.5)        # plays source 2.0 to 5.0 at double speed
    t0 = L.segment_starts(sb)["clip:d1"]
    items = C.dialogue_items(sb, transcripts=lambda p: _Tr(WORDS))
    assert items[0].start == pytest.approx(t0 + 0.1) and items[0].end == pytest.approx(t0 + 1.0)


def test_dialogue_shows_the_planners_corrected_text_when_the_words_line_up():
    sb = _dialogue_sb(text="The goats are on the roof, Elin!")
    words = WORDS[:-1]
    items = C.dialogue_items(sb, transcripts=lambda p: _Tr(words))
    assert items[0].text == "The goats are on the roof!"          # 6 words vs 7: no safe pairing, the heard words are shown
    sb = _dialogue_sb(text="Teh goats are on the roof.")
    items = C.dialogue_items(sb, transcripts=lambda p: _Tr(words))
    assert items[0].text == "Teh goats are on the roof."


def test_dialogue_without_a_cached_transcript_is_spread_over_the_clip_and_noted():
    sb = _dialogue_sb()
    notes = []
    items = C.dialogue_items(sb, transcripts=lambda p: None, notes=notes)
    t0 = L.segment_starts(sb)["clip:d1"]
    assert items[0].start == pytest.approx(t0 + C.DIALOGUE_LEAD_SEC) and items[0].end <= t0 + 3.0
    assert notes and "dialogue_text spread" in notes[0]


def test_dialogue_is_plain_without_speaker_info_and_prefixed_with_it():
    plain = C.item_cues(C.CaptionItem("dialogue", 0, 3, "Here comes the boat."))
    assert plain[0].text == "Here comes the boat."
    named = C.item_cues(C.CaptionItem("dialogue", 0, 3, "Here comes the boat.", speaker="Elin"))
    assert named[0].text == "Elin: Here comes the boat."


def test_foreign_dialogue_with_a_translation_shows_it_marked_and_without_one_stays_plain():
    cues = C.item_cues(C.CaptionItem("dialogue", 0, 3, "Olha o barco!", language="pt", translation="Look, the boat!"))
    assert cues[0].text == "[Portuguese] Look, the boat!"
    cues = C.item_cues(C.CaptionItem("dialogue", 0, 3, "Olha o barco!", language="pt"))
    assert cues[0].text == "Olha o barco!"
    sb = _dialogue_sb()
    items = C.dialogue_items(sb, transcripts=lambda p: _Tr(WORDS, "pt", "The goats are asleep!"))
    assert C.item_cues(items[0])[0].text.startswith("[Portuguese] The goats")


def test_dialogue_and_narration_interleave_in_time_order():
    ch = _chapter(SPANS, "x")
    ch.clips[0].dialogue_feature = True
    ch.clips[0].dialogue_text = "Wait for it."
    ch.clips[0].media_type = MediaType.VIDEO
    ch.clips[0].duration_sec = 3.0
    res = C.build_captions(_sb(ch), transcripts=lambda p: None)
    assert [c.kind for c in res.cues] == ["dialogue", "narration", "narration"]
    assert all(a.end <= b.start for a, b in zip(res.cues, res.cues[1:]))


# ------------------------------------------------------------------------ files and mux

def test_build_for_master_reads_the_json_beside_it_and_writes_sidecars(tmp_path):
    sb = _sb(_chapter(SPANS, "Elin walked to Sete Verdades. Lunch was better than that."))
    master = tmp_path / "film.mp4"
    master.write_bytes(b"x")
    (tmp_path / "film.storyboard.json").write_text(sb.model_dump_json())
    (tmp_path / "film.render.json").write_text(json.dumps({"duration_sec": 60.0, "audio": {"vo": [{"chapter": "ch1", "start": 12.0, "dur": 5.0}]}}))
    res = C.build_for_master(master, transcripts=lambda p: None)
    assert res.problems == [] and res.cues[0].start == pytest.approx(12.0)
    srt, vtt = C.write_sidecars(master, res.cues)
    assert (srt.name, vtt.name) == ("film.srt", "film.vtt")
    assert srt.read_text().startswith("1\n00:00:12,000 --> ") and vtt.read_text().startswith("WEBVTT\n")
    with pytest.raises(FileNotFoundError):
        C.build_for_master(tmp_path / "other.mp4")


def test_load_cached_never_runs_the_model(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "CACHE_DIR", tmp_path / "cache")
    f = tmp_path / "clip.mov"
    f.write_bytes(b"not media")
    assert T.load_cached(f) is None
    T.transcribe(f)                                    # no audio stream: an empty transcript is cached without the model
    again = T.load_cached(f)
    assert again is not None and again.audible is False
    assert C.cached_transcripts(str(tmp_path / "missing.mov")) is None


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg and ffprobe")
def test_embed_adds_a_mov_text_track_by_stream_copy_and_leaves_the_master_alone(tmp_path):
    master = tmp_path / "film.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=30:duration=4",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", str(master)], check=True)
    before = hashlib.sha256(master.read_bytes()).hexdigest()
    cues = [C.Cue(0.5, 2.0, "First caption"), C.Cue(2.5, 3.8, "Second\ncaption")]
    srt, _ = C.write_sidecars(master, cues)
    out = C.embed_subtitles(master, srt)
    assert out == tmp_path / "film.subs.mp4" and out.exists()
    assert hashlib.sha256(master.read_bytes()).hexdigest() == before
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(out)], capture_output=True, text=True, check=True).stdout)
    kinds = [(s["codec_type"], s["codec_name"]) for s in info["streams"]]
    assert ("video", "h264") in kinds and ("audio", "aac") in kinds and ("subtitle", "mov_text") in kinds
    sub = next(s for s in info["streams"] if s["codec_type"] == "subtitle")
    assert sub["tags"]["language"] == "eng"
    with pytest.raises(ValueError):
        C.embed_subtitles(master, srt, out=master)
    assert not list(tmp_path.glob("*.part.mp4"))
