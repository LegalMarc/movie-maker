import json
import sqlite3

import pytest

from src.audio.transcribe import Segment, Transcript, Word
from src.editorial import build as B
from src.editorial import db
from test_editorial_fixtures import fake_transcriber, make_project

VO_WORDS = [(0.0, 0.4, "We"), (0.4, 0.9, "landed"), (0.9, 1.1, "on"), (1.1, 1.6, "Elya"), (1.6, 2.1, "Verde"), (2.1, 2.3, "in"), (2.3, 2.5, "the"),
            (2.5, 3.0, "morning."), (3.2, 3.6, "Alec"), (3.6, 3.8, "and"), (3.8, 3.9, "I"), (3.9, 4.3, "walked"), (4.3, 4.5, "to"), (4.5, 5.0, "Lago"),
            (5.0, 5.6, "Azool"), (5.6, 6.0, "before"), (6.0, 6.4, "lunch.")]
DIALOGUE = [(0.2, 0.8, "Look"), (0.8, 1.5, "at"), (1.5, 2.2, "that."), (2.9, 3.4, "Wow,"), (3.4, 3.9, "amazing.")]


def run_build(paths, **kw):
    tf = fake_transcriber({"vo_ch1_00000000.wav": VO_WORDS, "b.mov": DIALOGUE})
    return B.build_project(paths["project"], storyboard=paths["storyboard"], render=paths["render"], transcribe_fn=tf,
                           scan_manifest=paths["root"] / "none.json", read_ratings=False, say=lambda m: None, **kw)


@pytest.fixture
def built(tmp_path):
    paths = make_project(tmp_path)
    rep = run_build(paths)
    conn = db.connect(db.db_path(paths["project"]))
    yield paths, rep, conn
    conn.close()


def test_build_records_the_cut(built):
    paths, rep, conn = built
    assert rep.shots == 5 and rep.run_id == "demo" and rep.sentences == 2
    run = db.current_run(conn)
    assert run["run_id"] == "demo" and run["shot_count"] == 5 and run["is_current"] == 1 and run["manifest_hash"]
    shots = conn.execute("SELECT * FROM shots ORDER BY ord").fetchall()
    assert [s["group_id"] for s in shots] == ["cold_open", "ch1", "ch1", "ch1", "reprise"]
    assert [s["asset_id"] for s in shots] == ["e.jpg", "a.jpg", "b.mov", "c.jpg", "d.mov"]
    b = shots[2]
    assert (b["src_in"], b["src_out"], b["tl_in"], b["tl_out"]) == (0.5, 3.0, 9.0, 11.5)
    assert shots[3]["is_breathing"] == 1
    assert json.loads(shots[3]["reasons"]), "reasons are derived when the planner recorded none"
    a = conn.execute("SELECT * FROM assets WHERE asset_id='b.mov'").fetchone()
    assert a["camera"] == "Cam B" and a["media_type"] == "video" and a["agent_stars"] is not None


def test_narration_sentences_are_timed_from_the_audio_and_check_the_voice(built):
    paths, rep, conn = built
    s = conn.execute("SELECT * FROM sentences ORDER BY idx").fetchall()
    assert s[0]["start"] == pytest.approx(6.8) and s[0]["end"] == pytest.approx(6.8 + 3.0)
    assert s[1]["start"] == pytest.approx(6.8 + 3.2)
    words = json.loads(s[0]["words"])
    bad = [(w["t"], w["h"]) for w in words if not w["ok"]]
    assert ("Ilha", "Elya") in bad
    assert s[0]["match_ratio"] < 1.0
    assert "Allex" in s[1]["spoken_text"]
    assert conn.execute("SELECT vo_heard FROM chapters WHERE chapter_id='ch1'").fetchone()[0].startswith("We landed")


def test_word_uses_find_foreign_words_with_what_was_heard(built):
    paths, rep, conn = built
    rows = {r["word"]: r for r in conn.execute("SELECT * FROM word_uses")}
    assert "alex" in rows and rows["alex"]["heard"] == "Alec" or "sao vicente" in rows or "são vicente" in rows
    key = next(k for k in rows if "verde" in k)
    assert rows[key]["heard"].lower().startswith("elya")
    assert rows[key]["start"] >= 6.8


def test_clip_dialogue_marks_what_the_cut_plays_and_mid_sentence_cuts(built):
    paths, rep, conn = built
    assert conn.execute("SELECT segment_count FROM transcribed_assets WHERE asset_id='b.mov'").fetchone()[0] == 1
    # the single segment spans 0.2-3.9 s; the slice 0.5-3.0 s cuts into it at both ends
    sd = conn.execute("SELECT * FROM shot_dialogue WHERE clip_id='clip_b.mov'").fetchall()
    assert len(sd) == 1 and sd[0]["used"] == 1 and sd[0]["inside"] == 0
    assert conn.execute("SELECT speech_in_slice FROM shots WHERE clip_id='clip_b.mov'").fetchone()[0] == 1
    assert conn.execute("SELECT speech_in_slice FROM shots WHERE clip_id='clip_d.mov'").fetchone()[0] == 0   # transcribed, silent
    assert conn.execute("SELECT speech_in_slice FROM shots WHERE clip_id='clip_a.jpg'").fetchone()[0] is None   # photos are not transcribed


def test_rebuild_replaces_the_run_but_keeps_human_decisions(tmp_path):
    paths = make_project(tmp_path)
    run_build(paths)
    conn = db.connect(db.db_path(paths["project"]))
    conn.execute("INSERT INTO decisions(target_kind, target_id, field, value, updated_at) VALUES ('asset','a.jpg','must','true','2026-10-04T10:00:00+00:00')")
    conn.execute("INSERT INTO comments(id, target_kind, target_id, text, created_at, updated_at) VALUES ('c1','shot','clip_a.jpg','nice','t','t')")
    conn.close()
    run_build(paths)
    conn = db.connect(db.db_path(paths["project"]))
    assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM shots").fetchone()[0] == 5
    assert conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM comments").fetchone()[0] == 1


def test_a_second_run_is_kept_alongside_and_becomes_current(tmp_path):
    paths = make_project(tmp_path)
    run_build(paths)
    run_build(paths, run_id="demo_v2")
    conn = db.connect(db.db_path(paths["project"]))
    assert [r[0] for r in conn.execute("SELECT run_id FROM runs ORDER BY run_id")] == ["demo", "demo_v2"]
    assert db.current_run(conn)["run_id"] == "demo_v2"
    assert conn.execute("SELECT COUNT(*) FROM shots WHERE run_id='demo'").fetchone()[0] == 5


def test_without_narration_audio_timing_is_estimated_and_reported(tmp_path):
    paths = make_project(tmp_path)
    paths["vo"].unlink()
    rep = run_build(paths)
    assert any("estimated" in w for w in rep.warnings)
    conn = db.connect(db.db_path(paths["project"]))
    s = conn.execute("SELECT start, end FROM sentences ORDER BY idx").fetchall()
    assert s[0]["start"] == pytest.approx(6.8) and s[-1]["end"] == pytest.approx(6.8 + 6.0)


def test_planner_decision_fields_are_picked_up_when_present(tmp_path):
    paths = make_project(tmp_path)
    sb = json.loads(paths["storyboard"].read_text())
    sb["chapters"][0]["clips"][0]["decision"] = {"scores": {"focus": 0.9}, "reasons": ["sharp, two faces"],
                                                 "alternatives": [{"asset_id": "z.jpg", "score": 0.7}], "matched_sentence": {"idx": 0}}
    paths["storyboard"].write_text(json.dumps(sb))
    run_build(paths)
    conn = db.connect(db.db_path(paths["project"]))
    r = conn.execute("SELECT * FROM shots WHERE clip_id='clip_a.jpg'").fetchone()
    assert json.loads(r["reasons"]) == ["sharp, two faces"] and json.loads(r["scores"]) == {"focus": 0.9}
    assert json.loads(r["alternatives"])[0]["asset_id"] == "z.jpg" and r["decision_json"]


def test_missing_storyboard_is_a_clear_error(tmp_path):
    paths = make_project(tmp_path)
    with pytest.raises(FileNotFoundError, match="storyboard"):
        B.build_project(paths["project"], storyboard=tmp_path / "nope.storyboard.json", say=lambda m: None)


def test_delivery_markup_in_a_script_does_not_break_narration_timing(tmp_path):
    paths = make_project(tmp_path)
    sb = json.loads(paths["storyboard"].read_text())
    vo = sb["chapters"][0]["voiceover"]
    vo["script_text"] = vo["script_text"].replace("We landed", "[warm] We *landed*").replace("before lunch.", "[pause 0.6] before lunch.")
    paths["storyboard"].write_text(json.dumps(sb))
    rep = run_build(paths)
    conn = db.connect(db.db_path(paths["project"]))
    s = conn.execute("SELECT text, match_ratio FROM sentences ORDER BY idx").fetchall()
    assert "[" not in s[0]["text"] and "*" not in s[0]["text"] and "[" not in s[1]["text"]
    assert rep.sentences == 2


def test_narration_key_matches_synthesizer_cache_key(tmp_path):
    """The page's stale-narration check must compute the synthesizer's own cache key."""
    import hashlib
    from pathlib import Path
    from src.core.config import CACHE_DIR
    from src.core.manifest import ProjectManifest
    from src.editorial.build import _narration_key
    from src.voice.settings import VoiceSettings
    from src.voice.synthesizer import VoiceSynthesizer
    proj = Path(__file__).resolve().parents[1] / "projects" / "sample_trip"
    if not (proj / "story.yaml").exists():
        import pytest
        pytest.skip("project fixture not present")
    manifest = ProjectManifest.load(proj / "story.yaml")
    text = "We landed at forty-six past nine, and Elin laughed."
    synth = VoiceSynthesizer(CACHE_DIR, pronunciations=manifest.pronunciations,
                             settings=VoiceSettings.for_project(proj), project_dir=proj)
    spoken = synth.spoken_text(text)
    sig = synth.settings.signature()
    expected = hashlib.md5((spoken + (f"|{sig}" if sig else "")).encode("utf-8")).hexdigest()[:8]
    assert _narration_key(text, manifest) == (spoken, expected)
    assert "forty six" in spoken  # number normalisation is part of the key, which the old check missed


@pytest.mark.parametrize("fresh", [True, False])
def test_stale_narration_check_covers_the_say_fallback_audio(tmp_path, fresh):
    """Audio from the `say` fallback is cached as <id>_<key>_say.wav under the same key: a mismatch is reported, a match is not."""
    import shutil
    from pathlib import Path
    from src.core.manifest import ProjectManifest
    paths = make_project(tmp_path)
    sb = json.loads(paths["storyboard"].read_text())
    vo = sb["chapters"][0]["voiceover"]
    _, key = B._narration_key(vo["script_text"], ProjectManifest.load(paths["project"]))
    name = f"vo_ch1_{key if fresh else ('0' * 8 if key != '0' * 8 else '1' * 8)}_say.wav"
    target = Path(paths["vo"]).with_name(name)
    shutil.copy(paths["vo"], target)
    vo["audio_file_path"] = str(target)
    paths["storyboard"].write_text(json.dumps(sb))
    rep = B.build_project(paths["project"], storyboard=paths["storyboard"], render=paths["render"], asr=False,
                          scan_manifest=paths["root"] / "none.json", read_ratings=False, say=lambda m: None)
    assert any("stale" in w for w in rep.warnings) is (not fresh)
