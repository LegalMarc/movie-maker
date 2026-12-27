"""R9: `movie-maker clean`. Planning is pure, applying is separate, and everything runs on a fake tree in tmp_path."""
import json
import os
import sqlite3
import time
from pathlib import Path

import pytest

from src.core import cleanup as CL
from src.core import safety

DAY = 86400.0
NOW = 2_000_000_000.0


def put(path: Path, size: int = 10, age_days: float = 30.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    t = NOW - age_days * DAY
    os.utime(path, (t, t))
    return path


@pytest.fixture(autouse=True)
def _no_real_colour_tables(tmp_path, monkeypatch):
    """The clean command also looks at the generated colour tables: these tests must never see (or delete) the checkout's own."""
    from src.render import color
    monkeypatch.setattr(color, "LUT_DIR", tmp_path / "no_luts_here")


@pytest.fixture
def tree(tmp_path):
    out, cache = tmp_path / "data" / "outputs", tmp_path / "data" / "cache"
    out.mkdir(parents=True)
    cache.mkdir()
    return out, cache


def plan(tree, refs=None, **kw):
    out, cache = tree
    kw.setdefault("now", NOW)
    kw.setdefault("project_ids", ["demo"])
    return CL.plan_cleanup(out, cache, refs or CL.References(has_storyboard=True), **kw)


def names(items, category=None):
    return sorted(c.path.name for c in items if category is None or c.category == category)


# ------------------------------------------------------------------------------------------------ masters

def test_lineage_strips_the_version_token():
    assert CL.lineage_of("sample_trip_directors_cut_v6") == "sample_trip_directors_cut"
    assert CL.lineage_of("sample_trip_directors_cut_v5.0_review") == "sample_trip_directors_cut_review"
    assert CL.lineage_of("sample_trip_memory") == "sample_trip_memory"
    assert CL.project_of("sample_trip_v2_f5", ["sample", "sample_trip"]) == "sample_trip"
    assert CL.project_of("other_thing", ["sample_trip"]) == "(no project)"


def test_keeps_the_newest_n_masters_per_lineage_and_never_touches_json(tree):
    out, _ = tree
    for i in range(1, 6):
        put(out / f"demo_cut_v{i}.mp4", 100, age_days=50 - i)       # v5 newest
        put(out / f"demo_cut_v{i}.render.json", 5, age_days=50 - i)
        put(out / f"demo_cut_v{i}.storyboard.json", 5, age_days=50 - i)
    put(out / "demo_cut_v6_r2.storyboard.json", 5)
    put(out / "demo_other_v1.mp4", 100)                              # its own lineage, a single master
    items = plan(tree, keep=3)
    assert names(items, "master") == ["demo_cut_v1.mp4", "demo_cut_v2.mp4"]
    assert all(c.path.suffix != ".json" for c in items)
    assert items[0].bytes == 100 and items[0].reason.startswith("master 5 of 5") and items[1].reason.startswith("master 4 of 5")
    assert names(plan(tree, keep=1), "master") == ["demo_cut_v1.mp4", "demo_cut_v2.mp4", "demo_cut_v3.mp4", "demo_cut_v4.mp4"]
    assert plan(tree, keep=5) == []


def test_a_master_a_review_run_uses_is_kept(tree):
    out, _ = tree
    for i in range(1, 5):
        put(out / f"demo_cut_v{i}.mp4", 100, age_days=50 - i)
    refs = CL.References(has_storyboard=True, master_stems={"demo_cut_v1"})
    assert names(plan(tree, refs, keep=2), "master") == ["demo_cut_v2.mp4"]


def test_masters_are_not_age_gated_but_leftovers_are(tree):
    out, _ = tree
    put(out / "demo_cut_v1.mp4", age_days=0.1)
    put(out / "demo_cut_v2.mp4", age_days=0.05)
    assert names(plan(tree, keep=1), "master") == ["demo_cut_v1.mp4"]     # young but beyond the newest N
    put(out / "demo_cut_v3.video.mp4", 7, age_days=40)
    put(out / "demo_cut_v3.audio.m4a", 7, age_days=1)
    assert names(plan(tree, keep=9), "partial") == ["demo_cut_v3.video.mp4"]


def test_other_files_in_outputs_are_left_alone(tree):
    out, _ = tree
    put(out / "voice_audition_v6.wav", 50)
    put(out / "preview.jpg", 5)
    put(out / "v6_work" / "x.mp4", 5)
    assert plan(tree) == []


# ------------------------------------------------------------------------------------------------ cache

def test_clip_cache_keeps_referenced_and_young_files(tree):
    _, cache = tree
    used = put(cache / "shots" / f"clip_a.MOV_{'1' * 16}.mp4", 100)
    stale = put(cache / "shots" / f"clip_a.MOV_{'2' * 16}.mp4", 200, age_days=40)
    unused_old = put(cache / "shots" / f"clip_b.MOV_{'3' * 16}.mp4", 300, age_days=40)
    unused_young = put(cache / "shots" / f"clip_c.MOV_{'4' * 16}.mp4", 400, age_days=3)
    unresolved = put(cache / "shots" / f"clip_d.MOV_{'5' * 16}.mp4", 500, age_days=40)
    refs = CL.References(has_storyboard=True, clip_files={used.name}, clip_ids_unresolved={"clip_d.MOV"},
                         clip_ids_used={"clip_a.MOV", "clip_d.MOV"})
    got = {c.path: c for c in plan(tree, refs)}
    assert set(got) == {stale, unused_old}
    assert got[stale].category == "clip_cache" and got[stale].bytes == 200
    assert unused_young not in got and unresolved not in got and used not in got


def test_a_used_clip_with_no_current_key_in_the_cache_keeps_its_newest_file(tree):
    _, cache = tree
    old = put(cache / "shots" / f"clip_a.HEIC_{'1' * 16}.mp4", 10, age_days=60)
    newer = put(cache / "shots" / f"clip_a.HEIC_{'2' * 16}.mp4", 10, age_days=40)   # what the last render used
    refs = CL.References(has_storyboard=True, clip_files={f"clip_a.HEIC_{'9' * 16}.mp4"}, clip_ids_used={"clip_a.HEIC"})
    assert [c.path for c in plan(tree, refs)] == [old]
    assert newer.exists()


def test_prores_mov_clips_pictures_and_partials_are_recognised(tree):
    _, cache = tree
    used = put(cache / "shots" / f"clip_a.MOV_{'1' * 16}.mov", 100)
    stale_mov = put(cache / "shots" / f"clip_a.MOV_{'2' * 16}.mov", 200, age_days=40)
    old_h264 = put(cache / "shots" / f"clip_a.MOV_{'3' * 16}.mp4", 300, age_days=60)      # the H.264 intermediate of an earlier render
    part = put(cache / "shots" / f"clip_a.MOV_{'4' * 16}.part.mov", 5, age_days=40)
    pic_old = put(cache / f"picture_{'a' * 16}.mov", 1000, age_days=60)
    pic_new = put(cache / f"picture_{'b' * 16}.mov", 1000, age_days=20)
    refs = CL.References(has_storyboard=True, clip_files={used.name}, clip_ids_used={"clip_a.MOV"})
    got = {c.path: c.category for c in plan(tree, refs, older_than_days=14)}
    assert got == {stale_mov: "clip_cache", old_h264: "clip_cache", part: "partial", pic_old: "picture_cache"}
    assert used.exists() and pic_new.exists()


def test_join_groups_named_by_the_newest_picture_list_stay(tree):
    _, cache = tree
    kept1 = put(cache / "groups" / f"group_{'1' * 16}.mov", 100, age_days=60)
    kept2 = put(cache / "groups" / f"group_{'2' * 16}.mov", 100, age_days=60)
    stale = put(cache / "groups" / f"group_{'3' * 16}.mov", 300, age_days=60)         # an earlier cut's group
    young = put(cache / "groups" / f"group_{'4' * 16}.mov", 400, age_days=3)
    part = put(cache / "groups" / f"group_{'5' * 16}.part.mov", 5, age_days=60)
    old_list = put(cache / f"picture_{'a' * 16}.concat.txt", 10, age_days=50)
    new_list = put(cache / f"picture_{'b' * 16}.concat.txt", 10, age_days=20)
    old_list.write_text(f"file '{stale}'\n")
    new_list.write_text("# lower-thirds: none\n" + "".join(f"file '{g}'\n" for g in (kept1, kept2, young)))
    os.utime(new_list, (NOW - 20 * DAY, NOW - 20 * DAY))
    got = {c.path: c.category for c in plan(tree, CL.References(has_storyboard=True), older_than_days=14)}
    assert got == {stale: "group_cache", part: "partial", old_list: "picture_cache"}
    rows = {r.name: r for r in CL.cache_inventory(cache)}
    assert rows["groups/"].kind == "regenerable" and rows[f"picture_*.txt"].kind == "regenerable"


def test_mezzanines_the_newest_storyboard_is_served_from_stay_and_the_rest_are_regenerable(tree):
    """P6: graded copies of source ranges (``mezz/mezz_<family>_<start_ms>_<end_ms>.mov``) are render intermediates."""
    _, cache = tree
    fam, other = "a" * 16, "b" * 16
    wide = put(cache / "mezz" / f"mezz_{fam}_0_10000.mov", 3000, age_days=60)         # covers both needs, but a smaller one covers the first
    small = put(cache / "mezz" / f"mezz_{fam}_2000_6000.mov", 2000, age_days=60)
    second = put(cache / "mezz" / f"mezz_{fam}_7000_9000.mov", 1500, age_days=60)
    stale = put(cache / "mezz" / f"mezz_{other}_0_5000.mov", 1200, age_days=60)         # a source or a grade the storyboard no longer uses
    young = put(cache / "mezz" / f"mezz_{other}_0_6000.mov", 1100, age_days=3)
    part = put(cache / "mezz" / f"mezz_{fam}_0_500.part.mov", 5, age_days=60)
    refs = CL.References(has_storyboard=True, mezz_needs={fam: [(2500, 5500), (7500, 8500)]})
    got = {c.path: c.category for c in plan(tree, refs, older_than_days=14)}
    # the renderer serves a need from the smallest covering file, so that is the one kept; the wide file only covers
    assert got == {wide: "mezz_cache", stale: "mezz_cache", part: "partial"}
    assert small.exists() and second.exists() and young.exists()
    rows = {r.name: r for r in CL.cache_inventory(cache)}
    assert rows["mezz/"].kind == "regenerable"


def test_no_mezzanine_is_offered_when_a_video_shot_cannot_be_resolved(tree):
    _, cache = tree
    f = put(cache / "mezz" / f"mezz_{'a' * 16}_0_10000.mov", 1000, age_days=60)
    notes = []
    refs = CL.References(has_storyboard=True, mezz_needs={"b" * 16: [(0, 1000)]}, mezz_unresolved=True)
    assert plan(tree, refs, notes=notes) == [] and f.exists()
    assert any("mezzanine" in n for n in notes)


def test_gather_references_records_the_mezzanine_ranges_of_video_shots(tree, tmp_path, monkeypatch):
    from src.core.models import Chapter, MediaType, NarrativeStoryboard, TimelineClip
    from src.render import assembler as A

    root = tmp_path
    (root / "projects" / "demo").mkdir(parents=True)
    (root / "projects" / "demo" / "story.yaml").write_text("title: Demo\nproject_id: demo\ncorrection: {enabled: false}\noutputs: [sdr709]\nchapters: []\n")
    out, _ = tree
    c1 = TimelineClip(clip_id="clip_a.MOV", asset_id="a", source_path="/nope/a.MOV", media_type=MediaType.VIDEO, source_in_sec=1.0, duration_sec=2.0)
    c2 = TimelineClip(clip_id="clip_b.MOV", asset_id="b", source_path="/nope/b.MOV", media_type=MediaType.VIDEO, source_in_sec=4.0, duration_sec=1.0)
    sb = NarrativeStoryboard(title="t", theme="x", user_prompt="", chapters=[Chapter(chapter_id="c", title="c", location_name="l", clips=[c1, c2])])
    (out / "demo_v1.storyboard.json").write_text(sb.model_dump_json())
    monkeypatch.setattr(A.VideoAssembler, "clip_key", lambda self, c: "k" * 16)

    def plan_stub(self, c):
        if c.clip_id == "clip_b.MOV":
            raise OSError("source gone")
        return "f" * 16, (1920, 1080), (1000, 3200), {}

    monkeypatch.setattr(A.VideoAssembler, "mezz_plan", plan_stub)
    refs, _ = CL.gather_references(root, out)
    assert refs.mezz_needs == {"f" * 16: [(1000, 3200)]}
    assert refs.mezz_unresolved                                                       # one shot's mezzanine could not be named: offer none


def test_without_a_storyboard_no_intermediate_is_offered(tree):
    _, cache = tree
    put(cache / "shots" / f"clip_a.MOV_{'1' * 16}.mp4")
    put(cache / f"picture_{'a' * 16}.mp4")
    notes = []
    assert plan(tree, CL.References(has_storyboard=False), notes=notes) == []
    assert any("no storyboard" in n for n in notes)
    notes.clear()
    assert plan(tree, CL.References(has_storyboard=True, blocked_reason="x.storyboard.json cannot be read"), notes=notes) == []
    assert any("cannot be read" in n for n in notes)


def test_picture_cache_keeps_the_newest_and_young_ones(tree):
    _, cache = tree
    put(cache / f"picture_{'a' * 16}.mp4", 1000, age_days=60)
    put(cache / f"picture_{'b' * 16}.mp4", 1000, age_days=50)
    put(cache / f"picture_{'c' * 16}.mp4", 1000, age_days=40)     # newest
    put(cache / f"picture_{'d' * 16}.mp4", 1000, age_days=20)
    got = names(plan(tree, older_than_days=14), "picture_cache")
    # the newest by modification time is 'd'; 'c' is old enough and goes
    assert f"picture_{'d' * 16}.mp4" not in got and len(got) == 3
    young = names(plan(tree, older_than_days=45), "picture_cache")
    assert young == [f"picture_{'a' * 16}.mp4", f"picture_{'b' * 16}.mp4"]


def test_overlay_tracks_decoded_stills_and_render_work(tree):
    _, cache = tree
    put(cache / "shots" / "titles_aaaa.mov", 100, age_days=60)
    put(cache / "shots" / "titles_aaaa.txt", 1, age_days=60)
    put(cache / "shots" / "titles_bbbb.mov", 100, age_days=40)       # newest track stays
    put(cache / "shots" / "titles_bbbb.txt", 1, age_days=40)
    put(cache / "shots" / "gap_1920x1080_5.mov", 10, age_days=60)
    put(cache / "shots" / "card_title_abc.mp4", 10, age_days=60)     # cards are tiny and never offered
    put(cache / f"conv_{'a' * 16}.png", 1000, age_days=60)
    put(cache / f"conv_{'b' * 16}.png", 1000, age_days=60)           # referenced
    put(cache / "render" / "demo" / "mix.wav", 500, age_days=60)
    put(cache / "render" / "demo" / "mix.envelope.json", 5, age_days=60)
    put(cache / "render" / "demo" / "clips" / "clip_a_1.00_2.00.wav", 50, age_days=60)
    put(cache / "render" / "demo" / "clips" / "clip_b_1.00_2.00.wav", 50, age_days=60)   # referenced
    refs = CL.References(has_storyboard=True, conv_files={f"conv_{'b' * 16}.png"}, audio_clip_files={"clip_b_1.00_2.00.wav"})
    items = plan(tree, refs)
    assert names(items, "overlay_cache") == ["gap_1920x1080_5.mov", "titles_aaaa.mov", "titles_aaaa.txt"]
    assert names(items, "decoded_stills") == [f"conv_{'a' * 16}.png"]
    assert names(items, "render_work") == ["clip_a_1.00_2.00.wav", "mix.wav"]


def test_analysis_voice_and_music_caches_are_never_offered_whatever_the_flags(tree):
    out, cache = tree
    for d in ("dedupe", "framing", "focus", "people", "tags", "pose", "highlights", "motion_kind", "transcripts", "editorial", "maps",
              "voiceover", "music", "music_a7", "ambience"):
        put(cache / d / "x.bin", 1000, age_days=900)
    put(cache / "scan_manifest.json", 10, age_days=900)
    put(cache / "unknown_thing.bin", 10, age_days=900)
    assert plan(tree, older_than_days=0, include_legacy=True, keep=0) == []


def test_legacy_files_only_with_the_flag(tree):
    _, cache = tree
    for n in ("clip_clip_IMG_1.MOV_1.0s.mp4", "conv_clip_IMG_1.DNG.png", "visual_track.mp4", "narration_track.wav", "audio_chap_1.wav", "concat_list.txt"):
        put(cache / n, 10, age_days=60)
    assert plan(tree) == []
    got = plan(tree, include_legacy=True)
    assert len(got) == 6 and {c.category for c in got} == {"legacy_cache"}


def test_older_than_zero_offers_everything_unprotected(tree):
    _, cache = tree
    put(cache / "shots" / f"clip_a.MOV_{'1' * 16}.mp4", 10, age_days=0)
    assert len(plan(tree, older_than_days=0)) == 1
    assert plan(tree, older_than_days=14) == []


# ------------------------------------------------------------------------------------------------ inventory, report

def test_cache_inventory_classifies_every_entry(tree):
    _, cache = tree
    put(cache / "dedupe" / "a", 100)
    put(cache / "music_a7" / "a", 5000)
    put(cache / "shots" / "x", 300)
    put(cache / f"picture_{'a' * 16}.mp4", 400)
    put(cache / "clip_clip_IMG.MOV_1.0s.mp4", 50)
    put(cache / "mystery.bin", 7)
    rows = {r.name: r for r in CL.cache_inventory(cache)}
    assert rows["music_a7/"].kind == "voice_music" and rows["music_a7/"].bytes == 5000
    assert rows["dedupe/"].kind == "analysis" and rows["shots/"].kind == "regenerable"
    assert rows["picture_*.mp4"].kind == "regenerable" and rows["clip_clip_*.mp4"].kind == "legacy" and rows["mystery.bin"].kind == "other"
    assert [r.bytes for r in CL.cache_inventory(cache)] == sorted((r.bytes for r in rows.values()), reverse=True)


def test_review_report_sizes_by_subfolder_and_never_lists_deletions(tmp_path):
    rv = tmp_path / "projects" / "demo" / "review"
    put(rv / "history" / "decisions-1.json", 30)
    put(rv / "backups" / "story.yaml", 20)
    put(rv / "media" / "full" / "a.mp4", 1000)
    put(rv / "media" / "thumbs" / "a.jpg", 100)
    put(rv / "decisions.json", 8)
    put(rv / "index.html", 2)
    rep = CL.review_report(tmp_path / "projects")["demo"]
    assert rep == {"history/": 30, "backups/": 20, "media/full": 1000, "media/thumbs": 100, "(files)": 10}


# ------------------------------------------------------------------------------------------------ references

def test_review_run_stems_reads_the_database_without_creating_files(tmp_path):
    proj = tmp_path / "demo"
    proj.mkdir()
    conn = sqlite3.connect(proj / "edit.sqlite")
    conn.execute("CREATE TABLE runs (run_id TEXT, storyboard_path TEXT, render_path TEXT, output_path TEXT)")
    conn.execute("INSERT INTO runs VALUES ('demo_v6', 'data/outputs/demo_v6.storyboard.json', 'data/outputs/demo_v6.render.json', '/x/data/outputs/demo_v6.mp4')")
    conn.execute("INSERT INTO runs VALUES ('demo_plan', 'data/outputs/demo_plan.storyboard.json', NULL, NULL)")
    conn.commit()
    conn.close()
    before = sorted(os.listdir(proj))
    assert CL.review_run_stems(proj) == {"demo_v6", "demo_plan"}
    assert sorted(os.listdir(proj)) == before
    assert CL.review_run_stems(tmp_path / "nothing") == set()


def test_gather_references_computes_keys_and_names_from_the_newest_storyboard(tmp_path, monkeypatch):
    from src.core.models import MediaType, NarrativeStoryboard, Chapter, TimelineClip
    from src.render import assembler as A

    root = tmp_path
    (root / "projects" / "demo").mkdir(parents=True)
    (root / "projects" / "demo" / "story.yaml").write_text("title: Demo\nproject_id: demo\ncorrection: {enabled: false}\nchapters: []\n")
    out = root / "data" / "outputs"
    out.mkdir(parents=True)

    def clip(cid, mt, src):
        return TimelineClip(clip_id=cid, asset_id=cid, source_path=str(src), media_type=mt, source_in_sec=1.0, source_out_sec=3.0,
                            timeline_start_sec=0.0, duration_sec=2.0)

    sb_old = NarrativeStoryboard(title="t", theme="x", user_prompt="", chapters=[Chapter(chapter_id="c", title="c", location_name="l", clips=[clip("clip_old.MOV", MediaType.VIDEO, "/nope/old.MOV")])])
    sb_new = NarrativeStoryboard(title="t", theme="x", user_prompt="", chapters=[Chapter(chapter_id="c", title="c", location_name="l", clips=[
        clip("clip_new.MOV", MediaType.VIDEO, "/nope/new.MOV"), clip("clip_bad.MOV", MediaType.VIDEO, "/nope/bad.MOV")])])
    put(out / "demo_v1.storyboard.json").write_text(sb_old.model_dump_json())
    time.sleep(0.01)
    put(out / "demo_v2.storyboard.json", age_days=1).write_text(sb_new.model_dump_json())
    os.utime(out / "demo_v1.storyboard.json", (NOW - 9 * DAY, NOW - 9 * DAY))
    os.utime(out / "demo_v2.storyboard.json", (NOW - 1 * DAY, NOW - 1 * DAY))

    def fake_key(self, c):
        if c.clip_id == "clip_bad.MOV":
            raise OSError("source gone")
        return "k" * 16

    monkeypatch.setattr(A.VideoAssembler, "clip_key", fake_key)
    refs, ids = CL.gather_references(root, out)
    assert ids == ["demo"] and refs.storyboards == {"demo": "demo_v2.storyboard.json"} and refs.has_storyboard
    assert refs.clip_files == {f"clip_new.MOV_{'k' * 16}.mov"}   # ProRes intermediates are .mov
    assert refs.clip_ids_unresolved == {"clip_bad.MOV"} and refs.clip_ids_used == {"clip_new.MOV", "clip_bad.MOV"}
    assert refs.audio_clip_files == {"clip_new.MOV_1.00_2.00.wav", "clip_bad.MOV_1.00_2.00.wav"}


# ------------------------------------------------------------------------------------------------ applying

def test_apply_deletes_only_what_is_planned_and_reports_bytes(tree):
    out, cache = tree
    for i in range(1, 4):
        put(out / f"demo_cut_v{i}.mp4", 100, age_days=50 - i)
    put(out / "demo_cut_v1.render.json", 5)
    keep_me = put(cache / "dedupe" / "x.bin", 10)
    items = plan(tree, keep=1)
    res = CL.apply_plan(items, [out, cache], tree[0].parent.parent)
    assert sorted(p.name for p in res.deleted) == ["demo_cut_v1.mp4", "demo_cut_v2.mp4"] and res.freed == 200
    assert res.refused == [] and res.errors == []
    assert (out / "demo_cut_v3.mp4").exists() and (out / "demo_cut_v1.render.json").exists() and keep_me.exists()
    again = CL.apply_plan(items, [out, cache], tree[0].parent.parent)         # already gone: refused, not raised
    assert again.deleted == [] and {w for _p, w in again.refused} == {"does not exist"}


def test_apply_refuses_anything_outside_the_two_folders_json_projects_and_media(tree, tmp_path, monkeypatch):
    out, cache = tree
    ws = tmp_path
    inside_projects = put(ws / "projects" / "demo" / "review" / "index.html")
    stray = put(tmp_path / "elsewhere" / "a.mp4")
    js = put(out / "demo.render.json")
    ok = put(out / "demo_v1.mp4")
    media = tmp_path / "inputs" / "media"
    monkeypatch.setattr(safety.config, "MEDIA_DIR", media)
    monkeypatch.setattr(safety, "_REGISTERED", [])
    in_media = put(media / "IMG_1.mov")
    link = out / "link.mp4"
    link.symlink_to(ok)
    fake = [CL.Candidate(p, 1, "r", "master") for p in (inside_projects, stray, js, in_media, link, out)]
    res = CL.apply_plan(fake, [out, cache, media, ws / "projects"], ws)
    assert res.deleted == [] and len(res.refused) == 6
    assert all(p.exists() for p in (inside_projects, stray, js, in_media, ok))
    assert dict(res.refused)[js].startswith("JSON") and "projects/" in dict(res.refused)[inside_projects]
    assert dict(res.refused)[in_media] in ("inside the media folder",)


def test_dry_run_command_changes_nothing(tree, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    import src.cli as cli

    out, cache = tree
    old = put(out / "demo_cut_v1.mp4", 100)
    put(out / "demo_cut_v2.mp4", 100)
    (tmp_path / "projects").mkdir()
    monkeypatch.setattr(cli, "OUTPUT_DIR", out)
    monkeypatch.setattr(cli, "CACHE_DIR", cache)
    monkeypatch.setattr(cli, "WORKSPACE_ROOT", tmp_path)
    r = CliRunner().invoke(cli.app, ["clean", "--keep", "1"])
    assert r.exit_code == 0, r.output
    assert "dry run" in r.output.lower() and "demo_cut_v1.mp4" in r.output and "TOTAL to free: 1 file(s)" in r.output
    assert old.exists()
    r2 = CliRunner().invoke(cli.app, ["clean", "--keep", "1", "--apply"])
    assert r2.exit_code == 0, r2.output
    assert "Deleted 1 file(s)" in r2.output and not old.exists() and (out / "demo_cut_v2.mp4").exists()


# ------------------------------------------------------------------------------------------------ generated colour tables (C9)

@pytest.fixture
def luts(tmp_path, monkeypatch):
    """A fake assets/luts folder; render.color and render.correction name their tables inside it."""
    from src.render import color
    d = tmp_path / "assets" / "luts"
    d.mkdir(parents=True)
    monkeypatch.setattr(color, "LUT_DIR", d)
    return d


def lut(path: Path, age_days: float = 30.0) -> Path:
    return put(path, 100, age_days)


def lut_plan(tree, luts, refs=None, **kw):
    return plan(tree, refs or CL.References(has_storyboard=True), lut_dir=luts, **kw)


def test_the_current_plain_lattice_and_the_mood_tables_projects_name_are_kept_and_stale_ones_offered(tree, luts):
    from src.render import color, mood, working
    named = mood.resolve(mood.MoodSpec(name="golden"))
    unnamed = mood.resolve(mood.MoodSpec(name="cool_mist"))
    current = lut(luts / color._grade_name("atlantic"))
    kept_mood = lut(luts / color._grade_name("atlantic", named))
    stale_mood = lut(luts / color._grade_name("atlantic", unnamed))
    old_look = lut(luts / "grade_sdr709_atlantic_0123456789ab.cube")
    old_look_mood = lut(luts / "grade_sdr709_atlantic_0123456789ab_m0123456789ab.cube")
    refs = CL.References(has_storyboard=True, lut_looks={"atlantic"}, lut_moods={mood.fingerprint(named)})
    items = lut_plan(tree, luts, refs)
    got = names(items, "lut_cache")
    assert got == sorted([stale_mood.name, old_look.name, old_look_mood.name]), got
    assert current.name not in got and kept_mood.name not in got
    # with no project naming a mood, every mood table is offered and the plain lattice still stays
    got = names(lut_plan(tree, luts, CL.References(has_storyboard=True)), "lut_cache")
    assert current.name not in got and kept_mood.name in got and stale_mood.name in got


def test_input_tables_of_an_older_working_space_or_size_are_offered(tree, luts):
    from src.render import color, working
    cur = lut(luts / color._input_name(color.IN_HLG_LUT))
    cur_sdr = lut(luts / color._input_name(color.IN_SDR_LUT))
    other_ws = lut(luts / f"in_hlg_bt2020_n{color.INPUT_LUT_SIZE}_0123456789ab.cube")
    other_size = lut(luts / f"in_sdr_bt709_n33_{working.fingerprint()}.cube")
    no_size = lut(luts / f"in_hlg_bt2020_{working.fingerprint()}.cube")
    got = names(lut_plan(tree, luts), "lut_cache")
    assert got == sorted([other_ws.name, other_size.name, no_size.name]), got
    assert cur.name not in got and cur_sdr.name not in got


def test_tables_of_the_pipeline_before_the_working_space_and_unrecognised_files_are_handled(tree, luts):
    old1 = lut(luts / "hlg_bt2020_to_709_atlantic_2670fdec4711.cube")
    old2 = lut(luts / "srgb_atlantic_2670fdec4711_m0123456789ab.cube")
    keep = lut(luts / "my_own_look.cube")
    readme = lut(luts / "README.txt")
    keep_dir = luts / "notes"
    keep_dir.mkdir()
    lut(keep_dir / "x.cube")
    got = names(lut_plan(tree, luts), "lut_cache")
    assert got == sorted([old1.name, old2.name]), "only what the pipeline names is ever offered"
    assert keep.name not in got and readme.name not in got


def test_shapers_are_sorted_by_working_space_and_by_whether_a_shot_names_them(tree, luts):
    from src.render import correction as C, working
    c_used, c_unused, c_young = (C.Correction((1.1, 1.0, 0.9)), C.Correction((1.2, 1.0, 0.8)), C.Correction((1.3, 1.0, 0.7)))
    used = lut(C.shaper_path(c_used) if C.shaper_path(c_used).parent.mkdir(parents=True, exist_ok=True) is None else None)
    unused = lut(C.shaper_path(c_unused))
    young = lut(C.shaper_path(c_young), age_days=1)
    older_ws = lut(luts / "shapers" / "work_0123456789ab_0123456789ab.cube")
    pre = lut(luts / "shapers" / "srgb_0123456789ab.cube")
    pre2 = lut(luts / "shapers" / "work_0123456789ab.cube")
    assert working.fingerprint() in used.name and C.gain_fingerprint(c_used) in used.name, "both fingerprints are in the name (the gain fingerprint: a shaper is named by its gains alone, C6)"
    refs = CL.References(has_storyboard=True, shaper_files={used.name})
    got = names(lut_plan(tree, luts, refs), "lut_cache")
    assert got == sorted([unused.name, older_ws.name, pre.name, pre2.name]), got
    # a shot whose correction could not be resolved may name any shaper: only the older working spaces go
    refs = CL.References(has_storyboard=True, shaper_files={used.name}, shapers_unresolved=True)
    got = names(lut_plan(tree, luts, refs), "lut_cache")
    assert got == sorted([older_ws.name, pre.name, pre2.name]), got
    # and without a storyboard nothing says what is used
    got = names(lut_plan(tree, luts, CL.References(has_storyboard=False)), "lut_cache")
    assert got == sorted([older_ws.name, pre.name, pre2.name]), got


def test_unfinished_table_writes_are_offered_when_old(tree, luts):
    old = lut(luts / "grade_sdr709_atlantic_x.123.456.part", 40)
    young = lut(luts / "in_hlg_bt2020.1.2.part", 1)
    got = names(lut_plan(tree, luts), "partial")
    assert old.name in got and young.name not in got


def test_applying_removes_stale_tables_only_and_the_roots_are_checked(tree, luts):
    from src.render import color
    cur = lut(luts / color._grade_name("atlantic"))
    stale = lut(luts / "grade_sdr709_atlantic_0123456789ab.cube")
    items = lut_plan(tree, luts)
    out, cache = tree
    refused = CL.apply_plan(items, [out, cache], None)
    assert refused.deleted == [] and refused.refused and stale.exists(), "the tables folder is not a root unless the command names it"
    res = CL.apply_plan(items, [out, cache, luts], None)
    assert res.deleted == [stale] and not stale.exists() and cur.exists() and res.freed == 100


def test_gather_references_reads_looks_moods_and_the_shapers_corrections_name(tmp_path, monkeypatch):
    """The projects of the checkout decide which mood tables stay, and the newest storyboard's corrections which shapers stay."""
    from src.core import config
    from src.render import mood
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "data" / "cache")
    ws = tmp_path
    proj = ws / "projects" / "demo"
    proj.mkdir(parents=True)
    (proj / "story.yaml").write_text("title: Demo\nproject_id: demo\nchapters:\n- {id: c1, name: c1, center: {lat: 0, lon: 0}, match: {date: {days: ['2026-01-01']}}, mood: {name: golden}}\n")
    out = ws / "data" / "outputs"
    out.mkdir(parents=True)
    refs, ids = CL.gather_references(ws, out)
    assert refs.lut_looks == {"atlantic"} and refs.lut_moods == {mood.fingerprint(mood.resolve(mood.MoodSpec(name="golden")))}
    assert not refs.has_storyboard


def test_the_clean_command_prints_and_applies_the_table_category(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    import src.cli as cli
    from src.render import color
    d = tmp_path / "assets" / "luts"
    d.mkdir(parents=True)
    monkeypatch.setattr(color, "LUT_DIR", d)
    stale = lut(d / "grade_sdr709_atlantic_0123456789ab.cube")
    monkeypatch.setattr(cli, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(cli, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(cli, "WORKSPACE_ROOT", tmp_path)
    (tmp_path / "out").mkdir()
    (tmp_path / "cache").mkdir()
    r = CliRunner().invoke(cli.app, ["clean"])
    assert r.exit_code == 0 and "lut_cache: 1 file(s)" in r.output and stale.exists(), r.output
    r = CliRunner().invoke(cli.app, ["clean", "--apply"])
    assert r.exit_code == 0 and not stale.exists(), r.output


def test_one_unreadable_project_does_not_make_the_good_projects_mood_tables_stale(tmp_path, tree, luts):
    from src.render import color, mood
    ws = tmp_path / "ws"
    good, bad = ws / "projects" / "good", ws / "projects" / "broken"
    good.mkdir(parents=True)
    bad.mkdir(parents=True)
    (good / "story.yaml").write_text("title: Good\nproject_id: good\nchapters:\n- {id: c1, name: c1, center: {lat: 0, lon: 0}, match: {date: {days: ['2026-01-01']}}, mood: {name: golden}}\n")
    (bad / "story.yaml").write_text("title: [this is not\n  valid: yaml: at all\n")
    out = ws / "data" / "outputs"
    out.mkdir(parents=True)
    refs, ids = CL.gather_references(ws, out, say=lambda m: None)
    golden = mood.resolve(mood.MoodSpec(name="golden"))
    assert mood.fingerprint(golden) in refs.lut_moods, "what the good project names is kept, not thrown away"
    assert refs.lut_moods_unknown
    kept = lut(luts / color._grade_name("atlantic", golden))
    other = lut(luts / color._grade_name("atlantic", mood.resolve(mood.MoodSpec(name="cool_mist"))))
    old = lut(luts / "grade_sdr709_atlantic_0123456789ab.cube")
    got = names(lut_plan(tree, luts, refs), "lut_cache")
    assert got == [old.name], "no mood lattice of the current look is offered while a project's moods are unknown; stale looks still are"
    assert kept.name not in got and other.name not in got


def test_an_unreadable_newest_storyboard_keeps_its_projects_shapers(tmp_path, tree, luts):
    from src.render import correction as C
    ws = tmp_path / "ws"
    proj = ws / "projects" / "demo"
    proj.mkdir(parents=True)
    (proj / "story.yaml").write_text("title: Demo\nproject_id: demo\nchapters: []\n")
    out = ws / "data" / "outputs"
    out.mkdir(parents=True)
    put(out / "demo_cut_v1.storyboard.json", 5).write_text("{ not json")
    refs, ids = CL.gather_references(ws, out, say=lambda m: None)
    assert refs.blocked_reason and refs.shapers_unresolved
    c = C.Correction((1.1, 1.0, 0.9))
    C.shaper_path(c).parent.mkdir(parents=True, exist_ok=True)
    shaper = lut(C.shaper_path(c))
    refs.has_storyboard = True
    assert shaper.name not in names(lut_plan(tree, luts, refs), "lut_cache"), "an unreadable storyboard names unknown shapers"
    # and the check does not depend on the flag alone
    refs.shapers_unresolved = False
    assert shaper.name not in names(lut_plan(tree, luts, refs), "lut_cache")


def test_tone_tables_are_kept_while_a_shot_names_them_and_offered_when_stale_or_unused(tree, luts):
    """C6: a clip's tone table sits beside the shapers and follows their rules."""
    from src.render import correction as C, working
    from src.render import working as W
    tone = lambda s: C.Correction((1.0, 1.0, 1.0), 1.0, W.Tone("highlight", (C.HL_KNEE, s, 0.0)))   # noqa: E731
    C.tone_path(tone(0.4)).parent.mkdir(parents=True, exist_ok=True)
    used, unused = lut(C.tone_path(tone(0.4))), lut(C.tone_path(tone(0.5)))
    young = lut(C.tone_path(tone(0.3)), age_days=1)
    older_ws = lut(luts / "shapers" / "tone_0123456789ab_sdr709_0123456789ab.cube")
    assert working.fingerprint() in used.name and "sdr709" in used.name
    refs = CL.References(has_storyboard=True, shaper_files={used.name})
    got = names(lut_plan(tree, luts, refs), "lut_cache")
    assert got == sorted([unused.name, older_ws.name]) and young.name not in got and used.name not in got, got
    refs = CL.References(has_storyboard=True, shaper_files={used.name}, shapers_unresolved=True)
    assert names(lut_plan(tree, luts, refs), "lut_cache") == [older_ws.name]
