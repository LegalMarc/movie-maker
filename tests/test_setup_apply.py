"""Q9 guided new project: the setup.json schema and its apply. A chapter renamed, merged, split or dropped in the setup page
must come out as a valid manifest that the clusterer honours; camera mapping, voice reference and runtime round-trip."""
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import soundfile as sf
import yaml

from src.core.manifest import ProjectManifest
from src.core.models import MediaAsset, MediaType
from src.director.draft import draft_manifest
from src.editorial import setup as SU
from src.geo.clusterer import GeoClusterer

CAM_A, CAM_B = "Phone A", "Phone B"


def _asset(name, t, lat, lon, cam, kind=MediaType.PHOTO, dur=0.0):
    return MediaAsset(id=name, file_path=f"/media/{name}", media_type=kind, created_at=t, gps_lat=lat, gps_lon=lon, camera_model=cam, duration_sec=dur)


def make_assets():
    out = []
    day1 = datetime(2025, 5, 24, 8, 0)
    for i in range(8):
        out.append(_asset(f"a{i}.jpg", day1 + timedelta(minutes=10 * i), 32.74, -16.66, CAM_A))
    out.append(_asset("av.mov", day1 + timedelta(minutes=85), 32.74, -16.66, CAM_A, MediaType.VIDEO, 9.0))
    for i in range(6):
        out.append(_asset(f"b{i}.jpg", datetime(2025, 5, 24, 15, 0) + timedelta(minutes=12 * i), 32.88, -16.80, CAM_A))
    for i in range(7):   # the second phone has no GPS at all
        out.append(_asset(f"c{i}.jpg", datetime(2025, 5, 25, 10, 0) + timedelta(minutes=9 * i), None, None, CAM_B))
    out.append(_asset("cv.mov", datetime(2025, 5, 25, 11, 10), None, None, CAM_B, MediaType.VIDEO, 2.0))
    for i in range(5):
        out.append(_asset(f"d{i}.jpg", datetime(2025, 5, 27, 12, 0) + timedelta(minutes=7 * i), 32.80, -16.50, CAM_A))
    return out


@pytest.fixture()
def world(tmp_path):
    assets = make_assets()
    clusters = GeoClusterer().cluster(assets, None)
    assert len(clusters) == 4, [c.cluster_id for c in clusters]
    proj = tmp_path / "projects" / "trial"
    proj.mkdir(parents=True)
    m = draft_manifest(clusters, assets, "Trial", "trial", "/media")
    (proj / "story.yaml").write_text(m.dump_yaml(), encoding="utf-8")
    data = SU.build_setup_data(proj, ProjectManifest.load(proj), assets, GeoClusterer().cluster(assets, ProjectManifest.load(proj)), {})
    voice = tmp_path / "voice"
    voice.mkdir()
    sf.write(str(voice / "ref.wav"), [0.0] * 24000, 24000)
    sf.write(str(voice / "ref2.wav"), [0.0] * 24000, 24000)
    return {"proj": proj, "assets": assets, "data": data, "rows": data["assets"], "items": data["chapters"]["items"], "voice": voice}


def doc(world, items=None, **kw):
    items = items if items is not None else world["items"]
    chapters, dropped = SU.ranges_to_setup(world["rows"], items)
    d = {"schema": SU.SCHEMA, "version": 1, "project": "trial", "state": "final", "saved_at": "2026-10-07T12:00:00",
         "chapters": chapters, "dropped": dropped, "cameras": {}, "voice": None, "runtime": None}
    d.update(kw)
    return d


def apply(world, d, **kw):
    f = world["proj"] / "review" / "setup.json"
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(d), encoding="utf-8")
    kw.setdefault("voice_dir", world["voice"])
    return SU.apply_setup(world["proj"], **kw)


def membership(world):
    m = ProjectManifest.load(world["proj"])
    cl = GeoClusterer().cluster(make_assets(), m)
    return m, {c.cluster_id: c.media_ids for c in cl}, [c.cluster_id for c in cl]


def story(world):
    return yaml.safe_load((world["proj"] / "story.yaml").read_text())


def item(world, cid):
    return next(i for i in world["items"] if i["id"] == cid)


# ------------------------------------------------------------------------------------------------ the data the page loads

def test_setup_data_describes_chapters_cameras_and_untimed_assets(world):
    d = world["data"]
    assert d["chapters"]["editable"] and [i["id"] for i in d["chapters"]["items"]] == ["cluster_1", "cluster_2", "cluster_3", "cluster_4"]
    assert [(i["lo"], i["hi"]) for i in d["chapters"]["items"]] == [(0, 9), (9, 15), (15, 23), (23, 28)]
    assert all(i["origin"] == [i["id"]] and i["orig"]["start"] for i in d["chapters"]["items"])
    cams = {c["model"]: c for c in d["cameras"]}
    assert cams[CAM_A]["count"] == 20 and cams[CAM_A]["videos"] == 1 and cams[CAM_A]["with_gps"] == 20
    assert cams[CAM_B]["count"] == 8 and cams[CAM_B]["with_gps"] == 0          # inferred positions do not count as GPS
    assert d["untimed"]["count"] == 0
    assert d["runtime"]["estimate"]["verdict"] in ("fits", "short_material", "too_short")


def test_chapters_that_are_not_date_ranges_are_not_editable(world):
    m = yaml.safe_load((world["proj"] / "story.yaml").read_text())
    m["chapters"][0]["match"] = {"gps": {"center": [32.74, -16.66], "radius_km": 17.0}}   # claims the first and the last place, not the one between
    (world["proj"] / "story.yaml").write_text(yaml.safe_dump(m, sort_keys=False))
    man = ProjectManifest.load(world["proj"])
    data = SU.build_setup_data(world["proj"], man, make_assets(), GeoClusterer().cluster(make_assets(), man), {})
    assert data["chapters"]["editable"] is False and data["chapters"]["items"] == [] and "date range" in data["chapters"]["reason"]


# ------------------------------------------------------------------------------------------------ schema

@pytest.mark.parametrize("mutate,needle", [
    (lambda d: d.update(schema="other"), "not a setup file"),
    (lambda d: d.update(version=2), "not supported"),
    (lambda d: d.update(state="draft"), "draft"),
    (lambda d: d["chapters"][0].update(name="  "), "name must be"),
    (lambda d: d["chapters"][1].update(id=d["chapters"][0]["id"]), "duplicate id"),
    (lambda d: d["chapters"][0].update(id="has space"), "must be 1 to 40"),
    (lambda d: d["chapters"][0].update(start="soon"), "not an ISO date"),
    (lambda d: d["chapters"][0].update(end=d["chapters"][0]["start"]), "start must be before end"),
    (lambda d: d["chapters"][0].update(center={"lat": 99, "lon": 0}), "center must be"),
    (lambda d: [c.update(origin=["nope"]) for c in d["chapters"]], "another draft"),
    (lambda d: d.update(chapters=[]), "non-empty list"),
    (lambda d: d.update(cameras={"Phone A": "x\ny"}), "one line"),
    (lambda d: d.update(voice={"reference": "../x.wav", "ref_start": 0, "ref_end": 5}), "name of a file"),
    (lambda d: d.update(voice={"reference": "absent.wav", "ref_start": 0, "ref_end": 5}), "is not in"),
    (lambda d: d.update(voice={"reference": "ref.wav", "ref_start": 5, "ref_end": 4}), "ref_end after"),
    (lambda d: d.update(voice={"reference": "ref.wav", "ref_start": 0, "ref_end": 45}), "too long"),
    (lambda d: d.update(runtime={"target_duration_sec": 5}), "from 60 to 7200"),
    (lambda d: d.update(dropped=[{"name": "x", "assets": "a"}]), "list of asset ids"),
])
def test_invalid_setup_is_refused_with_every_problem_and_story_is_untouched(world, mutate, needle):
    before = (world["proj"] / "story.yaml").read_text()
    d = doc(world)
    mutate(d)
    with pytest.raises(SU.SetupError, match=needle):
        apply(world, d)
    assert (world["proj"] / "story.yaml").read_text() == before
    assert not (world["proj"] / "review" / "setup_applied.json").exists()


def test_a_draft_applies_only_when_allowed(world):
    d = doc(world, state="draft")
    d["chapters"][0]["name"] = "Renamed"
    with pytest.raises(SU.SetupError, match="draft"):
        apply(world, d)
    assert SU.pending_setup(world["proj"]) is None                      # not final: nothing is pending
    assert SU.pending_setup(world["proj"], allow_draft=True)
    rep = apply(world, d, allow_draft=True)
    assert rep.applied and story(world)["chapters"][0]["name"] == "Renamed"


def test_several_problems_are_listed_together(world):
    d = doc(world)
    d["chapters"][0]["name"] = ""
    d["runtime"] = {"target_duration_sec": 1}
    with pytest.raises(SU.SetupError) as e:
        apply(world, d)
    assert "name must be" in str(e.value) and "from 60 to 7200" in str(e.value)


# ------------------------------------------------------------------------------------------------ chapters: rename, merge, split, drop, reorder

def test_no_edits_changes_nothing_and_writes_no_backup(world):
    before = (world["proj"] / "story.yaml").read_text()
    rep = apply(world, doc(world))
    assert rep.changes == [] and not rep.applied and rep.backup is None
    assert (world["proj"] / "story.yaml").read_text() == before
    assert not (world["proj"] / "review" / "backups").exists()
    assert SU.read_applied(world["proj"])["changes"] == 0


def test_rename_changes_name_and_card_title_and_keeps_the_rule(world):
    items = [dict(i) for i in world["items"]]
    items[1]["name"] = "Old town"
    rep = apply(world, doc(world, items))
    s = story(world)
    assert rep.applied and s["chapters"][1]["name"] == "Old town" and s["chapters"][1]["card"]["title"] == "Old town"
    assert s["chapters"][1]["match"] == yaml.safe_load(world["proj"].joinpath("review/backups").glob("story-*.yaml").__next__().read_text())["chapters"][1]["match"]
    m, mem, _ = membership(world)
    assert mem["cluster_2"] == [a.id for a in make_assets() if a.id.startswith("b")]


def test_a_card_title_the_owner_already_changed_is_kept_on_rename(world):
    s = story(world)
    s["chapters"][0]["card"]["title"] = "Arrival"
    (world["proj"] / "story.yaml").write_text(yaml.safe_dump(s, **SU.DUMP))
    items = [dict(i) for i in world["items"]]
    items[0]["name"] = "Harbour"
    apply(world, doc(world, items))
    assert story(world)["chapters"][0]["name"] == "Harbour" and story(world)["chapters"][0]["card"]["title"] == "Arrival"


def test_merge_two_neighbours_gives_one_chapter_the_clusterer_honours(world):
    a, b = dict(item(world, "cluster_1")), dict(item(world, "cluster_2"))
    merged = {**a, "name": "Day one", "hi": b["hi"], "origin": [a["id"], b["id"]], "orig": None}
    items = [merged] + [i for i in world["items"] if i["id"] not in ("cluster_1", "cluster_2")]
    s0 = story(world)
    s0["chapters"][0]["contact_sheet"] = "projects/trial/contact_sheets/cluster_1.jpg"
    (world["proj"] / "story.yaml").write_text(yaml.safe_dump(s0, **SU.DUMP))
    rep = apply(world, doc(world, items))
    s = story(world)
    assert [c["id"] for c in s["chapters"]] == ["cluster_1", "cluster_3", "cluster_4"]
    assert "contact_sheet" not in s["chapters"][0]                                  # it showed the old membership
    assert [c["card"]["kicker"] for c in s["chapters"]] == ["CHAPTER 1", "CHAPTER 2", "CHAPTER 3"]   # renumbered
    assert any("range changed" in c for c in rep.changes) and any("chapters removed: cluster_2" in c for c in rep.changes)
    _, mem, order = membership(world)
    assert order == ["cluster_1", "cluster_3", "cluster_4"]
    assert mem["cluster_1"] == [x.id for x in make_assets() if x.id[0] in "ab" or x.id == "av.mov"]
    assert len(mem["cluster_3"]) == 8 and len(mem["cluster_4"]) == 5
    assert -26 < s["chapters"][0]["center"]["lon"] < -16.6 and 32.7 < s["chapters"][0]["center"]["lat"] < 32.9   # centroid of both places


def test_split_at_an_asset_makes_two_chapters_with_a_shared_boundary(world):
    a = dict(item(world, "cluster_1"))
    k = 4          # split before a4.jpg
    first = {**a, "hi": k, "orig": None}
    second = {"id": "cluster_1_b", "name": "Afternoon", "lo": k, "hi": a["hi"], "kind": "chapter", "kicker": "", "origin": ["cluster_1"], "orig": None}
    items = [first, second] + [i for i in world["items"] if i["id"] != "cluster_1"]
    apply(world, doc(world, items))
    s = story(world)
    assert [c["id"] for c in s["chapters"]][:2] == ["cluster_1", "cluster_1_b"]
    assert s["chapters"][0]["match"]["date"]["end"] == s["chapters"][1]["match"]["date"]["start"]
    assert s["chapters"][1]["script"] == "" and s["chapters"][1]["map"] == {"from": "previous"}
    _, mem, _ = membership(world)
    assert mem["cluster_1"] == ["a0.jpg", "a1.jpg", "a2.jpg", "a3.jpg"]
    assert mem["cluster_1_b"] == ["a4.jpg", "a5.jpg", "a6.jpg", "a7.jpg", "av.mov"]
    assert len(mem["cluster_2"]) == 6                        # the other chapters are untouched


def test_drop_keeps_the_assets_out_of_every_chapter_and_the_film(world):
    items = [dict(i) for i in world["items"]]
    items[1]["kind"] = "dropped"
    items = [i for i in items]
    d = doc(world, items)
    assert d["dropped"][0]["assets"] == [f"b{i}.jpg" for i in range(6)]
    apply(world, d)
    s = story(world)
    assert [c["id"] for c in s["chapters"]] == ["cluster_1", "cluster_3", "cluster_4"]
    assert s["exclude"] == [f"b{i}.jpg" for i in range(6)]
    m, mem, _ = membership(world)
    assert not any(x.startswith("b") for ids in mem.values() for x in ids)
    assert all(m.is_excluded(f"b{i}.jpg") for i in range(6))


def test_restoring_a_dropped_chapter_removes_only_the_exclusions_the_setup_made(world):
    s = story(world)
    s["exclude"] = ["IMG_9999.*"]
    (world["proj"] / "story.yaml").write_text(yaml.safe_dump(s, **SU.DUMP))
    items = [dict(i) for i in world["items"]]
    items[1]["kind"] = "dropped"
    apply(world, doc(world, items))
    assert story(world)["exclude"] == ["IMG_9999.*"] + [f"b{i}.jpg" for i in range(6)]
    items[1]["kind"] = "chapter"
    apply(world, doc(world, items, saved_at="2026-10-07T13:00:00"))
    assert story(world)["exclude"] == ["IMG_9999.*"]
    assert [c["id"] for c in story(world)["chapters"]] == ["cluster_1", "cluster_2", "cluster_3", "cluster_4"]


def test_asset_ids_with_glob_characters_are_escaped_in_exclude(world):
    items = [dict(i) for i in world["items"]]
    items[0]["kind"] = "dropped"
    d = doc(world, items)
    d["dropped"][0]["assets"] = ["IMG[1]*.jpg"]
    apply(world, d)
    m = ProjectManifest.load(world["proj"])
    assert m.is_excluded("IMG[1]*.jpg") and not m.is_excluded("IMG1x.jpg")


def test_reorder_changes_the_film_order(world):
    items = list(world["items"])
    items[0], items[3] = items[3], items[0]
    apply(world, doc(world, items))
    assert [c["id"] for c in story(world)["chapters"]] == ["cluster_4", "cluster_2", "cluster_3", "cluster_1"]
    assert [c["card"]["kicker"] for c in story(world)["chapters"]] == ["CHAPTER 1", "CHAPTER 2", "CHAPTER 3", "CHAPTER 4"]
    _, _, order = membership(world)
    assert order == ["cluster_4", "cluster_2", "cluster_3", "cluster_1"]


def test_music_movements_follow_merged_split_and_dropped_chapters(world):
    s = story(world)
    s["music"]["movements"] = [{"key": "one", "prompt": "p", "seed": 1, "chapters": ["cluster_1", "cluster_2"]}, {"key": "two", "prompt": "p", "seed": 2, "chapters": ["cluster_3", "cluster_4"]}]
    (world["proj"] / "story.yaml").write_text(yaml.safe_dump(s, **SU.DUMP))
    a, b = dict(item(world, "cluster_1")), dict(item(world, "cluster_2"))
    merged = {**a, "hi": b["hi"], "origin": ["cluster_1", "cluster_2"], "orig": None}
    c3 = dict(item(world, "cluster_3"))
    c3a = {**c3, "hi": c3["lo"] + 3, "orig": None}
    c3b = {"id": "cluster_3_b", "name": "x", "lo": c3["lo"] + 3, "hi": c3["hi"], "kind": "chapter", "kicker": "", "origin": ["cluster_3"], "orig": None}
    c4 = {**item(world, "cluster_4"), "kind": "dropped"}
    apply(world, doc(world, [merged, c3a, c3b, c4]))
    mv = {m["key"]: m["chapters"] for m in story(world)["music"]["movements"]}
    assert mv == {"one": ["cluster_1"], "two": ["cluster_3", "cluster_3_b"]}      # a valid manifest: ProjectManifest checked every id


def test_one_unknown_origin_is_a_fresh_chapter_but_a_setup_of_unknown_chapters_is_refused(world):
    d = doc(world)
    d["chapters"][0]["origin"] = ["cluster_77"]
    assert apply(world, d).changes is not None            # the others match the story, so the chapter is simply built fresh
    d = doc(world)
    for c in d["chapters"]:
        c["origin"] = ["cluster_77"]
    with pytest.raises(SU.SetupError, match="another draft"):
        apply(world, d)


def test_story_with_comments_is_refused_unless_reformat_is_allowed(world):
    text = "# my notes\n" + (world["proj"] / "story.yaml").read_text()
    (world["proj"] / "story.yaml").write_text(text)
    items = [dict(i) for i in world["items"]]
    items[0]["name"] = "Renamed"
    d = doc(world, items)
    with pytest.raises(SU.SetupError, match="--allow-reformat"):
        apply(world, d)
    assert (world["proj"] / "story.yaml").read_text() == text
    rep = apply(world, d, allow_reformat=True)
    assert rep.applied and rep.backup.read_text() == text


# ------------------------------------------------------------------------------------------------ cameras, voice, runtime

def test_camera_mapping_round_trip(world):
    rep = apply(world, doc(world, cameras={CAM_A: "Jon", CAM_B: "Elin"}))
    s = story(world)
    assert s["people"] == {CAM_A: "Jon", CAM_B: "Elin"} and s["cast"] == ["Jon", "Elin"]
    assert any("Phone A -> Jon" in c for c in rep.changes)
    man = ProjectManifest.load(world["proj"])                                    # a normal manifest: the review page reads people from it
    assert man.people == {CAM_A: "Jon", CAM_B: "Elin"}
    data = SU.build_setup_data(world["proj"], man, make_assets(), GeoClusterer().cluster(make_assets(), man), {})
    assert {c["model"]: c["person"] for c in data["cameras"]} == {CAM_A: "Jon", CAM_B: "Elin"}   # the page shows what was saved
    again = apply(world, doc(world, cameras={CAM_A: "Jon", CAM_B: "Elin"}))     # the same file: nothing to do
    assert again.already
    apply(world, doc(world, cameras={CAM_A: "Jon", CAM_B: ""}, saved_at="x"))   # an empty name removes the mapping, the cast keeps the name
    assert story(world)["people"] == {CAM_A: "Jon"} and story(world)["cast"] == ["Jon", "Elin"]


def test_cameras_not_in_the_setup_keep_their_mapping(world):
    s = story(world)
    s["people"] = {"Old Camera": "Ana"}
    (world["proj"] / "story.yaml").write_text(yaml.safe_dump(s, **SU.DUMP))
    apply(world, doc(world, cameras={CAM_A: "Jon"}))
    assert story(world)["people"] == {"Old Camera": "Ana", CAM_A: "Jon"}


def test_voice_reference_is_written_and_other_voice_settings_are_kept(world):
    s = story(world)
    s["voice"] = {"speed": 1.2, "reference": "ref.wav", "ref_start": 3.0, "ref_end": 9.0}
    (world["proj"] / "story.yaml").write_text(yaml.safe_dump(s, **SU.DUMP))
    apply(world, doc(world, voice={"reference": "ref2.wav", "ref_start": 20.3, "ref_end": 29.6}))
    assert story(world)["voice"] == {"speed": 1.2, "reference": "ref2.wav", "ref_start": 20.3, "ref_end": 29.6}
    from src.voice.settings import VoiceSettings
    vs = VoiceSettings.for_project(world["proj"])               # the voice code reads exactly this
    assert (vs.ref_file, vs.ref_start_sec, vs.ref_duration_sec) == ("ref2.wav", 20.3, pytest.approx(9.3))


def test_runtime_target_is_written_and_the_planner_range_widens_only_when_needed(world):
    apply(world, doc(world, runtime={"target_duration_sec": 600.0}))
    s = story(world)
    assert s["target_duration_sec"] == 600.0 and s["editorial"]["runtime_range"] == [420.0, 840.0]
    apply(world, doc(world, runtime={"target_duration_sec": 300.0}, saved_at="y"))
    s = story(world)
    assert s["target_duration_sec"] == 300.0 and s["editorial"]["runtime_range"] == [300.0, 840.0]
    ProjectManifest.load(world["proj"])


def test_null_sections_leave_the_story_alone(world):
    before = story(world)
    apply(world, doc(world, chapters=None, dropped=[], cameras={}, voice=None, runtime=None))
    assert story(world) == before


# ------------------------------------------------------------------------------------------------ files and state

def test_backup_marker_and_idempotence(world):
    before = (world["proj"] / "story.yaml").read_text()
    items = [dict(i) for i in world["items"]]
    items[2]["name"] = "Sete"
    d = doc(world, items)
    rep = apply(world, d, now=datetime(2026, 10, 7, 12, 30, 5))
    assert rep.backup.name == "story-20261007-123005.yaml" and rep.backup.read_text() == before
    marker = SU.read_applied(world["proj"])
    assert marker["schema"] == SU.APPLIED_SCHEMA and marker["chapters"] == 4 and marker["backup"] == str(rep.backup)
    assert marker["next"] == f"movie-maker iterate --plan-only --project {world['proj']}"
    assert SU.pending_setup(world["proj"]) is None
    text_after = (world["proj"] / "story.yaml").read_text()
    again = SU.apply_setup(world["proj"], voice_dir=world["voice"])
    assert again.already and (world["proj"] / "story.yaml").read_text() == text_after
    assert len(list((world["proj"] / "review" / "backups").glob("story-*.yaml"))) == 1
    d["saved_at"] = "2026-10-07T14:00:00"                    # the page saved again
    (world["proj"] / "review" / "setup.json").write_text(json.dumps(d))
    assert SU.pending_setup(world["proj"])
    assert SU.apply_setup(world["proj"], voice_dir=world["voice"]).changes == []


def test_dry_run_writes_nothing(world):
    before = (world["proj"] / "story.yaml").read_text()
    items = [dict(i) for i in world["items"]]
    items[0]["name"] = "Dry"
    rep = apply(world, doc(world, items), dry_run=True)
    assert rep.changes and not rep.applied and "Dry" in rep.diff
    assert (world["proj"] / "story.yaml").read_text() == before
    assert not (world["proj"] / "review" / "setup_applied.json").exists()


def test_missing_files_have_clear_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="finish the setup"):
        SU.apply_setup(tmp_path)
    (tmp_path / "review").mkdir()
    (tmp_path / "review" / "setup.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="movie-maker init"):
        SU.apply_setup(tmp_path)


def test_unreadable_setup_json_is_a_setup_error(world):
    (world["proj"] / "review").mkdir()
    (world["proj"] / "review" / "setup.json").write_text("{not json")
    assert SU.pending_setup(world["proj"])
    with pytest.raises(SU.SetupError, match="not valid JSON"):
        SU.apply_setup(world["proj"], voice_dir=world["voice"])


def test_review_ingest_applies_a_pending_setup(world):
    from typer.testing import CliRunner
    from src.editorial.cli import review_app
    items = [dict(i) for i in world["items"]]
    items[3]["name"] = "Last day"
    f = world["proj"] / "review" / "setup.json"
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(doc(world, items)))
    out = CliRunner().invoke(review_app, ["ingest", "--project", str(world["proj"])])
    assert out.exit_code == 0, out.output
    assert "only the setup was applied" in out.output and story(world)["chapters"][3]["name"] == "Last day"


# ------------------------------------------------------------------------------------------------ runtime estimate

C = None


def consts():
    global C
    C = C or SU.runtime_constants()
    return C


def test_planner_numbers_are_the_estimates_constants():
    c = consts()
    from src.director import planner as P
    assert c["wps"] == P.WORDS_PER_SEC and c["map_sec"] == P.MAP_SEC and c["min_shot"] == P.MIN_SHOT_SEC
    assert c["photo_sec"] == pytest.approx(2.4) and c["photo_max"] == pytest.approx(2.93)


def test_shot_seconds_of_assets():
    c = consts()
    assert SU.asset_shot_seconds("photo", 0, c) == (c["photo_sec"], c["photo_max"])
    assert SU.asset_shot_seconds("video", 12.0, c) == (3.0, 3.2)
    assert SU.asset_shot_seconds("video", 2.0, c) == (2.0, 2.0)
    assert SU.asset_shot_seconds("video", 1.0, c) == (0.0, 0.0)      # under the planner's minimum shot


PARTS = {"cold_open": 20.0, "reprise": 15.0, "opening_card": 4.5, "end_card": 6.0}


def rows(*ns):
    return [{"id": f"c{i}", "n": n, "shot": 2.6 * n, "cap": 3.0 * n} for i, n in enumerate(ns, 1)]


def test_fixed_time_follows_the_planners_allocation():
    c = consts()
    assert SU.runtime_fixed(20, 15, 4.5, 6.0, 3, c) == pytest.approx(35 + (4.5 - 0.8) - 0.6 + (6.0 - 1.0) + 3 * (3.0 - 0.4))


def test_estimate_shares_the_target_by_root_of_the_pool_between_floor_and_capacity():
    c = consts()
    est = SU.estimate_runtime(rows(30, 40, 50), 300.0, PARTS, c)
    assert est["verdict"] == "fits"
    assert est["planned_sec"] == pytest.approx(300.0, abs=0.3)
    b = [r["budget_sec"] for r in est["chapters"]]
    assert b[0] < b[1] < b[2] and b[1] / b[0] == pytest.approx((40 / 30) ** 0.5, rel=0.01)    # shared by the square root of the pool
    assert all(r["status"] == "ok" for r in est["chapters"])
    assert est["chapters"][0]["narration_sec"] == pytest.approx(b[0] / 2, abs=0.1)
    assert est["chapters"][0]["words"] == round(est["chapters"][0]["narration_sec"] * c["wps"])


def test_a_thin_chapter_runs_out_of_material_and_the_target_can_be_out_of_reach():
    c = consts()
    est = SU.estimate_runtime(rows(10, 80), 400.0, PARTS, c)
    assert est["chapters"][0]["status"] == "capacity" and est["chapters"][0]["budget_sec"] == pytest.approx(10 * 3.0 * 0.9, abs=0.1)
    assert est["verdict"] == "short_material" and est["planned_sec"] < 400.0 - 1
    assert est["max_total_sec"] == pytest.approx(est["fixed_sec"] + 10 * 3.0 * 0.9 + 80 * 3.0 * 0.9, abs=0.2)
    thin = SU.estimate_runtime(rows(4, 40), 200.0, PARTS, c)["chapters"][0]       # four shots cannot fill even the shortest chapter
    assert thin["status"] == "thin" and thin["budget_sec"] == pytest.approx(SU.chapter_floor(c), abs=0.1)


def test_a_target_under_the_floor_is_too_short_and_chapters_sit_on_their_floor():
    c = consts()
    est = SU.estimate_runtime(rows(30, 30, 30), 70.0, PARTS, c)
    assert est["verdict"] == "too_short" and all(r["status"] == "floor" for r in est["chapters"])
    assert est["chapters"][0]["budget_sec"] == pytest.approx(SU.chapter_floor(c), abs=0.1)


def test_empty_chapter_gets_no_time():
    c = consts()
    est = SU.estimate_runtime(rows(0, 30), 300.0, PARTS, c)
    assert est["chapters"][0]["status"] == "empty" and est["chapters"][0]["budget_sec"] == 0.0


# ------------------------------------------------------------------------------------------------ the files the page reads

def test_export_writes_the_page_data_thumbnails_and_voice_proxies(world, tmp_path):
    from PIL import Image
    src = tmp_path / "frame.jpg"
    Image.new("RGB", (640, 480), (90, 120, 150)).save(src)
    proj = world["proj"]
    man = ProjectManifest.load(proj)
    page = SU.export_setup(proj, man, make_assets(), GeoClusterer().cluster(make_assets(), man), voice_dir=world["voice"], media_dir="/media",
                           classifier=False, thumb_for=lambda a: str(src) if not a.id.startswith("c") else None, say=lambda s: None)
    rv = proj / "review"
    assert page == rv / "index.html" and page.read_text().count("SETUP_DATA") >= 1
    js = (rv / "setup.js").read_text()
    data = json.loads(js[len("window.SETUP_DATA = "):].rstrip(";\n"))
    assert data == json.loads((rv / "setup.data.json").read_text())
    thumbed = [r for r in data["assets"] if r["thumb"]]
    assert len(thumbed) == 20 and all((rv / r["thumb"]).is_file() for r in thumbed)
    assert [f["name"] for f in data["voice"]["files"]] == ["ref.wav", "ref2.wav"]
    assert all((rv / f["audio"]).is_file() for f in data["voice"]["files"])
    assert any(f["code"] == "too_short" for f in data["voice"]["files"][0]["flags"])      # one second of silence
    cams = {c["model"]: c for c in data["cameras"]}
    assert len(cams[CAM_A]["thumbs"]) == 4 and cams[CAM_B]["thumbs"] == []
    assert not (proj.parent / "contact_sheets").exists()


def test_export_refuses_a_review_folder_inside_the_media_folder(world, tmp_path, monkeypatch):
    from src.core import safety
    safety.register_media_root(world["proj"])
    man = ProjectManifest.load(world["proj"])
    with pytest.raises(Exception):
        SU.export_setup(world["proj"], man, make_assets(), [], thumb_for=lambda a: None, say=lambda s: None)
    safety._REGISTERED.clear()
