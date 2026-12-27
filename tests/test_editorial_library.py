import json
from datetime import datetime, timedelta

import numpy as np
import pytest
import yaml
from test_editorial_fixtures import fake_transcriber, make_plan, make_project

from src.curate import dedupe
from src.editorial import build as B
from src.editorial import db
from src.editorial import shake as SH
from src.editorial.export import build_library
from src.editorial.library import compute_library


def add_asset(conn, aid, minutes, camera="Cam A", mtype="photo"):
    t = datetime(2025, 5, 24, 12, 0) + timedelta(minutes=minutes)
    conn.execute("INSERT INTO assets(asset_id, path, media_type, camera, captured_at, width, height, duration_sec) VALUES (?,?,?,?,?,?,?,?)",
                 (aid, f"/nowhere/{aid}", mtype, camera, t.isoformat(), 4000, 3000, 5.0 if mtype == "video" else 0.0))


@pytest.fixture
def lib_project(tmp_path, monkeypatch):
    paths = make_project(tmp_path)
    story = yaml.safe_load((paths["project"] / "story.yaml").read_text())
    story["exclude"] = ["private_*"]
    (paths["project"] / "story.yaml").write_text(yaml.safe_dump(story, allow_unicode=True))
    B.build_project(paths["project"], storyboard=paths["storyboard"], render=paths["render"], transcribe_fn=fake_transcriber(),
                    scan_manifest=tmp_path / "none.json", read_ratings=False, say=lambda m: None)
    conn = db.connect(db.db_path(paths["project"]))
    conn.execute("UPDATE assets SET captured_at='2025-05-24T12:00:00'")        # the five cut assets
    conn.execute("UPDATE assets SET captured_at='2025-05-24T12:10:00' WHERE asset_id='e.jpg'")
    for aid, mins in (("far.jpg", 600), ("near.jpg", 1), ("private_1.jpg", 700), ("sign.jpg", 800), ("twin.jpg", 900), ("blur.jpg", 1000), ("nope.jpg", 1100)):
        add_asset(conn, aid, mins)
    conn.execute("UPDATE runs SET notes_json=?", (json.dumps({"focus_out": ["blur.jpg"], "never": ["nope.jpg"]}),))
    rep = dedupe.CurationReport(total=3, kept=1)
    rep.junk = [dedupe.JunkVerdict("sign.jpg", "sign", [("signboard", 0.9)])]
    rep.groups = [dedupe.DuplicateGroup(kept=["far.jpg"], dropped=["twin.jpg"])]
    monkeypatch.setattr(dedupe, "filter_assets", lambda assets, **k: (list(assets), rep))
    return paths, conn


def test_every_asset_gets_a_status_with_a_reason(lib_project):
    paths, conn = lib_project
    rows = {r["asset_id"]: r for r in compute_library(conn, paths["project"], "demo")}
    assert {a: rows[a]["status"] for a in ("a.jpg", "b.mov", "far.jpg", "near.jpg", "private_1.jpg", "sign.jpg", "twin.jpg", "blur.jpg", "nope.jpg")} == {
        "a.jpg": "in_cut", "b.mov": "in_cut", "far.jpg": "unused", "near.jpg": "moment", "private_1.jpg": "excluded", "sign.jpg": "junk",
        "twin.jpg": "near_duplicate", "blur.jpg": "out_of_focus", "nope.jpg": "never"}
    assert "private_*" in rows["private_1.jpg"]["reason"] and "signboard" in rows["sign.jpg"]["reason"]
    assert rows["twin.jpg"]["ref"] == "far.jpg" and rows["near.jpg"]["ref"] in {"a.jpg", "b.mov", "c.jpg", "d.mov"}
    assert rows["a.jpg"]["reason"].startswith("in the cut at") and rows["a.jpg"]["chapter"] == "ch1"
    assert len(rows) == conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0]
    assert conn.execute("SELECT COUNT(*) FROM library WHERE run_id='demo'").fetchone()[0] == len(rows)


def test_recomputing_replaces_the_rows_and_a_new_cut_changes_statuses(lib_project):
    paths, conn = lib_project
    compute_library(conn, paths["project"], "demo")
    conn.execute("DELETE FROM shots WHERE asset_id='e.jpg'")
    rows = {r["asset_id"]: r for r in compute_library(conn, paths["project"], "demo")}
    assert rows["e.jpg"]["status"] in ("unused", "moment")
    assert conn.execute("SELECT COUNT(*) FROM library").fetchone()[0] == len(rows)


def test_library_entries_carry_speech_and_media_and_survive_missing_files(lib_project):
    paths, conn = lib_project
    conn.execute("INSERT OR REPLACE INTO transcribed_assets(asset_id, language, audible, segment_count) VALUES ('b.mov','en',1,1)")
    conn.execute("INSERT OR REPLACE INTO dialogue_segments(asset_id, idx, start, end, text, confident) VALUES ('b.mov',0,0,1,'hi',1)")
    rows = compute_library(conn, paths["project"], "demo")
    lib = {x["id"]: x for x in build_library(conn, "demo", {"b.mov": {"thumb": "media/lib/b.jpg", "proxy": "media/full/b.mp4"}}, rows, {"b.mov": {"dt": .5, "v": [1.0]}})}
    assert lib["b.mov"]["speech"] is True and lib["b.mov"]["proxy"] == "media/full/b.mp4" and lib["b.mov"]["has_shake"]
    assert lib["a.jpg"]["speech"] is None and lib["a.jpg"]["thumb"] is None
    assert lib["a.jpg"]["original"].startswith("file://")


class FakeInterest:
    def __init__(self, shake, fps=4.0):
        self.signals, self.fps, self.error = {"shake": np.array(shake)}, fps, None


def test_shake_series_reads_the_highlight_cache_and_pools_long_clips(tmp_path, monkeypatch):
    from src.curate import highlights
    f = tmp_path / "x.npz"
    f.write_bytes(b"x")
    monkeypatch.setattr(highlights, "_cache_path", lambda p: f)
    monkeypatch.setattr(highlights, "_load", lambda p: FakeInterest([1, 1, 5, 5, 1, 1, 1, 1]))
    ser = SH.series("clip.mov")
    assert ser == {"dt": 0.25, "v": [1.0, 1.0, 5.0, 5.0, 1.0, 1.0, 1.0, 1.0]}
    assert SH.window_mean(ser, 0.0, 0.5) == 1.0 and SH.window_mean(ser, 0.5, 1.0) == 5.0
    assert SH.window_mean(None, 0, 1) is None and SH.window_mean(ser, 50, 60) is None
    monkeypatch.setattr(highlights, "_load", lambda p: FakeInterest(np.arange(1000) % 7, fps=10.0))
    big = SH.series("clip.mov")
    assert len(big["v"]) <= SH.MAX_POINTS + 1 and big["dt"] > 0.1


def test_shake_is_none_without_an_analysis(tmp_path, monkeypatch):
    from src.curate import highlights
    monkeypatch.setattr(highlights, "_cache_path", lambda p: tmp_path / "missing.npz")
    assert SH.series("clip.mov") is None


def test_shaky_line_follows_the_selectors_reference():
    assert SH.shaky_at() == pytest.approx(SH.shake_ref() * SH.SHAKY_FRACTION)


def test_library_lists_every_file_in_the_media_folder(tmp_path, monkeypatch):
    """Photos, a PNG screenshot, a video, a Live Photo pair, an .aae sidecar and an unknown file: one library row per file."""
    import shutil
    import subprocess

    from PIL import Image

    paths = make_project(tmp_path)
    media = tmp_path / "folder"
    media.mkdir()
    Image.new("RGB", (640, 480), "tomato").save(media / "IMG_1.jpeg")
    Image.new("RGB", (640, 480), "navy").save(media / "IMG_2.JPG")
    Image.new("RGB", (1170, 2532), "white").save(media / "Screenshot.PNG")
    Image.new("RGB", (640, 480), "gold").save(media / "IMG_3.jpeg")
    for name in ("IMG_4.MOV", "IMG_3.MOV"):  # IMG_3.MOV is the video half of a Live Photo
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10", "-t", "1", "-pix_fmt", "yuv420p", str(media / name)], check=True)
    (media / "IMG_1.AAE").write_text("<plist/>")
    (media / "notes.txt").write_text("hello")
    (media / ".gitkeep").write_text("")
    story = yaml.safe_load((paths["project"] / "story.yaml").read_text())
    story["media_dir"] = str(media)
    (paths["project"] / "story.yaml").write_text(yaml.safe_dump(story, allow_unicode=True))
    rep = dedupe.CurationReport(total=3, kept=3)
    monkeypatch.setattr(dedupe, "filter_assets", lambda assets, **k: (list(assets), rep))

    B.build_project(paths["project"], storyboard=paths["storyboard"], render=paths["render"], transcribe_fn=fake_transcriber(),
                    scan_manifest=tmp_path / "scan.json", read_ratings=False, say=lambda m: None)
    conn = db.connect(db.db_path(paths["project"]))
    rows = {r["asset_id"]: r for r in compute_library(conn, paths["project"], "demo")}
    files = sorted(p.name for p in media.iterdir() if p.is_file() and not p.name.startswith("."))
    assert len(files) == 8
    assert {n for n in rows if n in files} == set(files), "every file of the folder has a row"
    in_folder = [r[0] for r in conn.execute("SELECT asset_id FROM assets WHERE path LIKE ?", (str(media) + "/%",))]
    assert len(in_folder) == len(files) == len({r for r in in_folder if r in rows}), "the library count equals the number of files in the folder"
    assert rows["Screenshot.PNG"]["status"] == "junk" and "screenshot" in rows["Screenshot.PNG"]["reason"].lower()
    assert rows["IMG_1.AAE"]["status"] == "sidecar" and "IMG_1.jpeg" in rows["IMG_1.AAE"]["reason"]
    assert rows["IMG_3.MOV"]["status"] == "companion" and "IMG_3.jpeg" in rows["IMG_3.MOV"]["reason"]
    assert rows["notes.txt"]["status"] == "unsupported" and "not a media type" in rows["notes.txt"]["reason"]
    assert rows["IMG_1.jpeg"]["status"] in ("unused", "moment") and rows["IMG_4.MOV"]["status"] in ("unused", "moment")
    lib = build_library(conn, "demo", {}, list(rows.values()), {})
    assert len([x for x in lib if x["id"] in files]) == len(files)
    assert any(x["id"] == "IMG_1.AAE" and x["other"] for x in lib)


def test_photos_edit_sidecar_names_find_their_photo():
    from src.core.models import MediaAsset, MediaType
    from src.editorial.build import extra_files
    import tempfile, pathlib
    d = pathlib.Path(tempfile.mkdtemp())
    (d / "IMG_1679.HEIC").write_bytes(b"x")
    (d / "IMG_O1679.AAE").write_text("<plist/>")
    pool = {"IMG_1679.HEIC": MediaAsset(id="IMG_1679.HEIC", file_path=str(d / "IMG_1679.HEIC"), media_type=MediaType.PHOTO)}
    (x,) = extra_files(d, pool)
    assert x["kind"] == "sidecar" and "IMG_1679.HEIC" in x["reason"]
