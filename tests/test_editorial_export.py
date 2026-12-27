import json
import re
import shutil
import subprocess

import pytest
from test_editorial_fixtures import fake_transcriber, make_project

from src.editorial import build as B
from src.editorial.export import APP_FILE, LIB_THUMB_PX, LIB_VIEW_PX, _video_thumb, export_review

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")

VO = [(0.0, 0.4, "We"), (0.4, 0.9, "landed"), (0.9, 1.1, "on"), (1.1, 1.6, "Elya"), (1.6, 2.1, "Verde")]


@pytest.fixture(autouse=True)
def fast_curation(monkeypatch):
    """No Vision analysis of the tiny fixture images."""
    from src.curate import dedupe
    monkeypatch.setattr(dedupe, "filter_assets", lambda assets, **k: (list(assets), dedupe.CurationReport(total=len(assets), kept=len(assets))))


@pytest.fixture
def exported(tmp_path):
    paths = make_project(tmp_path, with_media=True)
    B.build_project(paths["project"], storyboard=paths["storyboard"], render=paths["render"],
                    transcribe_fn=fake_transcriber({"vo_ch1_00000000.wav": VO}), scan_manifest=tmp_path / "none.json",
                    read_ratings=False, say=lambda m: None)
    (paths["project"] / "review").mkdir()
    (paths["project"] / "review" / "decisions.json").write_text(json.dumps({
        "schema": "movie-maker.review-decisions", "version": 1, "saved_at": "2026-10-04T10:00:00+00:00", "assets": {"a.jpg": {"must": True, "ts": {"must": "2026-10-04T10:00:00+00:00"}}},
        "comments": [], "lexicon": {}}))
    out = export_review(paths["project"], say=lambda m: None)
    return paths, out.parent


def test_export_writes_page_snapshot_and_media(exported):
    paths, out = exported
    assert (out / "index.html").read_text() == APP_FILE.read_text()
    snap = json.loads((out / "snapshot.json").read_text())
    assert (out / "snapshot.js").read_text().startswith("window.REVIEW_SNAPSHOTS = ")
    assert [s["id"] for s in snap["shots"]] == ["clip_e.jpg", "clip_a.jpg", "clip_b.mov", "clip_c.jpg", "clip_d.mov"]
    for s in snap["shots"]:
        assert (out / s["thumb"]).stat().st_size > 500
        assert bool(s.get("proxy")) == (s["type"] == "video")
        if s.get("proxy"):
            assert (out / s["proxy"]).stat().st_size > 1000
    b = snap["shots"][2]
    assert b["src_in"] == 0.5 and b["original"].startswith("file://") and b["camera"] == "Cam B"
    assert snap["totals"]["shots"] == 5 and abs(sum(c["share"] for c in snap["cameras"]) - 1) < 1e-6
    assert snap["chapters"][1]["sentences"][0]["audio"]
    assert (out / snap["chapters"][1]["sentences"][0]["audio"]).exists()
    assert snap["decisions"]["assets"]["a.jpg"]["must"] is True, "an unsaved decisions.json is carried into the page"
    assert (out / "pron_requests").is_dir() and (out / "pron_audio").is_dir()


def test_proxy_is_540p_of_the_whole_clip_and_shots_play_their_slice_from_it(exported):
    paths, out = exported
    snap = json.loads((out / "snapshot.json").read_text())
    b = snap["shots"][2]
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=height:format=duration", "-of", "json", str(out / b["proxy"])],
                       capture_output=True, text=True, check=True)
    info = json.loads(r.stdout)
    assert info["streams"][0]["height"] == 540
    assert float(info["format"]["duration"]) == pytest.approx(4.0, abs=0.3), "the whole clip, not the slice"
    assert b["proxy"].startswith("media/full/")
    assert snap["library"] and {x["id"] for x in snap["library"]} >= {"a.jpg", "b.mov"}
    assert all("motion" in x for x in snap["library"]), "every library entry says whether it is slow motion or a time-lapse (or neither)"
    lib = {x["id"]: x for x in snap["library"]}
    assert (out / lib["b.mov"]["thumb"]).stat().st_size > 500 and not lib["b.mov"]["view"], "a clip plays its proxy in the viewer, it has no separate picture"
    from PIL import Image
    with Image.open(out / lib["a.jpg"]["thumb"]) as t, Image.open(out / lib["a.jpg"]["view"]) as v:
        assert max(t.size) <= LIB_THUMB_PX and max(v.size) <= LIB_VIEW_PX, "the card picture is 800 px at most on the long side, the viewer's 1600 px"
    assert lib["a.jpg"]["view"].startswith("media/view/") and (out / "media" / "view").is_dir()
    assert LIB_VIEW_PX == 2 * LIB_THUMB_PX


def test_a_clips_library_picture_is_capped_on_its_long_side_portrait_or_landscape(tmp_path):
    from PIL import Image
    for name, size in (("land.mov", "320x180"), ("port.mov", "180x320")):
        src = tmp_path / name
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=d=1:s={size}:r=10", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src)], check=True)
        out = tmp_path / (name + ".jpg")
        _video_thumb(str(src), out, 0.0, 100, False)
        with Image.open(out) as im:
            assert max(im.size) == 100 and min(im.size) < 100, (name, im.size)


def test_reexport_reuses_media_and_prunes_stale_files(exported):
    paths, out = exported
    stale = out / "media" / "thumbs" / "old-12345678.jpg"
    stale.write_bytes(b"x")
    stale_view = out / "media" / "view" / "old-12345678.jpg"
    stale_view.write_bytes(b"x")
    before = {p.name: p.stat().st_mtime_ns for p in (out / "media" / "thumbs").iterdir() if p.name != stale.name}
    export_review(paths["project"], say=lambda m: None)
    assert not stale.exists() and not stale_view.exists(), "the viewer pictures are pruned like the library's"
    assert before == {p.name: p.stat().st_mtime_ns for p in (out / "media" / "thumbs").iterdir()}


def test_page_script_is_valid_javascript():
    node = shutil.which("node")
    if not node:
        pytest.skip("needs node")
    html = APP_FILE.read_text()
    body = re.findall(r"<script>(.*?)</script>", html, re.S)[-1]
    r = subprocess.run([node, "--check", "-"], input=body, text=True, capture_output=True)
    assert r.returncode == 0, r.stderr
