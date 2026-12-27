"""The generated project of ``movie-maker selftest``: what its files and manifest contain, without rendering it.

The checks here are quick (a few seconds). They hold the premises the end-to-end test relies on: the portrait clip
really carries a display matrix, the portrait photo really carries EXIF orientation 6, HEIC and JPEG carry time and
GPS in two places that the manifest turns into two chapters, and the scenes are far enough apart for the curator.
"""

import json
import subprocess

import pytest

from src.core import selftest_project as P
from src.core.manifest import ProjectManifest
from src.ingest.scanner import MediaScanner


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    root = tmp_path_factory.mktemp("selftest_media")
    for name in ("IMG_0001.jpg", "IMG_0002.heic", "IMG_0003.jpg"):
        a = next(x for x in P.ASSETS if x.name == name)
        P.write_photo(a, root / name)
    for name in ("VID_0002.mov",):
        a = next(x for x in P.ASSETS if x.name == name)
        P.write_video(a, root / name, root / "work", seconds=1.0)
    return root


def test_ten_assets_two_places_two_portrait_sources():
    assert len(P.ASSETS) == 10
    assert {a.chapter for a in P.ASSETS} == {"A", "B"}
    assert sorted(a.name for a in P.ASSETS if a.portrait) == ["IMG_0003.jpg", "VID_0002.mov"]
    kinds = {a.name.rsplit(".", 1)[1] for a in P.ASSETS}
    assert {"jpg", "heic", "mov"} <= kinds


def test_manifest_loads_and_has_two_chapters_with_scripts(tmp_path):
    story = tmp_path / "story.yaml"
    import yaml
    story.write_text(yaml.safe_dump(P.manifest_dict(tmp_path)))
    m = ProjectManifest.load(story)
    assert [c.id for c in m.chapters] == ["cluster_1", "cluster_2"]
    assert all(c.script.strip() for c in m.chapters)
    assert m.editorial.dialogue is False and m.map.ground is not None


def test_scanner_reads_exif_time_gps_and_orientation(media, tmp_path):
    got = {a.id: a for a in MediaScanner(media, cache_dir=tmp_path / "scan_cache").scan()}
    jpg, heic, portrait = got["IMG_0001.jpg"], got["IMG_0002.heic"], got["IMG_0003.jpg"]
    for a, want in ((jpg, P.PLACE_A), (heic, P.PLACE_A), (portrait, P.PLACE_A)):
        assert a.created_at is not None and a.created_at.year == 2025
        assert (a.gps_lat, a.gps_lon) == pytest.approx(want, abs=1e-3)
        assert a.camera_model == P.CAMERA
    assert portrait.orientation == 6 and portrait.width > portrait.height   # stored sideways
    assert jpg.orientation == 1


def test_portrait_video_is_stored_landscape_with_a_display_matrix(media):
    out = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:stream_side_data=rotation:format_tags",
         "-of", "json", str(media / "VID_0002.mov")], capture_output=True, text=True, check=True).stdout)
    st = out["streams"][0]
    assert (st["width"], st["height"]) == (1920, 1080)
    assert st["side_data_list"][0]["rotation"] == -90
    tags = out["format"]["tags"]
    assert tags["com.apple.quicktime.creationdate"].startswith("2025-05-24T14")
    assert "ISO6709" in "".join(tags)


def test_render_orientation_resolves_the_portrait_video_as_portrait(media):
    from src.render import orientation
    g = orientation.resolve(media / "VID_0002.mov")
    assert g.effective_rotation % 360 == 270 and g.display_size == (1080, 1920)


def test_scenes_are_upright_and_distinct():
    import numpy as np
    from src.render.orientation import uprightness
    imgs = [np.asarray(P.scene(480, 360, s)) for s in range(1, 11)]
    assert all(uprightness(i) > 0 or s == 8 for s, i in zip(range(1, 11), imgs))   # the sunset scene is the one warm sky
    assert all(not np.array_equal(a, b) for i, a in enumerate(imgs) for b in imgs[i + 1:])


def test_score_is_long_enough_and_quiet_enough(tmp_path):
    import soundfile as sf
    P.write_score(tmp_path / "s.wav", seconds=8.0)
    x, sr = sf.read(tmp_path / "s.wav")
    assert x.shape[1] == 2 and len(x) / sr == pytest.approx(8.0, abs=0.01)
    assert 0.05 < abs(x).max() < 0.9
