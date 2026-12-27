import shutil
import subprocess

import numpy as np
import pytest

from src.render import orientation as O

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")


def make_clip(path, rotation, sky_up=True, w=640, h=360):
    """A coded-landscape clip: blue sky band on top (or bottom), green ground, a red box in the top-left."""
    sky, ground = ("0x3080ff", "0x308030") if sky_up else ("0x308030", "0x3080ff")
    base = path.with_suffix(".base.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c={sky}:s={w}x{h}:d=1:r=10",
                    "-vf", f"drawbox=y={h//2}:w={w}:h={h//2}:color={ground}:t=fill,drawbox=x=0:y=0:w=80:h=60:color=red:t=fill",
                    "-pix_fmt", "yuv420p", str(base)], check=True)
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if rotation:
        cmd += ["-display_rotation", str(rotation)]
    cmd += ["-i", str(base), "-c", "copy", str(path)]
    subprocess.run(cmd, check=True)
    return path


def frame(path, extra=()):
    r = subprocess.run(["ffmpeg", "-v", "error", *extra, "-i", str(path), "-frames:v", "1", "-vf", "scale=160:-2,format=rgb24",
                        "-f", "rawvideo", "-"], capture_output=True, check=True)
    a = np.frombuffer(r.stdout, np.uint8)
    return a


def test_probe_reads_display_rotation(tmp_path):
    p = make_clip(tmp_path / "r.mp4", -90)
    assert O.probe(p) == (640, 360, -90)
    assert O.probe(make_clip(tmp_path / "n.mp4", 0))[2] == 0


@pytest.mark.parametrize("rotation", [-90, 90, 180])
def test_display_filter_matches_ffmpeg_autorotate(tmp_path, rotation):
    """Our explicit rotation equals what ffmpeg's autorotate (the display matrix) produces."""
    p = make_clip(tmp_path / "r.mp4", rotation)
    auto = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-frames:v", "1", "-vf", "format=rgb24", "-f", "rawvideo", "-"],
                          capture_output=True, check=True).stdout
    mine = subprocess.run(["ffmpeg", "-v", "error", "-noautorotate", "-i", str(p), "-frames:v", "1",
                           "-vf", O.display_filter(rotation) + "format=rgb24", "-f", "rawvideo", "-"],
                          capture_output=True, check=True).stdout
    assert len(auto) == len(mine)
    assert np.abs(np.frombuffer(auto, np.uint8).astype(int) - np.frombuffer(mine, np.uint8)).mean() < 3.0


def test_geometry_display_size_swaps_for_quarter_turns(tmp_path):
    g = O.resolve(make_clip(tmp_path / "r.mp4", -90, sky_up=False), override="matrix")
    assert g.use_matrix and g.display_size == (360, 640)
    g = O.resolve(make_clip(tmp_path / "r2.mp4", -90, sky_up=False), override="coded")
    assert not g.use_matrix and g.display_size == (640, 360)


def test_matrix_contradicting_the_picture_is_ignored(tmp_path):
    # coded frame is upright (sky on top) but the matrix would lay it on its side: ignore the matrix
    wrong = make_clip(tmp_path / "wrong.mp4", -90, sky_up=True)
    g = O.resolve(wrong)
    assert not g.use_matrix and g.score_coded > g.score_matrix
    # a clip whose matrix puts the sky on top is honoured: sky is left of the coded frame's content when rotated
    right = tmp_path / "right.mp4"
    base = tmp_path / "right.base.mp4"
    # sky on the coded LEFT half: a -90 matrix (clockwise quarter turn) puts it on top
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=0x308030:s=640x360:d=1:r=10", "-vf",
                    "drawbox=x=0:w=320:h=360:color=0x3080ff:t=fill", "-pix_fmt", "yuv420p", str(base)], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-display_rotation", "-90", "-i", str(base), "-c", "copy", str(right)], check=True)
    g2 = O.resolve(right)
    assert g2.use_matrix


def test_rendered_shot_orientation_matches_decision(tmp_path):
    from src.core.models import MediaType, TimelineClip
    from src.render.assembler import VideoAssembler

    a = VideoAssembler(tmp_path / "c", tmp_path / "o")
    p = make_clip(tmp_path / "r.mp4", -90, sky_up=True)
    clip = TimelineClip(clip_id="c", asset_id="r", source_path=str(p), media_type=MediaType.VIDEO, duration_sec=0.5)
    out = tmp_path / "out.mov"   # the render intermediate is ProRes in a QuickTime file
    a._render_video(clip, out)  # matrix is ignored (picture is upright), so the 16:9 frame stays landscape with sky on top
    px = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-frames:v", "1", "-vf", "scale=48:27,format=rgb24", "-f", "rawvideo", "-"],
                        capture_output=True, check=True).stdout
    img = np.frombuffer(px, np.uint8).reshape(27, 48, 3).astype(float)
    assert img[:5, 10:38, 2].mean() > img[-5:, 10:38, 2].mean() + 20   # blue sky on top, green ground below
