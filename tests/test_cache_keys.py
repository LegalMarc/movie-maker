from pathlib import Path

import pytest

from src.core.models import MediaType, MotionEffect, TimelineClip
from src.render import color


def make_assembler(tmp_path):
    from src.render.assembler import VideoAssembler
    return VideoAssembler(tmp_path / "c", tmp_path / "o")


def clip(src, **kw):
    base = dict(clip_id="c1", asset_id="a", source_path=str(src), media_type=MediaType.PHOTO, duration_sec=2.4,
                motion_effect=MotionEffect.KEN_BURNS_ZOOM_IN)
    base.update(kw)
    return TimelineClip(**base)


def test_look_fingerprint_stable_and_named_in_luts():
    assert color.look_fingerprint() == color.look_fingerprint()
    paths = color.ensure_luts()
    assert color.look_fingerprint() in paths[color.GRADE_LUT].name
    for key in (color.IN_HLG_LUT, color.IN_SDR_LUT):
        from src.render import working
        assert working.fingerprint() in paths[key].name, "the input tables are named by the working space"
    with pytest.raises(ValueError):
        color.look_fingerprint("nope")


def test_clip_key_tracks_source_settings_look_and_solver(tmp_path, monkeypatch):
    src = tmp_path / "a.jpg"
    src.write_bytes(b"1" * 100)
    a = make_assembler(tmp_path)
    k0 = a.clip_key(clip(src))
    assert a.clip_key(clip(src)) == k0
    assert a.clip_key(clip(src, duration_sec=2.5)) != k0
    assert a.clip_key(clip(src, motion_effect=MotionEffect.KEN_BURNS_ZOOM_OUT)) != k0
    src.write_bytes(b"2" * 101)
    assert a.clip_key(clip(src)) != k0
    src.write_bytes(b"1" * 100)
    a._look_fp = "different-look"
    assert a.clip_key(clip(src)) != k0
    a._look_fp = color.look_fingerprint()
    a._frame_fp = "different-solver"
    assert a.clip_key(clip(src)) != k0


def test_video_key_tracks_in_point(tmp_path):
    src = tmp_path / "v.mov"
    src.write_bytes(b"v" * 50)
    a = make_assembler(tmp_path)
    v = dict(media_type=MediaType.VIDEO, source_in_sec=1.0)
    assert a.clip_key(clip(src, **v)) != a.clip_key(clip(src, **{**v, "source_in_sec": 1.5}))
