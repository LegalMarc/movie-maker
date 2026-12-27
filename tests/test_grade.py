"""C7: the Grade tab's export (before and after pictures, scopes, the automatic correction and its reasons) and the page's maths
against the Python original (the shaper, the look table, the saturation matrix, the scope counts, the grade checks), under node."""

import base64
import io
import json
import re
import shutil
import subprocess
import types
from pathlib import Path

import numpy as np
import pytest
import yaml
from test_editorial_fixtures import fake_transcriber, make_project

from src.editorial import build as B
from src.editorial import decisions as D
from src.editorial import grade as GR
from src.editorial.export import APP_FILE, export_review
from src.render import color, correction as C
from src.render import working as W

HAS_NODE = shutil.which("node") is not None
needs_node = pytest.mark.skipif(not HAS_NODE, reason="node not installed")
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
VO = [(0.0, 0.4, "We"), (0.4, 0.9, "landed"), (0.9, 1.1, "on"), (1.1, 1.6, "Elya"), (1.6, 2.1, "Verde")]


# ------------------------------------------------------------------------------------------------ scopes

def test_scope_counts_land_where_the_definitions_say():
    img = np.zeros((2, 3, 3), dtype=np.uint8)
    img[0, 0] = (255, 255, 255)                      # white: top of the waveform, the clipped band
    img[0, 1] = (0, 0, 0)                            # black: the crushed band
    img[0, 2] = (191, 0, 0)                          # 75 percent red: on its vectorscope target
    img[1, 0] = (224, 172, 150)                      # a skin tone: near the skin line
    img[1, 1] = img[1, 2] = (128, 128, 128)          # grey: the centre of the vectorscope
    wave = GR.waveform_hist(img)
    assert wave.shape == (256, GR.WAVE_COLS) and wave.sum() == 6
    assert wave[255].sum() == 1 and wave[0].sum() == 1 and wave[128].sum() == 2
    cfg = GR.scope_config()
    vec = GR.vector_hist(img)
    red = next(t for t in cfg["targets"] if t["name"] == "R")
    x, y = round(128 + red["cb"] * GR.VEC_SCALE), round(128 - red["cr"] * GR.VEC_SCALE)
    assert vec[y, x] == 1, "75 percent red sits on the R target"
    assert vec[128, 128] == 4, "white, black and the two greys carry no colour: the centre"
    ys, xs = np.nonzero(vec)
    skin = [(np.degrees(np.arctan2(128 - yy, xx - 128)) % 360) for yy, xx in zip(ys, xs) if vec[yy, xx] and abs(xx - 128) + abs(yy - 128) > 3 and (xx, yy) != (x, y)]
    assert any(abs(a - GR.SKIN_LINE_DEG) < 20 for a in skin), "a skin tone reads within the skin-tone tolerance of the line"
    bands = GR.band_index(GR.luma_codes(img))
    assert [GR.BANDS[i][0] for i in (bands[0, 0], bands[0, 1], bands[1, 1], bands[1, 0])] == ["clipped", "crushed", "mid", "skin range"]


def test_scope_pictures_have_the_documented_sizes():
    img = (np.random.default_rng(1).random((30, 40, 3)) * 255).astype(np.uint8)
    n = img.shape[0] * img.shape[1]
    assert GR.draw_waveform(GR.waveform_hist(img), n).size == (GR.WAVE_COLS, 256)
    assert GR.draw_vectorscope(GR.vector_hist(img), n).size == (GR.VEC_SIZE, GR.VEC_SIZE)
    assert GR.draw_false_colour(img).size == (40, 30)


def test_render_frame_is_the_films_arithmetic():
    lut = color._grade_lut("atlantic")
    enc = np.random.default_rng(2).random((6, 7, 3)).astype(np.float32)
    plain = GR.render_frame(enc, None, lut)
    assert np.array_equal(plain, np.clip(np.rint(color._apply_lut_tetrahedral(enc, lut) * 255), 0, 255).astype(np.uint8))
    bright = GR.render_frame(enc, C.resolve(None, grade=C.Grade(exposure_ev=1.0)), lut)
    assert bright.mean() > plain.mean() + 5
    grey = GR.render_frame(enc, C.Correction((1.0, 1.0, 1.0), 0.5), lut)
    assert np.abs(grey.astype(int) - plain.astype(int)).max() > 0
    mono = GR.render_frame(enc, C.Correction((1.0, 1.0, 1.0), 0.5001), lut)   # near-neutral saturation stays a valid picture
    assert mono.shape == plain.shape


def test_the_grade_tab_is_the_sdr_master():
    """O2 added outputs: the tab previews the SDR master and says so by name wherever an output parameter exists."""
    assert GR.OUTPUT == "sdr709" == color.DEFAULT_OUTPUT
    assert GR.lut_table("atlantic", None).shape == color._grade_lut("atlantic", None, "sdr709").shape
    assert GR.lut_key("atlantic", None) == f"grade_{color.output_fingerprint('atlantic', 'sdr709')}"


def test_the_lattice_ships_in_the_pages_order_at_full_size():
    lut = color._grade_lut("atlantic")
    assert lut.shape == (97, 97, 97, 3) == (color.LUT_SIZE,) * 3 + (3,)
    raw = np.frombuffer(base64.b64decode(GR.pack_lut(lut)), dtype="<u2").reshape(lut.shape)
    assert np.abs(raw / 65535.0 - lut).max() < 1e-5


# ------------------------------------------------------------------------------------------------ the export on a small project

@pytest.fixture(scope="module")
def project(tmp_path_factory):
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    from src.curate import dedupe
    tmp = tmp_path_factory.mktemp("grade")
    mp = pytest.MonkeyPatch()
    mp.setattr(dedupe, "filter_assets", lambda assets, **k: (list(assets), dedupe.CurationReport(total=len(assets), kept=len(assets))))
    paths = make_project(tmp, with_media=True)
    B.build_project(paths["project"], storyboard=paths["storyboard"], render=paths["render"], transcribe_fn=fake_transcriber({"vo_ch1_00000000.wav": VO}),
                    scan_manifest=tmp / "none.json", read_ratings=False, say=lambda m: None)
    (paths["project"] / "review").mkdir(exist_ok=True)
    mp.undo()
    paths["cache"] = tmp / "cache"
    return paths


def _rows(paths):
    from src.editorial.db import connect, current_run, db_path, jload
    conn = connect(db_path(paths["project"]))
    cur = current_run(conn)
    rows = [dict(r) for r in conn.execute("SELECT s.*, a.path FROM shots s JOIN assets a ON a.asset_id=s.asset_id WHERE s.run_id=? ORDER BY s.ord", (cur["run_id"],))]
    for r in rows:
        r["extra"] = jload(r["extra"], {})
    conn.close()
    return GR.shots_from_rows(rows)


def _decisions(paths, grade=None):
    doc = {"schema": "movie-maker.review-decisions", "version": 1, "saved_at": "2026-10-07T10:00:00+00:00", "assets": {}, "comments": [], "lexicon": {}}
    if grade is not None:
        doc["assets"]["a.jpg"] = {"grade": grade, "ts": {"grade": "2026-10-07T10:00:00+00:00"}}
    (paths["project"] / "review" / "decisions.json").write_text(json.dumps(doc))


def _mean_rgb(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64).mean(axis=(0, 1))


@needs_ffmpeg
def test_export_makes_a_before_and_after_pair_and_three_scopes_per_shot(project):
    out = project["project"] / "review"
    _decisions(project)
    block = GR.export_grade(_rows(project), project["project"], out, project["cache"], say=lambda m: None, jobs=2)
    assert sorted(block["shots"]) == ["clip_a.jpg", "clip_b.mov", "clip_c.jpg", "clip_d.mov", "clip_e.jpg"] and not block["errors"]
    s = block["shots"]["clip_a.jpg"]
    for k in ("before", "after", "wave", "vec", "fcol", "sig"):
        assert (out / s[k]).stat().st_size > 100, k
    from PIL import Image
    assert Image.open(out / s["after"]).size == (s["w"], s["h"]) and max(s["w"], s["h"]) == GR.IMG_SIDE
    assert Image.open(out / s["wave"]).size == (GR.WAVE_COLS, 256) and Image.open(out / s["vec"]).size == (GR.VEC_SIZE, GR.VEC_SIZE)
    assert s["auto"] is not None and len(s["auto"]["gain"]) == 3 and "reasons" in s["auto"] and s["warnings"] is not None
    assert block["luts"][s["lut"]]["n"] == color.LUT_SIZE and (out / block["luts"][s["lut"]]["src"]).exists()
    assert block["scopes"]["bands"][0]["name"] == "crushed" and block["caps"]["exposure_ev"] == [-2.0, 2.0]
    sig = (out / s["sig"]).read_text()
    assert sig.startswith('window.__gradeSig("clip_a.jpg", "data:image/png;base64,')
    png = base64.b64decode(re.search(r"base64,([^\"]+)", sig).group(1))
    assert Image.open(io.BytesIO(png)).format == "PNG" and Image.open(io.BytesIO(png)).size == (s["w"], s["h"])
    assert block["seconds"] >= 0


@needs_ffmpeg
def test_export_without_measuring_never_measures_and_shows_the_shots_as_not_measured(project, monkeypatch):
    """A plan-only iterate exports the page with ``measure=False``: only the C1 records already cached are read."""
    from src.render import correction_measure as CM

    def boom(*a, **k):
        raise AssertionError("a shot was measured")
    monkeypatch.setattr(CM, "analyse", boom)
    monkeypatch.setattr(CM, "read_video_frames", lambda *a, **k: [])     # the measurement's frames; the picture's own read goes through GR._signal_frame
    out = project["project"] / "review"
    _decisions(project)
    empty = project["cache"].parent / "empty_cache"
    block = GR.export_grade([s for s in _rows(project) if s.media_type == "photo"], project["project"], out, empty, say=lambda m: None, measure=False)
    assert block["shots"] and not block["errors"] and all(s["auto"] is None for s in block["shots"].values())
    assert not (empty / "correction").exists() or not list((empty / "correction").glob("*.json"))


@needs_ffmpeg
def test_the_orientation_decision_is_part_of_a_video_shots_pixel_key(project, monkeypatch):
    """read_video_frames rotates by the probe (the manifest's override or the picture's own check), so a different decision is a different frame
    and must name different files, or the page would keep showing the old rotation."""
    import src.render.assembler as A
    real = A.probe_video
    state = {"rot": 0}

    def fake(path, override=None):
        info = dict(real(path, override))
        info["rotation"] = state["rot"]
        info["geometry"] = types.SimpleNamespace(use_matrix=state["rot"] == 0)
        return info
    monkeypatch.setattr(A, "probe_video", fake)
    out = project["project"] / "review"
    _decisions(project)
    vids = [s for s in _rows(project) if s.media_type == "video"][:1]
    a = GR.export_grade(vids, project["project"], out, project["cache"], say=lambda m: None, measure=False)["shots"][vids[0].clip_id]["sig"]
    state["rot"] = 90
    b = GR.export_grade(vids, project["project"], out, project["cache"], say=lambda m: None, measure=False)["shots"][vids[0].clip_id]["sig"]
    assert a != b


@needs_ffmpeg
def test_a_shot_whose_export_raises_keeps_the_files_it_made_before(project, monkeypatch):
    out = project["project"] / "review"
    _decisions(project)
    rows = _rows(project)
    first = GR.export_grade(rows, project["project"], out, project["cache"], say=lambda m: None, measure=False)
    victim = first["shots"]["clip_a.jpg"]
    mine = sorted(p.name for p in (out / "media" / "grade").glob("clip_a.jpg-*"))
    assert len(mine) == 6

    def boom(*a, **k):
        raise RuntimeError("no frame")
    monkeypatch.setattr(GR, "render_frame", boom)
    monkeypatch.setattr(GR, "frame_code", lambda: "changed")       # every key moves, so every shot has to re-make its files, and fails
    second = GR.export_grade(rows, project["project"], out, project["cache"], say=lambda m: None, measure=False)
    assert "clip_a.jpg" in second["errors"] and "clip_a.jpg" not in second["shots"]
    assert set(mine) <= {p.name for p in (out / "media" / "grade").glob("clip_a.jpg-*")}, "the failed shot's earlier files were pruned"
    assert victim["after"]


@needs_ffmpeg
def test_the_pixel_source_png_is_lossless_and_untagged(project):
    """The page reads the encoded frame back through a canvas, so the PNG must carry no colour chunk a browser would act on (gAMA, iCCP, sRGB, cHRM)
    and must decode to exactly the 8-bit values the export meant (checked once in a browser)."""
    import struct
    from PIL import Image
    out = project["project"] / "review"
    _decisions(project)
    shots = [s for s in _rows(project) if s.clip_id in ("clip_a.jpg", "clip_b.mov")]
    block = GR.export_grade(shots, project["project"], out, project["cache"], say=lambda m: None, measure=False)
    for shot in shots:
        text = (out / block["shots"][shot.clip_id]["sig"]).read_text()
        png = base64.b64decode(re.search(r"base64,([^\"]+)", text).group(1))
        kinds, i = [], 8
        while i < len(png):
            n, k = struct.unpack(">I4s", png[i:i + 8])
            kinds.append(k.decode())
            i += 12 + n
        assert set(kinds) == {"IHDR", "IDAT", "IEND"}, kinds
        got = np.asarray(Image.open(io.BytesIO(png)))
        from src.render import assembler
        probe = lambda p: assembler.probe_video(Path(p))                              # noqa: E731
        enc, _ = GR._signal_frame(shot, probe, lambda p: Image.open(p))
        assert np.array_equal(got, np.clip(np.rint(enc * 255.0), 0, 255).astype(np.uint8))


@needs_ffmpeg
def test_a_manual_grade_changes_the_after_picture_only_and_a_second_export_reuses_everything(project):
    out = project["project"] / "review"
    _decisions(project)
    first = GR.export_grade(_rows(project), project["project"], out, project["cache"], say=lambda m: None)["shots"]["clip_a.jpg"]
    first_after, first_before = _mean_rgb(out / first["after"]), _mean_rgb(out / first["before"])
    stamp ={p.name: p.stat().st_mtime_ns for p in (out / "media" / "grade").iterdir()}
    again = GR.export_grade(_rows(project), project["project"], out, project["cache"], say=lambda m: None)["shots"]["clip_a.jpg"]
    assert again == {**first, "seconds": again["seconds"]}, "nothing changed: the same files and the same numbers"
    assert stamp == {p.name: p.stat().st_mtime_ns for p in (out / "media" / "grade").iterdir()}, "and no file was written again"
    _decisions(project, {"exposure_ev": 1.0, "temperature": 0.4, "tint": 0.0, "saturation": 0.6, "look_strength": 1.0, "auto": True})
    graded = GR.export_grade(_rows(project), project["project"], out, project["cache"], say=lambda m: None)["shots"]["clip_a.jpg"]
    assert graded["before"] == first["before"] and graded["sig"] == first["sig"], "the before picture and the pixel source do not depend on the grade"
    assert graded["after"] != first["after"] and graded["wave"] != first["wave"]
    assert _mean_rgb(out / graded["after"]).mean() > first_after.mean() + 10, "one stop up is brighter"
    assert graded["applied"]["saturation"] == 0.6 and graded["applied"]["gain"][0] > graded["applied"]["gain"][2], "warmer: red gain above blue"
    assert _mean_rgb(out / graded["before"]).tolist() == first_before.tolist()
    # the grade with the automatic correction off is the whole correction
    _decisions(project, {"exposure_ev": 0.0, "temperature": 0.0, "tint": 0.0, "saturation": 1.0, "look_strength": 1.0, "auto": False})
    off = GR.export_grade(_rows(project), project["project"], out, project["cache"], say=lambda m: None)["shots"]["clip_a.jpg"]
    assert off["applied"] is None, "no automatic part and no manual part: nothing is applied"
    assert off["auto"]["gain"] == first["auto"]["gain"], "the automatic values stay on show"
    _decisions(project)


@needs_ffmpeg
def test_the_pixels_of_a_video_shot_come_from_its_source_range_and_a_mood_has_its_own_table(project):
    out = project["project"] / "review"
    story = project["project"] / "story.yaml"
    original = story.read_text()
    try:
        _decisions(project)
        plain = GR.export_grade(_rows(project), project["project"], out, project["cache"], say=lambda m: None)
        data = yaml.safe_load(original)
        data["chapters"][0]["mood"] = {"name": "cool_mist", "intensity": 0.8}
        story.write_text(yaml.safe_dump(data, allow_unicode=True))
        moody = GR.export_grade(_rows(project), project["project"], out, project["cache"], say=lambda m: None)
    finally:
        story.write_text(original)
    a, b = plain["shots"]["clip_b.mov"], moody["shots"]["clip_b.mov"]
    assert a["lut"] != b["lut"] and "_m" in b["lut"] and "_m" not in a["lut"] and b["lut"] in moody["luts"]
    assert a["before"] != b["before"], "the before picture is the look, and the look includes the chapter's mood"
    assert plain["shots"]["clip_e.jpg"]["lut"] == moody["shots"]["clip_e.jpg"]["lut"], "the cold open has no chapter mood"
    assert moody["chapter_moods"]["ch1"] == {"name": "cool_mist", "intensity": 0.8}
    assert b["auto"]["gain"] != [1.0, 1.0, 1.0] or b["auto"]["reasons"] is not None


@needs_ffmpeg
def test_review_export_carries_the_grade_block_only_when_asked(project, monkeypatch):
    _decisions(project)
    out = project["project"] / "review"
    export_review(project["project"], proxies=False, library=False, film=False, say=lambda m: None)
    assert "grade" not in json.loads((out / "snapshot.json").read_text())
    export_review(project["project"], proxies=False, library=False, film=False, grade=True, cache_dir=project["cache"], say=lambda m: None)
    snap = json.loads((out / "snapshot.json").read_text())
    assert snap["grade"]["version"] == GR.GRADE_EXPORT_VERSION and len(snap["grade"]["shots"]) == 5
    assert snap["story"]["moods"] and "mood" in snap["story"]["chapters"][0]
    assert (out / "index.html").read_text() == APP_FILE.read_text()
    assert snap["decisions"]["assets"].get("a.jpg", {}).get("grade") is None


def test_colour_warnings_come_from_the_qa_report_when_there_is_one(tmp_path):
    master = tmp_path / "film.mp4"
    (tmp_path / "film.qa.json").write_text(json.dumps({"checks": [
        {"name": "colour: clipped highlights", "data": {"flagged": [{"clip_id": "c1", "clip": 0.2}], "items": ["c1 at 4.0 s: 20 percent of the frame is at or near white"]}},
        {"name": "sideways frames", "data": {"flagged": [{"clip_id": "c2"}]}}]}))
    w = GR._warnings_from_report(str(master))
    assert w == {"c1": [{"check": "clipped highlights", "text": "c1 at 4.0 s: 20 percent of the frame is at or near white"}]}
    assert GR._warnings_from_report(str(tmp_path / "none.mp4")) is None and GR._warnings_from_report(None) is None


def test_colour_warnings_without_a_report_use_the_c8_functions_on_the_after_frames():
    rows = []
    white = np.full((40, 60, 3), 255, dtype=np.uint8)
    black = np.zeros((40, 60, 3), dtype=np.uint8)
    mid = np.full((40, 60, 3), 120, dtype=np.uint8)
    for i, im in enumerate((white, black, mid)):
        rows.append((GR.ShotIn(f"c{i}", f"a{i}", "ch1", "/x", "photo", 0.0, 0.0, 1.0), im))
    w = GR.own_warnings(rows)
    assert {x["check"] for x in w["c0"]} == {"clipped highlights"} and {x["check"] for x in w["c1"]} == {"crushed blacks"} and "c2" not in w


# ------------------------------------------------------------------------------------------------ the page's maths against the original

def _math_block():
    s = APP_FILE.read_text(encoding="utf-8")
    assert "/* ---- Grade maths" in s and "/* ---- end grade maths */" in s
    return s[s.index("/* ---- Grade maths"):s.index("/* ---- end grade maths */")]


def _node(tmp_path, body, data=None):
    (tmp_path / "in.json").write_text(json.dumps(data or {}))
    f = tmp_path / "t.js"
    f.write_text("const fs = require('fs'); const IN = JSON.parse(fs.readFileSync(" + json.dumps(str(tmp_path / "in.json")) + ", 'utf8'));\n" + _math_block() + "\n" + body)
    r = subprocess.run(["node", str(f)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


CORRECTIONS = [((1.0, 1.0, 1.0), 1.0), ((1.12, 1.0, 0.9), 0.8), ((0.7, 0.8, 0.95), 1.4), ((1.9, 1.5, 1.2), 1.0)]


def _lattice(mood_name):
    from src.render import mood as moodlib
    mood = None if mood_name is None else moodlib.resolve(moodlib.MoodSpec(name=mood_name, intensity=0.8))
    return color._grade_lut("atlantic", mood)


@needs_node
@pytest.mark.parametrize("mood_name", [None, "cool_mist"])
def test_the_pages_picture_matches_the_renderers_to_one_code(tmp_path, mood_name):
    """The gate for the port: the page's shaper, tetrahedral lattice lookup and saturation against ``render_frame`` (the real C9 functions)
    on the same encoded pixels, at four corrections, with and without a mood."""
    lut = _lattice(mood_name)
    rng = np.random.default_rng(5)
    enc = np.clip(np.concatenate([rng.random((400, 3)), np.array([[0, 0, 0], [1, 1, 1], [0.5, 0.5, 0.5], [0.9, 0.2, 0.1], [0.05, 0.4, 0.9], [0.3, 0.3, 0.3], [0.7, 0.7, 0.7]])]), 0, 1).astype(np.float32)
    cases = []
    for gain, sat in CORRECTIONS:
        expect = GR.render_frame(enc[None], C.Correction(gain, sat), lut)[0]
        cases.append({"gain": list(gain), "sat": sat, "expect": expect.tolist()})
    out = _node(tmp_path, """
const lut = unpackLut(IN.n, IN.lut, atob), enc = Float32Array.from(IN.enc), npx = enc.length / 3, res = [];
for (const c of IN.cases) {
  const o = new Uint8ClampedArray(npx * 4), ident = c.gain.every(x => x === 1);
  gradePixels(enc, npx, ident ? null : shaperTable(c.gain), null, lut, c.sat, o);
  const d = []; for (let i = 0; i < npx; i++) d.push([o[i * 4], o[i * 4 + 1], o[i * 4 + 2]]); res.push(d);
}
console.log(JSON.stringify(res));
""", {"n": lut.shape[0], "lut": GR.pack_lut(lut), "enc": enc.ravel().tolist(), "cases": cases})
    for c, got in zip(cases, out):
        diff = np.abs(np.array(got) - np.array(c["expect"]))
        assert diff.max() <= 1, f"gain {c['gain']} sat {c['sat']}: worst difference {diff.max()} codes"
        assert diff.mean() < 0.1


@needs_node
def test_the_pages_shaper_is_the_renderers_shaper(tmp_path):
    gains = [(1.0, 1.0, 1.0), (1.2, 1.0, 0.85), (0.6, 0.9, 1.4), (2.5, 1.8, 1.1)]
    expect = [C.shaper_table(C.Correction(g)).tolist() for g in gains]
    out = _node(tmp_path, "console.log(JSON.stringify(IN.gains.map(g => Array.from(shaperTable(g)))));", {"gains": gains})
    for e, g in zip(expect, out):
        assert np.abs(np.array(e).ravel() - np.array(g)).max() < 2e-6
    assert C.SHAPER_SIZE == 2048


@needs_node
def test_the_pages_constants_are_the_originals(tmp_path):
    out = _node(tmp_path, "console.log(JSON.stringify({caps: GRADE_CAPS, neutral: GRADE_NEUTRAL, n: SHAPER_SIZE, t: TEMP_GAIN, ti: TINT_GAIN, luma: LUMA709, luma2020: LUMA2020, w0: ENC_W0, wmax: ENC_WMAX, L: ENC_L}));")
    assert out["caps"] == {k: list(v) for k, v in C.GRADE_CAPS.items()}
    assert out["neutral"] == C.Grade().model_dump()
    assert (out["n"], out["t"], out["ti"]) == (C.SHAPER_SIZE, C.TEMP_GAIN, C.TINT_GAIN) and out["luma"] == list(GR.LUMA_W)
    assert out["luma2020"] == list(W.LUMA_2020) and (out["w0"], out["wmax"]) == (W.ENC_W0, W.ENC_WMAX) and abs(out["L"] - W._ENC_L) < 1e-12
    assert GR.scope_config()["luma"] == out["luma"]


@needs_node
def test_the_pages_encoding_round_trips_the_renderers(tmp_path):
    xs = np.linspace(0, 1, 41)
    out = _node(tmp_path, "console.log(JSON.stringify({dec: IN.xs.map(decodeEnc), enc: IN.ws.map(encodeLin)}));", {"xs": xs.tolist(), "ws": [0.0, 0.001, 0.01, 0.18, 1.0, 3.0, 4.0, 9.0]})
    assert np.allclose(out["dec"], W.decode(xs), rtol=1e-12, atol=1e-15)
    assert np.allclose(out["enc"], W.encode(np.array([0.0, 0.001, 0.01, 0.18, 1.0, 3.0, 4.0, 9.0])), rtol=1e-12, atol=1e-15)


GRADES = [None, {}, {"exposure_ev": 0.5}, {"exposure_ev": 2.0, "temperature": -1, "tint": 1, "saturation": 1.5, "look_strength": 0, "auto": False},
          {"exposure_ev": 2.01}, {"exposure_ev": -2.5}, {"temperature": 1.2}, {"tint": -1.01}, {"saturation": 0.49}, {"saturation": 1.51}, {"look_strength": 1.1},
          {"highlights": 1.0}, {"highlights": -1.0}, {"highlights": 1.01}, {"highlights": -1.01}, {"look_strength": -0.1}, {"colour": 1}, {"auto": "yes"}, {"exposure_ev": "1"}, {"exposure_ev": None}, [], 3]


@needs_node
def test_the_page_accepts_and_refuses_the_grades_the_ranges_accept_and_refuse(tmp_path):
    out = _node(tmp_path, "console.log(JSON.stringify(IN.grades.map(g => gradeCheck(g))));", {"grades": GRADES})
    for g, msg in zip(GRADES, out):
        if isinstance(g, dict) and any(isinstance(v, str) for v in g.values()):
            continue                                  # pydantic reads the string "1" as a number; the page refuses it, which is the safer side
        if g is None:
            ok = True
        elif isinstance(g, dict):
            try:
                C.Grade.model_validate(g)
                ok = True
            except ValueError:
                ok = False
        else:
            ok = False                                # not an object
        assert (msg == "") == ok, f"{g!r}: page says {msg!r}, pydantic says {'ok' if ok else 'refuse'}"


@needs_node
def test_what_the_page_stores_is_a_grade_the_decisions_file_and_the_renderer_accept(tmp_path):
    inputs = [{"exposure_ev": 0.3333333, "temperature": -0.2, "saturation": 1.1}, {"auto": False}, {"look_strength": 0.5}, {}, {"exposure_ev": 0, "saturation": 1}]
    out = _node(tmp_path, "console.log(JSON.stringify(IN.g.map(g => gradeStore(g))));", {"g": inputs})
    assert out[3] is None and out[4] is None, "a neutral grade is stored as no grade"
    for stored in (out[0], out[1], out[2]):
        assert set(stored) == set(C.Grade().model_dump()) and stored == C.Grade.model_validate(stored).model_dump()
        doc = D.empty_doc("p")
        doc["assets"] = {"a.jpg": {"grade": stored, "ts": {"grade": "2026-10-07T10:00:00+00:00"}}}
        D.validate_doc(doc)
        st, changes = D.merge(D.empty_state(), doc)
        assert st["assets"]["a.jpg"]["grade"] == stored and changes[0].field == "grade"
    assert out[0]["exposure_ev"] == 0.3333, "rounded: slider noise is not stored"
    undo = D.empty_doc("p")
    undo["assets"] = {"a.jpg": {"grade": None, "ts": {"grade": "2026-10-07T11:00:00+00:00"}}}
    D.validate_doc(undo)                              # resetting a grade writes null, which the file accepts


def _resolve_cases():
    """(auto, spec, grade, mood) cases for the page's port of ``correction.resolve``: no curve, a measured curve with exposure raised on its account
    (``ev`` above ``ev_plain``), highlights at -1, 0 and +1 on a curved clip and on a clip with none, auto off, a half-strength project, a mood."""
    plain = C.Auto(wb=(1.05, 1.0, 0.95), ev=0.3, confidence=0.7)
    curved = C.Auto(wb=(1.04, 1.0, 0.96), ev=0.45, confidence=0.8, tone=(0.303, 0.45, 0.0), ev_plain=0.1)
    lifted = C.Auto(wb=(0.97, 1.0, 1.03), ev=0.2, confidence=0.6, tone=(0.42, 0.3, 0.25), ev_plain=-0.05)
    out = [(plain, C.CorrectionSpec(), None, False), (plain, C.CorrectionSpec(strength=0.5), C.Grade(exposure_ev=0.5, temperature=0.4, tint=-0.3, saturation=1.2), False),
           (plain, C.CorrectionSpec(), C.Grade(exposure_ev=-0.5, auto=False, temperature=0.4), True), (C.Auto(wb=(0.93, 1.0, 1.1), ev=-0.4, confidence=0.5), C.CorrectionSpec(), C.Grade(tint=0.8), True),
           (curved, C.CorrectionSpec(), None, False), (curved, C.CorrectionSpec(strength=0.6), None, True), (lifted, C.CorrectionSpec(), C.Grade(exposure_ev=0.2), False),
           (curved, C.CorrectionSpec(), C.Grade(auto=False, highlights=-1.0), False)]
    for hl in (-1.0, -0.5, 0.0, 0.5, 1.0):
        out += [(curved, C.CorrectionSpec(), C.Grade(highlights=hl), False), (lifted, C.CorrectionSpec(), C.Grade(highlights=hl, exposure_ev=0.3, saturation=0.9), True),
                (plain, C.CorrectionSpec(), C.Grade(highlights=hl), False), (None, C.CorrectionSpec(), C.Grade(highlights=hl), False)]
    return out


@needs_node
def test_the_pages_correction_is_what_the_render_resolves_curve_and_exposure_included(tmp_path):
    inputs = []
    for auto, spec, grade, mood in _resolve_cases():
        r = C.resolve(auto, spec, grade, mood=mood)
        inputs.append({"parts": GR.auto_parts(auto, spec, mood), "grade": None if grade is None else grade.model_dump(), "on": bool(spec.enabled and spec.strength > 0 and auto is not None),
                       "gain": list(r.gain) if r else [1, 1, 1], "sat": r.saturation if r else 1.0,
                       "tone": list(r.tone.params) if r and not r.tone.is_identity() else None})
    out = _node(tmp_path, "console.log(JSON.stringify(IN.cases.map(c => finalCorrection(c.parts, c.grade, c.on))));", {"cases": inputs})
    assert len(out) > 25
    for c, got in zip(inputs, out):
        assert np.allclose(got["gain"], c["gain"], atol=1e-9) and got["sat"] == c["sat"], c
        if c["tone"] is None:
            assert got["tone"] is None, c
        else:
            assert np.allclose(got["tone"], c["tone"], atol=1e-6), c


@needs_node
def test_the_pages_tone_table_is_the_renderers(tmp_path):
    """The page builds the 49-point tone table from the curve's three numbers (nothing is shipped): it must be ``working.tone_table``."""
    params = [(0.303, 0.45, 0.0), (0.42, 0.3, 0.25), (0.303, -0.1, 0.0), (0.303, 0.6, 1.0), (0.25, 1.0, 0.0)]
    out = _node(tmp_path, "console.log(JSON.stringify(IN.p.map(q => Array.from(toneTable(q).data))));", {"p": params})
    for q, got in zip(params, out):
        ref = W.tone_table(W.Tone("highlight", q))
        assert np.abs(np.array(got).reshape(ref.shape) - ref).max() < 2e-6, q


@needs_node
@pytest.mark.parametrize("mood_name", [None, "cool_mist"])
def test_the_pages_picture_of_a_curved_clip_matches_the_renderers_to_one_code(tmp_path, mood_name):
    """The whole chain on curved clips and highlights at -1, 0 and +1: ``resolve``, the shaper, the tone table, the lattice and the saturation, the
    page against ``render_frame`` (which calls the real C6 and C9 functions)."""
    lut = _lattice(mood_name)
    rng = np.random.default_rng(11)
    enc = np.clip(np.concatenate([rng.random((500, 3)), rng.random((300, 3)) * 0.4 + 0.6, np.array([[1, 1, 1], [0.9, 0.95, 1.0], [0.85, 0.85, 0.3], [0.05, 0.05, 0.05], [0, 0, 0]])]), 0, 1).astype(np.float32)
    cases, inputs = [], []
    for auto, spec, grade, mood in _resolve_cases():
        if auto is None:
            continue
        r = C.resolve(auto, spec, grade, mood=mood)
        cases.append(GR.render_frame(enc[None], r, lut)[0].tolist())
        inputs.append({"parts": GR.auto_parts(auto, spec, mood), "grade": None if grade is None else grade.model_dump(), "on": bool(spec.enabled and spec.strength > 0)})
    out = _node(tmp_path, """
const lut = unpackLut(IN.n, IN.lut, atob), enc = Float32Array.from(IN.enc), npx = enc.length / 3, res = [];
for (const c of IN.cases) {
  const k = finalCorrection(c.parts, c.grade, c.on), o = new Uint8ClampedArray(npx * 4);
  gradePixels(enc, npx, hasShaper(k.gain) ? shaperTable(k.gain) : null, k.tone ? toneTable(k.tone) : null, lut, k.sat, o);
  const d = []; for (let i = 0; i < npx; i++) d.push([o[i * 4], o[i * 4 + 1], o[i * 4 + 2]]); res.push(d);
}
console.log(JSON.stringify(res));
""", {"n": lut.shape[0], "lut": GR.pack_lut(lut), "enc": enc.ravel().tolist(), "cases": inputs})
    worst = 0.0
    for expect, got, c in zip(cases, out, inputs):
        diff = np.abs(np.array(got) - np.array(expect))
        worst = max(worst, float(diff.max()))
        assert diff.max() <= 1, f"{c}: worst difference {diff.max()} codes"
        assert diff.mean() < 0.1
    assert len(cases) > 20


@needs_node
def test_a_chapter_offset_adds_to_each_shots_own_grade_and_refuses_what_leaves_the_ranges(tmp_path):
    shots = {"a": None, "b": {"exposure_ev": 0.5, "temperature": 0.2, "saturation": 1.2, "auto": False}, "c": {"exposure_ev": 1.8}}
    off = {"exposure_ev": 0.4, "temperature": -0.1, "tint": 0.05, "saturation": 0.9}
    out = _node(tmp_path, "console.log(JSON.stringify(Object.fromEntries(Object.entries(IN.shots).map(([k, g]) => [k, gradeOffsetApply(g, IN.off)]))));", {"shots": shots, "off": off})
    assert out["a"]["grade"] == {"exposure_ev": 0.4, "temperature": -0.1, "tint": 0.05, "saturation": 0.9, "look_strength": 1, "highlights": 0, "auto": True}
    assert out["b"]["grade"] == {"exposure_ev": 0.9, "temperature": 0.1, "tint": 0.05, "saturation": 1.08, "look_strength": 1, "highlights": 0, "auto": False}, "added to what the shot has, auto stays"
    assert "error" in out["c"] and "exposure_ev" in out["c"]["error"], "1.8 + 0.4 is outside the range: refused, not clamped"
    for k in ("a", "b"):
        C.Grade.model_validate(out[k]["grade"])


@needs_node
def test_the_pages_live_clipped_and_crushed_shares_are_c8s(tmp_path):
    """The page's live numbers use C8's own measure: raw Rec.709 luma against the thresholds, so a pixel within half a code
    of a threshold counts as C8 counts it (not as the waveform's rounded code would)."""
    from src.qa import colour as Q
    rng = np.random.default_rng(3)
    img = (rng.random((31, 41, 3)) * 255).astype(np.uint8)
    img[:6] = 255
    img[-4:] = 0
    img[10, :, :] = (250, 249, 250)   # luma 249.28: rounds to code 249 but sits under C8's raw 250 either way
    img[11, :, :] = (251, 249, 251)   # luma 249.57: the rounded code is 250, C8 does not count it
    img[12, :, :] = (6, 7, 6)         # luma 6.72: rounded 7, not crushed in either; (6, 6, 7) below is 6.07
    img[13, :, :] = (6, 6, 7)
    cfg = GR.scope_config()
    assert cfg["clip_warn"] == 0.03 and cfg["crush_warn"] == 0.05, "the thresholds the page colours its live numbers by are C8's"
    y = Q.luma(img)
    expect = [float((y >= Q.CLIP_CODE).mean()), float((y <= Q.CRUSH_CODE).mean())]
    assert cfg["clip_code"] == Q.CLIP_CODE and cfg["crush_code"] == Q.CRUSH_CODE
    rgba = np.concatenate([img, np.full(img.shape[:2] + (1,), 255, np.uint8)], axis=-1)
    out = _node(tmp_path, "console.log(JSON.stringify(clipCrushShares(Uint8ClampedArray.from(IN.rgba), IN.px, IN.clip, IN.crush)));",
                {"rgba": rgba.ravel().tolist(), "px": img.shape[0] * img.shape[1], "clip": cfg["clip_code"], "crush": cfg["crush_code"]})
    assert np.allclose(out, expect, atol=1e-12) and out[0] > 0.1 and out[1] > 0.05

def _grade_files(block):
    """Every file a Grade block points at (the strings under media/grade/)."""
    found = set()

    def walk(o):
        if isinstance(o, str) and o.startswith("media/grade/"):
            found.add(o.split("/", 2)[2])
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
    walk(block)
    return found


@needs_ffmpeg
def test_two_runs_exported_into_one_folder_keep_each_others_files_when_pruned_once(project):
    """The page's default run and the database's current run both get a Grade block: one run's prune must not delete the other's pictures."""
    out = project["project"] / "review"
    _decisions(project)
    rows = _rows(project)
    run_a, run_b = rows, rows[1:]                      # the second cut dropped its first shot
    gone = rows[0].clip_id
    # the default prune of the second export deletes what only the first run names (why a shared keep set exists)
    a = GR.export_grade(run_a, project["project"], out, project["cache"], say=lambda m: None, measure=False)
    only_a = {f for f in _grade_files(a) if f.startswith(gone)}
    assert only_a and all((out / "media" / "grade" / f).exists() for f in only_a)
    GR.export_grade(run_b, project["project"], out, project["cache"], say=lambda m: None, measure=False)
    assert not any((out / "media" / "grade" / f).exists() for f in only_a), "an unshared prune removes the other run's files"
    # with a shared keep set and one prune at the end, every file either block names is still there
    keep = set()
    a = GR.export_grade(run_a, project["project"], out, project["cache"], say=lambda m: None, measure=False, keep=keep, prune=False)
    b = GR.export_grade(run_b, project["project"], out, project["cache"], say=lambda m: None, measure=False, keep=keep, prune=False)
    GR.prune_dir(out, keep)
    named = _grade_files(a) | _grade_files(b)
    assert named and all((out / "media" / "grade" / f).exists() for f in named)
    assert {f.name for f in (out / "media" / "grade").iterdir()} == keep, "and nothing neither run names is left"
