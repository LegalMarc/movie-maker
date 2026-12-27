"""R8: originals are read-only. The guard helper, and a static audit of src/ so a writer on an original cannot come back."""
import ast
import re
import subprocess
from pathlib import Path

import pytest

from src.core import safety
from src.core.safety import MediaWriteError

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def media(tmp_path, monkeypatch):
    m = tmp_path / "inputs" / "media"
    (m / "sub").mkdir(parents=True)
    monkeypatch.setattr(safety.config, "MEDIA_DIR", m)
    monkeypatch.setattr(safety, "_REGISTERED", [])
    return m


# ------------------------------------------------------------------------------------------------ the guard

def test_paths_inside_the_media_folder_are_refused(media, tmp_path):
    for p in (media / "IMG_1.mov", media / "sub" / "new.mp4", media, media / "does" / "not" / "exist.png"):
        with pytest.raises(MediaWriteError):
            safety.assert_not_in_media(p)
    for p in (tmp_path / "outputs" / "film.mp4", tmp_path / "inputs" / "media_other" / "x.mp4", tmp_path / "inputs" / "x"):
        assert safety.assert_not_in_media(p) == p


def test_dotdot_and_symlinks_cannot_reach_the_media_folder(media, tmp_path):
    with pytest.raises(MediaWriteError):
        safety.assert_not_in_media(tmp_path / "outputs" / ".." / "inputs" / "media" / "a.mp4")
    link = tmp_path / "outputs"
    link.mkdir()
    (link / "shortcut").symlink_to(media, target_is_directory=True)
    with pytest.raises(MediaWriteError):
        safety.assert_not_in_media(link / "shortcut" / "film.mp4")


def test_registered_roots_count_too(media, tmp_path):
    other = tmp_path / "external_drive" / "trip"
    other.mkdir(parents=True)
    safety.assert_not_in_media(other / "a.mp4")
    safety.register_media_root(other)
    with pytest.raises(MediaWriteError):
        safety.assert_not_in_media(other / "a.mp4")


def test_only_xmp_sidecars_may_sit_beside_the_media(media):
    assert safety.assert_sidecar_beside_media(media / "IMG_1.xmp")
    for n in ("IMG_1.mov", "IMG_1.jpg", "IMG_1.heic"):
        with pytest.raises(MediaWriteError):
            safety.assert_sidecar_beside_media(media / n)


def test_command_outputs_ffmpeg_and_sips():
    assert safety.command_outputs(["ffmpeg", "-y", "-i", "in.mov", "-c:v", "libx264", "out.mp4"]) == ["out.mp4"]
    assert safety.command_outputs(["ffmpeg", "-i", "in.mov", "-f", "rawvideo", "-"]) == []
    assert safety.command_outputs(["ffmpeg", "-i", "in.mov", "-f", "null", "/dev/null"]) == []
    assert safety.command_outputs(["sips", "-s", "format", "png", "a.dng", "--out", "b.png"]) == ["b.png"]
    assert safety.command_outputs(["sips", "-g", "pixelWidth", "a.dng"]) == []
    with pytest.raises(MediaWriteError, match="in place"):
        safety.command_outputs(["sips", "-s", "format", "png", "a.dng"])      # no --out: sips would overwrite the original
    with pytest.raises(MediaWriteError, match="in place"):
        safety.command_outputs(["sips", "-Z", "1600", "a.heic"])
    assert safety.command_outputs(["ffprobe", "-v", "error", "a.mov"]) == []


def test_run_refuses_before_starting_the_process(media, monkeypatch):
    called = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: called.append(a))
    with pytest.raises(MediaWriteError):
        safety.run(["ffmpeg", "-y", "-i", str(media / "a.mov"), str(media / "a_copy.mov")])
    with pytest.raises(MediaWriteError):
        safety.run(["ffmpeg", "-y", "-i", str(media / "a.mov"), str(media / "a.mov")])      # re-encoding an original over itself
    with pytest.raises(MediaWriteError):
        safety.run(["sips", "-s", "format", "jpeg", str(media / "a.heic")])
    assert called == []
    safety.run(["ffmpeg", "-y", "-i", str(media / "a.mov"), str(media.parent / "out.mp4")])
    assert len(called) == 1


def test_assembler_refuses_media_folders_and_outputs_in_them(media, tmp_path):
    from src.render.assembler import VideoAssembler

    with pytest.raises(MediaWriteError):
        VideoAssembler(media / "cache", tmp_path / "out")
    with pytest.raises(MediaWriteError):
        VideoAssembler(tmp_path / "cache", media)
    asm = VideoAssembler(tmp_path / "cache", tmp_path / "out")
    with pytest.raises(MediaWriteError):
        asm.final_encode(tmp_path / "p.mp4", tmp_path / "a.wav", None, {}, 1.0, media / "film.mp4")
    from src.render.assembler import _run   # the DNG conversion goes through _run, which guards sips --out
    with pytest.raises(MediaWriteError):
        _run(["sips", "-s", "format", "png", str(media / "a.dng"), "--out", str(media / "a.png")])


def test_render_refuses_an_output_name_that_lands_in_the_media_folder(media, monkeypatch):
    from src.render import render_run

    monkeypatch.setattr(render_run, "OUTPUT_DIR", media)
    with pytest.raises(MediaWriteError):
        render_run.run_render(None, media, "film.mp4")


def test_resolve_media_dir_and_scanner_register_their_folder(media, tmp_path):
    from src.director.pipeline import resolve_media_dir
    from src.ingest.scanner import MediaScanner

    ext = tmp_path / "ext"
    ext.mkdir()
    resolve_media_dir(None, ext)
    with pytest.raises(MediaWriteError):
        safety.assert_not_in_media(ext / "x.mp4")
    ext2 = tmp_path / "ext2"
    ext2.mkdir()
    MediaScanner(ext2, cache_dir=tmp_path / "scancache")
    with pytest.raises(MediaWriteError):
        safety.assert_not_in_media(ext2 / "x.mp4")
    with pytest.raises(MediaWriteError):
        MediaScanner(ext2, cache_dir=ext2 / "cache")


# ------------------------------------------------------------------------------------------------ the audit

ASSET_NAME = re.compile(r"(source_path|file_path|\bsrc\b|\bmedia|asset|original|\bphoto|video_path|clip\.source)", re.I)
WRITE_MODES = set("wax+")
MUTATORS = {"write_text", "write_bytes", "unlink", "rename", "replace", "touch", "chmod", "truncate"}
SHUTIL_WRITERS = {"move", "copy", "copy2", "copyfile", "copytree", "rmtree", "remove", "rename", "unlink"}
OK_MARK = "safety-ok"   # a line that carries this comment (with the reason) is accepted


def sips_without_out(source: str, name: str = "<src>"):
    """Every ``["sips", ...]`` command list that neither names an output (--out, -o) nor only reads (-g)."""
    bad = []
    for n in ast.walk(ast.parse(source)):
        if isinstance(n, ast.List) and n.elts and isinstance(n.elts[0], ast.Constant) and n.elts[0].value == "sips":
            flags = {e.value for e in n.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
            if not (flags & {"--out", "-o"} or flags & {"-g", "--getProperty", "-1", "--oneLine", "-x", "--extractProfile"}):
                bad.append(f"{name}:{n.lineno}")
    return bad


def writers_on_asset_paths(source: str, name: str = "<src>"):
    """``open(<asset path>, "w...")``, ``<asset path>.write_text(...)`` and friends, ``shutil.move(<asset path>, ...)``."""
    lines = source.splitlines()
    bad = []
    for n in ast.walk(ast.parse(source)):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        fname = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
        hit = None
        if fname == "open":
            mode = None
            args = list(n.args)
            if isinstance(f, ast.Attribute):          # Path.open(mode)
                target = ast.unparse(f.value)
                if args and isinstance(args[0], ast.Constant):
                    mode = args[0].value
            else:
                target = ast.unparse(args[0]) if args else ""
                if len(args) > 1 and isinstance(args[1], ast.Constant):
                    mode = args[1].value
            for k in n.keywords:
                if k.arg == "mode" and isinstance(k.value, ast.Constant):
                    mode = k.value.value
            if mode and set(str(mode)) & WRITE_MODES and ASSET_NAME.search(target):
                hit = f"open({target!r}, {mode!r})"
        elif isinstance(f, ast.Attribute) and fname in MUTATORS and ASSET_NAME.search(ast.unparse(f.value)):
            hit = f"{ast.unparse(f.value)}.{fname}()"
        elif isinstance(f, ast.Attribute) and fname in SHUTIL_WRITERS and isinstance(f.value, ast.Name) and f.value.id in ("shutil", "os") \
                and any(ASSET_NAME.search(ast.unparse(a)) for a in n.args):
            hit = ast.unparse(n)[:80]
        if hit and OK_MARK not in lines[n.lineno - 1]:
            bad.append(f"{name}:{n.lineno} {hit}")
    return bad


def _sources():
    for base in ("src", "scripts"):
        for p in sorted((ROOT / base).rglob("*.py")):
            yield p.relative_to(ROOT).as_posix(), p.read_text(encoding="utf-8")


def test_audit_catches_what_it_is_meant_to_catch():
    assert sips_without_out('subprocess.run(["sips", "-s", "format", "png", str(src)])') == ["<src>:1"]
    assert sips_without_out('subprocess.run(["sips", "-s", "format", "png", str(src), "--out", str(o)])') == []
    assert sips_without_out('subprocess.run(["sips", "-g", "pixelWidth", str(src)])') == []
    assert writers_on_asset_paths('open(asset.path, "wb")')
    assert writers_on_asset_paths('clip.source_path.write_text("x")')
    assert writers_on_asset_paths('shutil.move(str(src), dst)')
    assert writers_on_asset_paths('f = open(source_path, mode="a")')
    assert writers_on_asset_paths('Path(media_dir / "a.jpg").open("w")')
    assert writers_on_asset_paths('open(source_path, "rb")') == []
    assert writers_on_asset_paths('open(cache_dir / "x.json", "w")') == []
    assert writers_on_asset_paths('open(source_path, "wb")  # safety-ok: scratch copy') == []


def test_no_sips_call_without_an_output_path():
    bad = [b for name, src in _sources() for b in sips_without_out(src, name)]
    assert bad == [], "sips without --out edits the original in place: " + ", ".join(bad)


def test_no_writer_opens_an_original():
    bad = [b for name, src in _sources() if name.startswith("src/") for b in writers_on_asset_paths(src, name)]
    assert bad == [], "a write-mode open or mutation on an asset path (add `# safety-ok: reason` only if it is not an original): " + "; ".join(bad)


def test_every_ffmpeg_and_sips_writer_in_the_render_and_export_paths_goes_through_the_guard():
    """These modules take output paths from callers, so their subprocess calls must be safety.run / guard_command."""
    for rel in ("src/render/assembler.py", "src/render/transitions.py", "src/render/framing.py", "src/editorial/export.py",
                "src/geo/map_anim.py", "src/ingest/tonemap.py"):
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) \
                    and n.func.value.id == "subprocess" and n.func.attr in ("run", "Popen"):
                text = ast.unparse(n)
                reads_only = any(t in text for t in ("ffprobe", "FFPROBE", "ebur128", "-count_frames", "rawvideo\", \"-\"", "'rawvideo', '-'"))
                assert reads_only or "guard_command" in text, f"{rel}:{n.lineno} runs a writer without the safety guard"
