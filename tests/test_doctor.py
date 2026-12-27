"""Doctor: result aggregation, exit code, disk and memory thresholds, and drift guards for the ffmpeg needs.

No test here needs a model, a server or the media archive. The drift tests read the source tree; the one that compares
against the installed ffmpeg's filter list skips when ffmpeg is absent.
"""
import ast
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from src.core import config, doctor
from src.core.doctor import CheckResult, Status

REPO = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("src", "scripts")
SELF = REPO / "src" / "core" / "doctor.py"


# ---------------------------------------------------------------- aggregation

def _fixed(status, name="x"):
    return lambda: CheckResult(name, status, "d", "" if status is Status.PASS else "fix it")


def test_exit_code_is_zero_for_pass_and_warn_only():
    rep = doctor.run_checks([_fixed(Status.PASS, "a"), _fixed(Status.WARN, "b")])
    assert rep.exit_code == 0
    assert rep.counts == {"PASS": 1, "WARN": 1, "FAIL": 0}
    assert rep.as_dict()["ok"] is True


def test_exit_code_is_one_when_any_check_fails():
    rep = doctor.run_checks([_fixed(Status.PASS, "a"), _fixed(Status.FAIL, "b"), _fixed(Status.WARN, "c")])
    assert rep.exit_code == 1
    assert rep.counts == {"PASS": 1, "WARN": 1, "FAIL": 1}
    assert [r.name for r in rep.results] == ["a", "b", "c"]
    assert rep.as_dict()["ok"] is False


def test_a_crashing_check_becomes_a_fail_row():
    def check_boom():
        raise RuntimeError("kaput")

    rep = doctor.run_checks([check_boom, _fixed(Status.PASS)])
    assert rep.exit_code == 1
    crashed = rep.results[0]
    assert crashed.status is Status.FAIL and "kaput" in crashed.detail and crashed.name == "boom"


def test_run_checks_defaults_to_all_checks(monkeypatch):
    monkeypatch.setattr(doctor, "ALL_CHECKS", (_fixed(Status.WARN, "only"),))
    rep = doctor.run_checks()
    assert [r.name for r in rep.results] == ["only"]


def test_every_registered_check_is_callable_and_named():
    assert len(doctor.ALL_CHECKS) >= 15
    assert all(callable(c) and c.__name__.startswith("check_") for c in doctor.ALL_CHECKS)


# ------------------------------------------------------------------------ CLI

def _cli(monkeypatch, checks, *args):
    from src.cli import app
    monkeypatch.setattr(doctor, "ALL_CHECKS", tuple(checks))
    return CliRunner().invoke(app, ["doctor", *args])


def test_cli_exits_nonzero_on_fail_and_prints_the_hint(monkeypatch):
    res = _cli(monkeypatch, [_fixed(Status.PASS, "fine"), _fixed(Status.FAIL, "broken")])
    assert res.exit_code == 1
    assert "FAIL" in res.output and "broken" in res.output and "fix it" in res.output
    assert "1 pass, 0 warn, 1 fail" in res.output


def test_cli_exits_zero_when_nothing_fails(monkeypatch):
    res = _cli(monkeypatch, [_fixed(Status.PASS, "fine"), _fixed(Status.WARN, "meh")])
    assert res.exit_code == 0 and "WARN" in res.output


def test_cli_json_output(monkeypatch):
    res = _cli(monkeypatch, [_fixed(Status.PASS, "fine"), _fixed(Status.FAIL, "broken")], "--json")
    assert res.exit_code == 1
    data = json.loads(res.output)
    assert data["ok"] is False and data["counts"]["FAIL"] == 1
    assert [c["status"] for c in data["checks"]] == ["PASS", "FAIL"]


# ------------------------------------------------------------ disk and memory

@pytest.mark.parametrize("free,expected", [
    (500.0, Status.PASS), (100.0, Status.PASS), (99.9, Status.WARN), (30.0, Status.WARN),
    (29.9, Status.FAIL), (0.0, Status.FAIL),
])
def test_disk_thresholds(free, expected):
    assert doctor.evaluate_disk(free) is expected


def test_disk_thresholds_are_the_agreed_constants():
    assert (doctor.DISK_WARN_GIB, doctor.DISK_FAIL_GIB) == (100.0, 30.0)


def test_check_disk_space_reads_the_volume_with_data(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "WORKSPACE_ROOT", tmp_path)  # data/ does not exist yet: the nearest ancestor is used
    seen = []

    def fake_usage(p):
        seen.append(Path(p))
        return shutil._ntuple_diskusage(10 * doctor.GIB * 20, 0, 50 * doctor.GIB)

    monkeypatch.setattr(doctor.shutil, "disk_usage", fake_usage)
    res = doctor.check_disk_space()
    assert res.status is Status.WARN and "50 GiB" in res.detail and res.hint
    assert seen == [tmp_path]
    monkeypatch.setattr(doctor.shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(0, 0, 10 * doctor.GIB))
    assert doctor.check_disk_space().status is Status.FAIL
    monkeypatch.setattr(doctor.shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(0, 0, 150 * doctor.GIB))
    assert doctor.check_disk_space().status is Status.PASS


VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                     8573.
Pages active:                                1820439.
Pages inactive:                              1815609.
Pages speculative:                             18058.
Pages wired down:                             380686.
"""


def test_parse_vm_stat_sums_free_inactive_and_speculative():
    assert doctor.parse_vm_stat(VM_STAT) == (8573 + 1815609 + 18058) * 16384


def test_memory_threshold():
    assert doctor.evaluate_memory(24.9) is Status.WARN
    assert doctor.evaluate_memory(25.0) is Status.PASS


def test_check_memory_warns_under_threshold(monkeypatch):
    def fake_run(cmd, timeout=20.0, **kw):
        out = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 100000.\nPages inactive: 100000.\n" if cmd[0] == "vm_stat" else str(64 * doctor.GIB)
        return subprocess.CompletedProcess(cmd, 0, out, "")

    monkeypatch.setattr(doctor, "_run", fake_run)
    res = doctor.check_memory()
    assert res.status is Status.WARN and "ACE-Step" in res.hint


# ----------------------------------------------------------- data and models

def test_media_and_voice_checks_fail_when_empty_and_pass_when_present(monkeypatch, tmp_path):
    media, voice = tmp_path / "media", tmp_path / "voice"
    monkeypatch.setattr(config, "MEDIA_DIR", media)
    monkeypatch.setattr(config, "VOICE_SAMPLE_DIR", voice)
    assert doctor.check_media_dir().status is Status.FAIL
    assert doctor.check_voice_sample().status is Status.FAIL
    media.mkdir()
    voice.mkdir()
    (media / "notes.txt").write_text("x")
    assert doctor.check_media_dir().status is Status.FAIL  # only non-media files
    (media / "a.JPG").write_bytes(b"x")
    (voice / "me.wav").write_bytes(b"x")
    assert doctor.check_media_dir().status is Status.PASS
    assert doctor.check_voice_sample().status is Status.PASS


def test_ace_check_reports_the_first_missing_piece(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "WORKSPACE_ROOT", tmp_path)
    res = doctor.check_ace_step()
    assert res.status is Status.FAIL and "ACE-Step-1.5" in res.detail and res.hint
    p = doctor.ace_paths(tmp_path)
    p["dir"].mkdir(parents=True)
    assert "python" in doctor.check_ace_step().detail
    p["python"].parent.mkdir(parents=True)
    p["python"].write_text("")
    assert "weights" in doctor.check_ace_step().detail


def test_ace_layout_matches_the_generator():
    src = (REPO / "src" / "music" / "ace_generator.py").read_text()
    for frag in ('"external" / "ACE-Step-1.5"', '".venv" / "bin" / "python"', '"acestep-v15-turbo"', '"checkpoints"'):
        assert frag in src, f"ace_generator no longer uses {frag}; update doctor.ace_paths"


def test_f5_checkpoint_glob_matches_the_synthesizer():
    src = (REPO / "src" / "voice" / "synthesizer.py").read_text()
    assert doctor.F5_CHECKPOINT_GLOB in src, "synthesizer looks for the F5 checkpoint elsewhere; update doctor.F5_CHECKPOINT_GLOB"


def test_fonts_check_uses_the_typography_tokens(monkeypatch, tmp_path):
    from src.render import typography as ty
    assert doctor.check_fonts().status in (Status.PASS, Status.FAIL)  # machine dependent, must not crash
    monkeypatch.setattr(ty, "FONT_DIR", tmp_path)
    monkeypatch.setattr(ty, "DIDOT", (tmp_path / "Nope.ttc", 0))
    res = doctor.check_fonts()
    assert res.status is Status.FAIL and "Nope.ttc" in res.detail


# ------------------------------------------------------------ ffmpeg parsing

FILTERS_SAMPLE = """Filters:
  T.. = Timeline support
 ... xfade            VV->V      Cross fade one video with another video.
 T.. lut3d            V->V       Adjust colors using a 3D LUT.
 ..C anullsrc         |->A       Null audio source.
 .. ebur128           A->N       EBU R128 scanner.
"""
ENCODERS_SAMPLE = """Encoders:
 V....D libx264              libx264 H.264
 A....D aac                  AAC (Advanced Audio Coding)
 V....D qtrle                QuickTime Animation (RLE) video
"""


def test_parse_filter_and_encoder_listings():
    assert {"xfade", "lut3d", "ebur128"} <= doctor.parse_filter_names(FILTERS_SAMPLE)
    assert doctor.parse_encoder_names(ENCODERS_SAMPLE) == {"libx264", "aac", "qtrle"}


def test_missing_filter_is_a_fail(monkeypatch):
    monkeypatch.setattr(doctor, "_ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr(doctor, "_run", lambda cmd, timeout=20.0, **kw: subprocess.CompletedProcess(cmd, 0, FILTERS_SAMPLE, ""))
    res = doctor.check_ffmpeg_filters()
    assert res.status is Status.FAIL and "missing" in res.detail and res.hint


def test_missing_encoder_is_a_fail(monkeypatch):
    monkeypatch.setattr(doctor, "_ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr(doctor, "_run", lambda cmd, timeout=20.0, **kw: subprocess.CompletedProcess(cmd, 0, ENCODERS_SAMPLE, ""))
    res = doctor.check_ffmpeg_encoders()
    assert res.status is Status.FAIL and "pcm_f32le" in res.detail


def test_unavailable_filters_are_not_required():
    assert not set(doctor.FFMPEG_NOT_USED) & set(doctor.REQUIRED_FFMPEG_FILTERS)
    assert {"zscale", "libplacebo", "drawtext", "subtitles"} == set(doctor.FFMPEG_NOT_USED)


# ------------------------------------------------- drift: source against lists

_GRAPH_FLAGS = {"-vf", "-af", "-filter_complex", "-lavfi", "-filter:v", "-filter:a"}
_CODEC_FLAGS = {"-c:v", "-c:a", "-vcodec", "-acodec", "-codec:v", "-codec:a"}
_LABELS = re.compile(r"\[[^\]]*\]")


def _py_files():
    for d in SCAN_DIRS:
        for p in sorted((REPO / d).rglob("*.py")):
            if p != SELF:
                yield p


def _const_parts(node):
    """The literal pieces of a string or f-string node."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        return [v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)]
    return []


def _segments(text):
    for seg in re.split(r"[,;]", text):
        seg = _LABELS.sub("", seg)
        seg = re.sub(r"^[^=\[\]]*\]", "", seg).strip()  # the tail of a label whose opening bracket was an f-string field
        yield seg


def _filter_candidates(tree):
    """Names that look like ffmpeg filters in a module: 'name=args' inside a string, bare names in a chain, and every
    segment of a string passed right after -vf / -af / -filter_complex."""
    found = {}
    graph_nodes = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.List):
            for a, b in zip(n.elts, n.elts[1:]):
                if isinstance(a, ast.Constant) and a.value in _GRAPH_FLAGS:
                    graph_nodes.add(id(b))
    for n in ast.walk(tree):
        if not isinstance(n, (ast.Constant, ast.JoinedStr)):
            continue
        in_graph = id(n) in graph_nodes
        for text in _const_parts(n):
            if "\n" in text or len(text) > 600:
                continue
            segs = list(_segments(text))
            # a bare name counts only in a space-free chain ("hflip,vflip,"), so SQL column lists and prose do not match
            chain = " " not in text and (sum(1 for s in segs if s) >= 2 or text.startswith(",") or text.endswith(","))
            for seg in segs:
                m = re.match(r"^([a-z][a-z0-9_]*)=", seg)
                if m:
                    found.setdefault(m.group(1), n.lineno)
                elif re.match(r"^[a-z][a-z0-9_]*$", seg) and (in_graph or chain):
                    found.setdefault(seg, n.lineno)
    return found


def _used_filter_candidates():
    used = {}
    for p in _py_files():
        for name, line in _filter_candidates(ast.parse(p.read_text())).items():
            used.setdefault(name, f"{p.relative_to(REPO)}:{line}")
    return used


def _used_encoders():
    used = {}
    for p in _py_files():
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.List):
                for a, b in zip(n.elts, n.elts[1:]):
                    if isinstance(a, ast.Constant) and a.value in _CODEC_FLAGS and isinstance(b, ast.Constant) \
                            and isinstance(b.value, str) and b.value != "copy":
                        used.setdefault(b.value, f"{p.relative_to(REPO)}:{b.lineno}")
    return used


def _installed_filter_universe():
    exe = shutil.which("ffmpeg")
    if not exe:
        pytest.skip("ffmpeg not installed: cannot tell filter names from other 'name=value' strings")
    out = subprocess.run([exe, "-hide_banner", "-filters"], capture_output=True, text=True, timeout=30).stdout
    return doctor.parse_filter_names(out) | set(doctor.FFMPEG_NOT_USED)


def test_extractor_finds_the_known_graph_filters():
    """Guards the heuristic itself: if it stops seeing these, the drift test below proves nothing."""
    used = set(_used_filter_candidates())
    assert {"xfade", "lut3d", "ebur128", "areverse", "hflip", "vflip", "volumedetect", "tpad", "split", "concat",
            "overlay", "silenceremove"} <= used


def test_every_filter_the_code_uses_is_in_the_required_list():
    universe = _installed_filter_universe()
    used = {k: v for k, v in _used_filter_candidates().items() if k in universe}
    missing = {k: v for k, v in used.items() if k not in doctor.REQUIRED_FFMPEG_FILTERS}
    assert not missing, (
        f"ffmpeg filters used in the source but not in doctor.REQUIRED_FFMPEG_FILTERS: {missing}. "
        "Add them to the list (and check this ffmpeg build has them).")


def test_required_filter_list_has_no_dead_entries():
    used = set(_used_filter_candidates())
    dead = [f for f in doctor.REQUIRED_FFMPEG_FILTERS if f not in used]
    assert not dead, f"in doctor.REQUIRED_FFMPEG_FILTERS but no longer used by the code: {dead}"


def test_required_filters_are_sorted_and_unique():
    f = list(doctor.REQUIRED_FFMPEG_FILTERS)
    assert f == sorted(set(f))


def test_every_encoder_the_code_names_is_required():
    used = _used_encoders()
    assert {"libx264", "aac", "qtrle", "pcm_f32le", "prores_ks", "prores_videotoolbox"} <= set(used)
    listed = set(doctor.REQUIRED_FFMPEG_ENCODERS) | set(doctor.OPTIONAL_FFMPEG_ENCODERS)
    missing = {k: v for k, v in used.items() if k not in listed}
    assert not missing, f"encoders used in the source but in neither doctor.REQUIRED_FFMPEG_ENCODERS nor OPTIONAL_FFMPEG_ENCODERS: {missing}"
    assert listed == set(used), "the doctor encoder lists name an encoder no code uses"
    assert not set(doctor.REQUIRED_FFMPEG_ENCODERS) & set(doctor.OPTIONAL_FFMPEG_ENCODERS)
