"""The caches that must not outlive a table size or a folder, the fixed code identity of a render, and the guard that tests do not write the
real colour tables folder.

Root cause of the order-dependent failures seen in tests/test_working_space.py and tests/test_mezzanine.py: ``color._grade_lut`` and
``color.look_fingerprint`` were ``lru_cache`` keyed without ``LUT_DIR`` and ``LUT_SIZE``, so a test that shrank the lattice left a 9-point
table (and size-9 file names) to the next test of the same worker.
"""
import importlib.util
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from src.core import codeid
from src.render import color, correction, hdr


def test_the_lattice_cache_follows_the_size_and_the_folder(small_luts, monkeypatch, tmp_path):
    assert color._grade_lut("atlantic").shape[0] == color.LUT_SIZE == 9
    fp9 = color.look_fingerprint()
    monkeypatch.setattr(color, "LUT_SIZE", 11)
    monkeypatch.setattr(color, "LUT_DIR", tmp_path / "other")
    assert color._grade_lut("atlantic").shape[0] == 11, "a 9-point table is not served for an 11-point lattice"
    assert color.look_fingerprint() != fp9, "nor is the fingerprint, so the file names differ"
    monkeypatch.setattr(color, "LUT_SIZE", 9)
    assert color.look_fingerprint() == fp9
    assert color._grade_lut("atlantic").shape[0] == 9


def test_a_table_replaced_on_disk_is_read_again(small_luts):
    path = color.ensure_luts()[color.GRADE_LUT]
    first = color._grade_lut("atlantic").copy()
    table = np.zeros_like(first)
    color.write_cube(path, table.reshape(-1, 3), "replaced", first.shape[0])
    again = color._grade_lut("atlantic")
    assert np.allclose(again, 0.0) and not np.allclose(first, 0.0)


def test_the_hdr_fingerprint_follows_the_graphics_table_size(small_luts, monkeypatch):
    small = hdr.fingerprint()
    monkeypatch.setattr(hdr, "GFX_LUT_SIZE", 33)
    assert hdr.fingerprint() != small
    monkeypatch.setattr(hdr, "GFX_LUT_SIZE", 17)
    assert hdr.fingerprint() == small


def test_a_test_that_used_small_tables_leaves_the_next_one_the_real_size():
    """Run after the tests above in the same worker: whatever they left in the caches, the default is the 97-point lattice and the
    session folder is a temporary one (the real ``assets/luts`` is never the test folder)."""
    assert color.LUT_SIZE == 97 and color.INPUT_LUT_SIZE == 65
    assert color.lut_paths()[color.GRADE_LUT].parent == color.LUT_DIR


def test_the_session_folder_is_not_the_real_one(_luts_in_a_session_tmp):
    real = Path(color.__file__).resolve().parents[2] / "assets" / "luts"
    assert Path(color.LUT_DIR).resolve() != real.resolve()


# ------------------------------------------------------------------ the code identity of a run

def test_source_is_read_once_per_process(tmp_path):
    """A fingerprint hashes ``codeid.source(fn)``: the source as the process first saw it, not the file as it is edited later."""
    mod = tmp_path / "codeid_probe_mod.py"
    mod.write_text("def f():\n    return 1\n")
    spec = importlib.util.spec_from_file_location("codeid_probe_mod", mod)
    m = importlib.util.module_from_spec(spec)
    sys.modules["codeid_probe_mod"] = m
    spec.loader.exec_module(m)
    try:
        before = codeid.source(m.f)
        mod.write_text(textwrap.dedent("def f():\n    return 2   # edited while the render runs\n"))
        import linecache
        linecache.checkcache(str(mod))
        assert codeid.source(m.f) == before and "return 1" in before
        assert codeid.file_hash(str(mod)) == codeid.file_hash(str(mod))
    finally:
        sys.modules.pop("codeid_probe_mod", None)


def test_prime_fixes_the_sources_of_the_fingerprinted_modules():
    n = codeid.prime()
    assert n > 100
    from src.render import working
    assert codeid.source.cache_info().currsize >= n
    assert color.look_fingerprint() and hdr.fingerprint() and working.fingerprint()


def test_the_temporary_names_of_shared_tables_carry_the_process_and_the_thread():
    """Read from the module files: the test session wraps some of these functions (conftest ``_guard_real_luts``)."""
    for mod in (hdr, color, correction):
        text = Path(mod.__file__).read_text()
        assert "get_ident()" in text, mod.__name__
    from src.editorial import grade
    assert "get_ident()" in Path(grade.__file__).read_text()
    htext = Path(hdr.__file__).read_text()
    assert htext.count("getpid()") >= 2 and ".part.png" in htext
