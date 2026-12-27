"""Screen demo tools: zoom maths, caption stamps and the redline page."""
import importlib.util
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "scripts" / "screen_demo"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_camera_holds_and_eases():
    pytest.importorskip("cv2")
    cam = load("assemble").camera
    keys = [[1.0, 2.0, 400, 300]]
    assert cam(keys, 0.5)[0] == 1.0
    assert 1.0 < cam(keys, 1.4)[0] < 2.0
    assert list(cam(keys, 5.0)) == [2.0, 400, 300]


def test_crop_stays_inside_the_picture():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    a = load("assemble")
    img = np.full((1080, 1920, 3), 200, np.uint8)
    out = a.crop(img, (1.5, 0, 0))
    assert out.shape == (1080, 1920, 3) and out.min() == 200


def test_stamp():
    pytest.importorskip("cv2")
    assert load("assemble").stamp(61.5) == "00:01:01,500"


def test_redline_page_shows_changes_and_numbers_footnotes(tmp_path):
    ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    src, dst = tmp_path / "r.docx", tmp_path / "r.html"
    with zipfile.ZipFile(src, "w") as z:
        z.writestr("word/document.xml", f'<w:document {ns}><w:body><w:p><w:r><w:t>Lasts </w:t></w:r><w:del><w:r><w:delText>for &lt;ever</w:delText></w:r></w:del>'
                   f'<w:ins><w:r><w:t>three years</w:t></w:r></w:ins><w:r><w:footnoteReference w:id="7"/></w:r></w:p></w:body></w:document>')
        z.writestr("word/footnotes.xml", f'<w:footnotes {ns}><w:footnote w:id="0"/><w:footnote w:id="7"><w:p><w:r><w:t>Why.</w:t></w:r></w:p></w:footnote></w:footnotes>')
    load("redline_page").main(src, dst)
    page = dst.read_text()
    assert "<del>for &lt;ever</del><ins>three years</ins>" in page
    assert "<sup>1</sup> Why." in page and "data-fn" not in page
