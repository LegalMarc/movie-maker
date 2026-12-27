"""Project text must never contain a misspelled name (manifest `forbidden_spellings`)."""

from pathlib import Path

import pytest
import yaml

from src.core.manifest import ProjectManifest

ROOT = Path(__file__).resolve().parents[1]
STORY = ROOT / "projects" / "sample_trip" / "story.yaml"


def test_sample_manifest_loads_with_guard():
    m = ProjectManifest.load(STORY)
    assert "John" in m.forbidden_spellings and "Ellen" in m.forbidden_spellings
    assert "Jon" in m.cast


def test_guard_rejects_misspelling(tmp_path):
    data = yaml.safe_load(STORY.read_text())
    data["end_card"]["subtitle"] = "Photographs by John & Elin"
    bad = tmp_path / "story.yaml"
    bad.write_text(yaml.safe_dump(data, allow_unicode=True))
    with pytest.raises(Exception, match="forbidden spellings"):
        ProjectManifest.load(bad)

