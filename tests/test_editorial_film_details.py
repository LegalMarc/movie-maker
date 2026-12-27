"""Film details (title, description, date) are edited in the Cards tab and saved as story.yaml edits like every card."""
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml
from test_editorial_sources import edits, page_doc, proj, story_dict  # noqa: F401  (the `proj` fixture is reused)

from src.core.manifest import ProjectManifest
from src.editorial import sources as SRC
from src.editorial import storyview as SV
from src.editorial.ingest import ingest

PAGE = Path(__file__).resolve().parents[1] / "src" / "editorial" / "app" / "index.html"


def test_film_details_are_editable_paths_with_checks():
    for p in ("title", "description", "date"):
        assert SRC.allowed(p) and SRC.check_value(p, "Fine" if p != "date" else "2025-05-24") is None
    assert not SRC.allowed("project_id") and not SRC.allowed("target_duration_sec")
    assert "empty" in SRC.check_value("title", "  ")
    assert "one line" in SRC.check_value("title", "a\nb") and "one line" in SRC.check_value("title", "x" * 201)
    assert "over 2000" in SRC.check_value("description", "x" * 2001)
    assert SRC.check_value("description", "") is None and SRC.check_value("date", "") is None
    for bad in ("24 Sep 2026", "2026-02-30", "2026-9-24"):
        assert "YYYY-MM-DD" in SRC.check_value("date", bad)
    assert "must be text" in SRC.check_value("description", 5)


def test_film_details_apply_through_ingest_with_backup_and_empty_removes_the_key(proj):
    p, future = proj
    (p / "review").mkdir()
    doc = page_doc(edits={"title": {"value": "Island Memoir", "ts": future}, "description": {"value": "A trip, told twice.", "ts": future},
                          "date": {"value": "2025-05-24", "ts": future}})
    (p / "review" / "decisions.json").write_text(json.dumps(doc))
    rep = ingest(p)
    assert not rep.failed and rep.story.applied and rep.story.backup is not None
    after = yaml.safe_load((p / "story.yaml").read_text())
    assert after["title"] == "Island Memoir" and after["description"] == "A trip, told twice." and after["date"] == "2025-05-24"
    m = ProjectManifest.load(p)
    assert m.description == "A trip, told twice." and m.date == "2025-05-24"
    assert not ingest(p).story.changes                                    # idempotent
    later = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()
    doc["edits"] = {"description": {"value": "  ", "ts": later}, "date": {"value": "", "ts": later}}
    (p / "review" / "decisions.json").write_text(json.dumps(doc))
    rep = ingest(p)
    after = yaml.safe_load((p / "story.yaml").read_text())
    assert rep.story.applied and "description" not in after and "date" not in after and after["title"] == "Island Memoir"
    assert ProjectManifest.load(p).description is None                    # absent means no description tag
    assert len(list((p / "review" / "backups").glob("story-*.yaml"))) == 2


def test_an_unquoted_yaml_date_counts_as_unchanged_and_the_forbidden_spelling_guard_covers_the_description(proj):
    p, future = proj
    text = yaml.safe_dump(story_dict(), **SRC.DUMP).replace("title: Demo\n", "title: Demo\ndate: 2025-05-24\n", 1)
    (p / "story.yaml").write_text(text)
    rep = SRC.apply_edits(p, edits(future, date="2025-05-24"), allow_reformat=True)
    assert not rep.changes and not rep.errors
    rep = SRC.apply_edits(p, edits(future, description="Mork is not allowed."), allow_reformat=True)
    assert rep.errors and "not a valid manifest" in rep.errors[0]


def test_story_snapshot_carries_the_film_details_for_the_cards_tab(proj):
    p, future = proj
    snap = SV.story_snapshot(p)
    assert (snap["title"], snap["description"], snap["date"]) == ("Demo", "", "")
    s = story_dict()
    s["description"], s["date"] = "A paragraph.", "2025-05-24"
    (p / "story.yaml").write_text(yaml.safe_dump(s, **SRC.DUMP))
    snap = SV.story_snapshot(p)
    assert (snap["description"], snap["date"]) == ("A paragraph.", "2025-05-24")


def test_cards_tab_has_the_film_details_section_wired_to_the_edit_protocol():
    s = PAGE.read_text(encoding="utf-8")
    block = s[s.index("function filmDetailsBlock()"):s.index("function renderCards()")]
    for p in ("title", "description", "date"):
        assert f'f("{p}"' in block
    assert block.count("data-edit=") == 3 and "<textarea" in block and 'type="date"' in block
    assert "h += filmDetailsBlock();" in s
    check = s[s.index("function checkEdit"):s.index("function editErrors")]
    assert "seg.length === 1" in check and "YYYY-MM-DD" in check
    assert re.search(r"onStoryInput", s) and '["#viewScript", "#viewScore", "#viewCards"]' in s
