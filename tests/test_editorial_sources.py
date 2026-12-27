import json
import os
from datetime import datetime, timedelta, timezone

import pytest
import yaml

from src.editorial import decisions as D
from src.editorial import sources as SRC
from src.editorial.ingest import ingest

OLD = "2000-01-01T00:00:00+00:00"


def story_dict():
    return {"title": "Demo", "project_id": "demo", "forbidden_spellings": ["Mork"], "output_filename": "demo.mp4",
            "opening_card": {"kicker": "A FILM", "title": "Demo", "subtitle": "Somewhere"},
            "end_card": {"title": "Thanks"},
            "chapters": [{"id": "ch1", "name": "One", "center": {"lat": 1.0, "lon": 2.0}, "card": {"kicker": "CHAPTER I", "title": "First"},
                          "script": "We arrived early. It was calm.", "match": {"anything": True}, "map": {"pin_label": "Harbour"}},
                         {"id": "ch2", "name": "Two", "center": {"lat": 1.0, "lon": 2.0}, "script": "Then we left.", "match": {"anything": True}}],
            "music": {"crossfade_sec": 4.0, "palette": {"defaults": {"timesignature": 4},
                                                         "sections": {"title": {"caption": "gentle guitar", "bpm": 100, "key": "C major", "energy": 2,
                                                                                 "layers": {"sparse": "one guitar", "full": "full band"}},
                                                                      "ch1": {"energy": 4.5, "peak": 6}}}}}


@pytest.fixture
def proj(tmp_path):
    p = tmp_path / "demo"
    p.mkdir()
    (p / "story.yaml").write_text(yaml.safe_dump(story_dict(), **SRC.DUMP), encoding="utf-8")
    future = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    return p, future


def edits(future, **kv):
    return {k.replace("__", "/"): {"value": v, "ts": future} for k, v in kv.items()}


def test_canonical_layout_roundtrips_byte_for_byte(proj):
    p, future = proj
    text = (p / "story.yaml").read_text()
    assert SRC.canonical(text)
    assert not SRC.canonical(text.replace("title: Demo", "# a comment\ntitle: Demo"))


def test_edits_apply_with_diff_backup_and_only_the_edited_lines_change(proj):
    p, future = proj
    before = (p / "story.yaml").read_text()
    e = edits(future, chapters__ch1__script="We arrived *early*. [pause 0.5] It was calm.", chapters__ch1__card__title="Arrival",
              chapters__ch1__map__subtitle="By road", opening_card__subtitle="Elsewhere", music__palette__sections__ch1__energy=5,
              music__palette__sections__title__layers__sparse="a lone guitar", music__palette__sections__title__bpm=96.0, music__crossfade_sec=6)
    rep = SRC.apply_edits(p, e)
    assert rep.applied and not rep.errors and len(rep.changes) == 8
    after = yaml.safe_load((p / "story.yaml").read_text())
    assert after["chapters"][0]["script"].startswith("We arrived *early*") and after["chapters"][0]["card"]["title"] == "Arrival"
    assert after["chapters"][0]["map"] == {"pin_label": "Harbour", "subtitle": "By road"}
    assert after["music"]["palette"]["sections"]["title"]["layers"] == {"sparse": "a lone guitar", "full": "full band"}
    assert after["music"]["crossfade_sec"] == 6 and after["opening_card"]["subtitle"] == "Elsewhere"
    assert rep.backup.read_text() == before and rep.backup.parent.name == "backups"
    assert "-  subtitle: Somewhere" in rep.diff and "+  subtitle: Elsewhere" in rep.diff and rep.diff.count("@@") >= 2
    assert rep.changed_scripts == ["ch1"] and rep.changed_cues == ["ch1", "title"]
    changed = json.loads((p / "review" / "changed.json").read_text())
    assert changed["scripts"] == ["ch1"] and changed["cues"] == ["ch1", "title"]
    again = SRC.apply_edits(p, e)
    assert not again.changes and not again.errors, "applying the same edits twice does nothing"


def test_any_invalid_edit_blocks_all_of_them(proj):
    p, future = proj
    before = (p / "story.yaml").read_text()
    for bad, why in ((dict(chapters__ch1__script="Mork was here."), "not a valid manifest"),
                     (dict(music__palette__sections__title__bpm=400), "outside 40 to 240"),
                     (dict(music__palette__sections__title__key="H sharp"), "key must look like"),
                     (dict(music__palette__sections__title__energy=11), "outside 0 to 10"),
                     (dict(music__palette__sections__title__energy="loud"), "must be a number"),
                     (dict(chapters__ch1__script="  "), "cannot be empty"),
                     (dict(chapters__ch9__script="x"), "no item with id"),
                     (dict(output_filename="hacked.mp4"), "not an editable path")):   # the film details (title, description, date) are editable: tests/test_editorial_film_details.py
        good = edits(future, chapters__ch2__script="Then we stayed.")
        rep = SRC.apply_edits(p, {**good, **edits(future, **bad)})
        assert rep.errors and why in " ".join(rep.errors), (bad, rep.errors)
        assert not rep.applied and (p / "story.yaml").read_text() == before, "nothing is applied, not even the valid edit"
    assert not (p / "review" / "backups").exists()


def test_forbidden_spelling_guard_fires_through_the_manifest_not_just_the_page(proj):
    p, future = proj
    rep = SRC.apply_edits(p, edits(future, opening_card__title="Mork's Trip"))
    assert rep.errors and "forbidden" in rep.errors[0]


def test_an_edit_older_than_the_file_is_skipped(proj):
    p, future = proj
    rep = SRC.apply_edits(p, {"chapters/ch2/script": {"value": "Stale.", "ts": OLD}})
    assert rep.skipped == ["chapters/ch2/script"] and not rep.changes and not rep.applied


def test_comments_block_a_rewrite_unless_allowed_and_dry_run_writes_nothing(proj):
    p, future = proj
    text = "# keep me\n" + (p / "story.yaml").read_text()
    (p / "story.yaml").write_text(text)
    rep = SRC.apply_edits(p, edits(future, chapters__ch2__script="Then we stayed."))
    assert rep.errors and "comments" in rep.errors[0] and (p / "story.yaml").read_text() == text
    dry = SRC.apply_edits(p, edits(future, chapters__ch2__script="Then we stayed."), dry_run=True, allow_reformat=True)
    assert dry.changes and not dry.applied and (p / "story.yaml").read_text() == text
    ok = SRC.apply_edits(p, edits(future, chapters__ch2__script="Then we stayed."), allow_reformat=True)
    assert ok.applied and ok.backup.read_text() == text


def test_check_value_rules():
    assert SRC.check_value("music/palette/sections/x/bpm", 120) is None
    assert SRC.check_value("music/palette/sections/x/key", "F# minor") is None
    assert SRC.check_value("music/palette/sections/x/hit_on_entry", "yes")
    assert SRC.check_value("music/palette/sections/x/cover_strengths/mid", 0.4) is None
    assert SRC.check_value("music/palette/sections/x/cover_strengths/mid", 2)
    assert SRC.check_value("music/palette/sections/x/timesignature", 4.5)
    assert SRC.allowed("chapters/c/card/title") and not SRC.allowed("chapters/c/card/colour") and not SRC.allowed("music/movements/0/seed")


def page_doc(**kw):
    d = D.empty_doc("demo")
    d.update(kw)
    return d


def test_ingest_applies_story_edits_through_decisions_json_and_is_idempotent(proj):
    p, future = proj
    (p / "review").mkdir()
    doc = page_doc(edits={"chapters/ch1/script": {"value": "We arrived at dawn.", "ts": future}, "music/palette/sections/ch1/energy": {"value": 6, "ts": future}})
    (p / "review" / "decisions.json").write_text(json.dumps(doc))
    dry = ingest(p, dry_run=True)
    assert "dry run" in dry.summary() and "We arrived at dawn." in dry.summary() or dry.story.changes
    assert yaml.safe_load((p / "story.yaml").read_text())["chapters"][0]["script"].startswith("We arrived early")
    rep = ingest(p)
    assert not rep.failed and rep.story.applied and "story.yaml: 2 edit(s) applied" in rep.summary() and "backup:" in rep.summary()
    assert yaml.safe_load((p / "story.yaml").read_text())["chapters"][0]["script"] == "We arrived at dawn."
    again = ingest(p)
    assert not again.failed and not again.story.changes and "nothing new" in again.summary()
    assert len(list((p / "review" / "backups").glob("story-*.yaml"))) == 1


def test_ingest_with_an_invalid_story_edit_reports_it_applies_none_and_fails(proj):
    p, future = proj
    before = (p / "story.yaml").read_text()
    (p / "review").mkdir()
    doc = page_doc(edits={"chapters/ch1/script": {"value": "Mork arrived.", "ts": future}, "chapters/ch2/script": {"value": "Fine.", "ts": future}},
                   assets={"a.jpg": {"must": True, "ts": {"must": future}}})
    (p / "review" / "decisions.json").write_text(json.dumps(doc))
    rep = ingest(p)
    assert rep.failed and "NOT changed" in rep.summary() and "forbidden" in rep.summary()
    assert (p / "story.yaml").read_text() == before
    assert any(c.kind == "asset" for c in rep.changes), "the rest of the decisions are still recorded"


def test_decisions_doc_edits_are_validated_and_merged_last_write_wins():
    with pytest.raises(D.DecisionsError):
        D.validate_doc(page_doc(edits={"a": 3}))
    st, ch = D.merge(D.empty_state(), page_doc(edits={"chapters/ch1/script": {"value": "one", "ts": "2026-10-04T10:00:00+00:00"}}))
    assert ch[0].kind == "source"
    st, ch = D.merge(st, page_doc(edits={"chapters/ch1/script": {"value": "older", "ts": "2026-10-04T09:00:00+00:00"}}))
    assert not ch and st["edits"]["chapters/ch1/script"]["value"] == "one"
    st, _ = D.merge(st, page_doc(edits={"chapters/ch1/script": {"value": "newer", "ts": "2026-10-04T11:00:00+00:00"}}))
    assert D.state_to_doc(st)["edits"]["chapters/ch1/script"]["value"] == "newer"
