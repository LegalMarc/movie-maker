"""Q6: notes become proposed edits. The context bundle, the proposals schema and its validator, the built-in phrasing rules,
the proposal statuses in decisions.json, and the `review notes` / `review proposals` commands."""

import json
from pathlib import Path

import pytest
from test_editorial_fixtures import fake_transcriber, make_project
from typer.testing import CliRunner

from src.editorial import build as B
from src.editorial import db
from src.editorial import decisions as D
from src.editorial import notes as NT
from src.editorial import proposals as PR
from src.editorial.cli import review_app
from src.editorial.ingest import ingest

NOW = "2026-10-07T12:00:00+00:00"
LATER = "2026-10-07T12:30:00+00:00"


def add_asset(conn, aid, mtype, when, stars, dur=0.0, camera="Cam A", sharp=100.0):
    conn.execute("INSERT INTO assets(asset_id, path, media_type, camera, captured_at, width, height, duration_sec, agent_stars, sharpness) VALUES (?,?,?,?,?,?,?,?,?,?)",
                 (aid, f"/nowhere/{aid}", mtype, camera, when, 4000, 3000, dur, stars, sharp))


def lib(conn, aid, status, ref=None, chapter="ch1", reason=""):
    conn.execute("INSERT OR REPLACE INTO library(run_id, asset_id, status, reason, ref_asset, chapter_id) VALUES ('demo',?,?,?,?,?)", (aid, status, reason or status, ref, chapter))


def write_notes(project: Path, notes: dict, assets: dict = None) -> None:
    """notes: {comment id: (target_kind, target_id, text)}"""
    doc = D.empty_doc("demo")
    for cid, (kind, tid, text) in notes.items():
        doc["comments"].append({"id": cid, "target_kind": kind, "target_id": tid, "asset_id": tid.replace("clip_", "", 1) if kind == "shot" else None, "text": text,
                                "author": "owner", "created_at": NOW, "updated_at": NOW, "deleted": False})
    for aid, rec in (assets or {}).items():
        doc["assets"][aid] = {**rec, "ts": {k: NOW for k in rec}}
    (project / "review").mkdir(exist_ok=True)
    (project / "review" / "decisions.json").write_text(json.dumps(doc), encoding="utf-8")


@pytest.fixture
def proj(tmp_path):
    paths = make_project(tmp_path)
    B.build_project(paths["project"], storyboard=paths["storyboard"], render=paths["render"], transcribe_fn=fake_transcriber(),
                    scan_manifest=tmp_path / "none.json", read_ratings=False, say=lambda m: None)
    conn = db.connect(db.db_path(paths["project"]))
    conn.execute("UPDATE assets SET captured_at='2025-05-24T12:00:00'")
    conn.execute("UPDATE assets SET captured_at='2025-05-24T09:00:00', duration_sec=10.0 WHERE asset_id='b.mov'")
    conn.execute("UPDATE assets SET captured_at='2025-05-24T11:30:00' WHERE asset_id='a.jpg'")
    conn.execute("UPDATE assets SET captured_at='2025-05-24T18:00:00' WHERE asset_id IN ('c.jpg','d.mov','e.jpg')")
    add_asset(conn, "b_other.mov", "video", "2025-05-24T09:01:00", 4.5, dur=6.0)       # same moment as b.mov, better
    add_asset(conn, "b_dup.mov", "video", "2025-05-24T09:02:00", 2.0, dur=6.0)         # near duplicate that curation dropped
    add_asset(conn, "a_twin.jpg", "photo", "2025-05-24T11:31:00", 4.9)                 # same moment as a.jpg
    add_asset(conn, "far.jpg", "photo", "2025-05-24T20:00:00", 4.0)                    # unused in chapter ch1
    add_asset(conn, "sign.jpg", "photo", "2025-05-24T09:01:30", 1.0)                   # same moment but junk
    add_asset(conn, "nope.jpg", "photo", "2025-05-24T09:01:40", 4.9)                   # same moment but marked never
    for aid, st, ref in (("b_other.mov", "moment", "b.mov"), ("b_dup.mov", "near_duplicate", "b.mov"), ("a_twin.jpg", "moment", "a.jpg"), ("far.jpg", "unused", None),
                         ("sign.jpg", "junk", None), ("nope.jpg", "never", None)):
        lib(conn, aid, st, ref)
    for aid in ("a.jpg", "b.mov", "c.jpg"):
        lib(conn, aid, "in_cut")
    lib(conn, "e.jpg", "in_cut", chapter="cold_open")
    lib(conn, "d.mov", "in_cut", chapter="reprise")
    conn.close()
    paths["conn_path"] = db.db_path(paths["project"])
    return paths


def bundle_of(p, notes, assets=None):
    write_notes(p["project"], notes, assets)
    return NT.build_bundle(p["project"])


def note(b, nid):
    return next(n for n in b["notes"] if n["id"] == nid)


# ------------------------------------------------------------------------- the bundle

def test_bundle_attaches_each_note_to_what_it_is_about(proj):
    b = bundle_of(proj, {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "too long"), "c:chapter:ch1": ("chapter", "ch1", "this chapter drags"),
                         "c:film:main": ("film", "main", "overall too slow"), "c:shot:clip_gone.mov": ("shot", "clip_gone.mov", "x"),
                         "c:asset:far.jpg": ("asset", "far.jpg", "love this one")},
                  assets={"b.mov": {"stars": 5}})
    assert b["schema"] == NT.BUNDLE_SCHEMA and b["run_id"] == "demo" and b["limits"]["min_shot_sec"] == 1.6
    n = note(b, "c:shot:clip_b.mov")
    t = n["target"]
    assert (t["asset_id"], t["chapter"]["id"], t["position"]["tl_in"], t["position"]["duration"]) == ("b.mov", "ch1", 9.0, 2.5)
    assert (t["source"]["in"], t["source"]["out"], t["source"]["duration"], t["source"]["media_type"]) == (0.5, 3.0, 10.0, "video")
    assert t["ratings"]["agent_stars"] == 3.0 and t["ratings"]["human_stars"] == 5.0
    assert t["narration_over_shot"] and t["planner"]["reasons"] is not None
    assert n["other_ranges"] == [[3.0, 10.0]]
    ch = note(b, "c:chapter:ch1")["target"]
    assert ch["title"] == "One" and [s["asset_id"] for s in ch["shots"]] == ["a.jpg", "b.mov", "c.jpg"] and ch["runtime"]["shots_seconds"] == 10.5
    assert note(b, "c:film:main")["target"] is None and "stale" not in note(b, "c:film:main")
    assert b["film"]["shots"] == 5 and [c["id"] for c in b["film"]["chapters"]][:1] == ["cold_open"]
    gone = note(b, "c:shot:clip_gone.mov")
    assert gone["stale"] and "not in the current run" in gone["stale_reason"]
    assert note(b, "c:asset:far.jpg")["target"]["status"] == "unused"


def test_candidates_come_from_the_library_with_reasons_and_are_ranked(proj):
    b = bundle_of(proj, {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "use the other one")})
    cands = {c["asset_id"]: c for c in note(b, "c:shot:clip_b.mov")["candidates"]}
    assert set(cands) >= {"b_other.mov", "b_dup.mov", "sign.jpg", "nope.jpg", "far.jpg"}
    assert cands["b_other.mov"]["relations"] == ["same_moment"] and cands["b_other.mov"]["status"] == "moment" and cands["b_other.mov"]["usable"]
    assert set(cands["b_dup.mov"]["relations"]) == {"near_duplicate", "same_moment"}
    assert cands["far.jpg"]["relations"] == ["unused_in_chapter"]
    assert not cands["sign.jpg"]["usable"] and "junk" in cands["sign.jpg"]["why_not"]
    assert not cands["nope.jpg"]["usable"]
    assert cands["b_other.mov"]["seconds_apart"] == 60.0
    order = [c["asset_id"] for c in note(b, "c:shot:clip_b.mov")["candidates"]]
    assert order.index("b_other.mov") < order.index("b_dup.mov") < order.index("far.jpg") < order.index("sign.jpg")   # usable, same moment, rated, then the unusable last
    assert "a.jpg" not in cands or cands["a.jpg"]["in_cut"]


def test_a_human_never_decision_makes_a_candidate_unusable(proj):
    b = bundle_of(proj, {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "x")}, assets={"b_other.mov": {"never": True}})
    c = next(c for c in note(b, "c:shot:clip_b.mov")["candidates"] if c["asset_id"] == "b_other.mov")
    assert not c["usable"] and "never" in c["why_not"]


def test_other_ranges_exclude_what_other_shots_of_the_file_use(proj):
    assert NT.other_ranges(NT.ProjectData(proj["project"]), next(s for s in NT.ProjectData(proj["project"]).shots if s["asset_id"] == "b.mov")) == [[3.0, 10.0]]
    write_notes(proj["project"], {}, assets={"b.mov": {"slice": [4.0, 6.0]}})
    d = NT.ProjectData(proj["project"])
    assert NT.other_ranges(d, d.by_asset["b.mov"]) == [[0.0, 4.0], [6.0, 10.0]]   # the pinned slice is the one in use


def test_bundle_lists_existing_proposals_and_their_status(proj):
    write_notes(proj["project"], {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "too long")})
    doc, _ = PR.draft_file(proj["project"])
    PR.write_proposals(proj["project"], doc)
    pid = doc["proposals"][0]["id"]
    assert note(NT.build_bundle(proj["project"]), "c:shot:clip_b.mov")["proposals"] == [{"id": pid, "status": "pending"}]
    d = json.loads((proj["project"] / "review" / "decisions.json").read_text())
    d["proposals"] = {pid: {"status": "rejected", "kind": "trim", "ts": LATER}}
    (proj["project"] / "review" / "decisions.json").write_text(json.dumps(d))
    assert note(NT.build_bundle(proj["project"]), "c:shot:clip_b.mov")["proposals"] == [{"id": pid, "status": "rejected"}]


def test_empty_project_and_markdown_summary(proj):
    assert NT.build_bundle(proj["project"])["notes"] == []
    assert "No notes yet" in NT.bundle_markdown(NT.build_bundle(proj["project"]))
    write_notes(proj["project"], {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "too long")})
    md = NT.bundle_markdown(NT.build_bundle(proj["project"]))
    assert "c:shot:clip_b.mov on b.mov" in md and "candidate b_other.mov" in md and "other ranges of the same file: 3.0-10.0 s" in md


# ------------------------------------------------------------------------- the built-in rules

def draft(p, notes, assets=None):
    b = bundle_of(p, notes, assets)
    return PR.draft_proposals(b)


def kinds(props):
    return sorted((p["kind"], p["source"]) for p in props)


def test_too_long_on_a_video_shot_trims_to_seventy_percent_but_not_under_the_minimum(proj):
    props, needs = draft(proj, {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "This is too long")})
    (p,) = props
    # planned slice 0.5..3.0 is 2.5 s: 70 percent is 1.75 s, above the 1.6 s minimum
    assert (p["kind"], p["payload"]) == ("trim", {"assets": {"b.mov": {"slice": [0.875, 2.625]}}}) and p["source"] == "rule:too_long"   # no cached curve: the middle and not needs
    assert p["notes"] == ["c:shot:clip_b.mov"] and 0 < p["confidence"] <= 1 and p["rationale"].endswith(".")
    # d.mov: 1.0..3.0 is 2.0 s: 70 percent is 1.4 s, so the planner's minimum of 1.6 s wins
    props, _ = draft(proj, {"c:shot:clip_d.mov": ("shot", "clip_d.mov", "a bit long")})
    assert props[0]["payload"] == {"assets": {"d.mov": {"slice": [1.2, 2.8]}}} and "planner's minimum" in props[0]["rationale"]


def test_too_long_leaves_a_photo_or_an_already_short_shot_to_the_agent(proj):
    props, needs = draft(proj, {"c:shot:clip_a.jpg": ("shot", "clip_a.jpg", "too long"), "c:shot:clip_b.mov": ("shot", "clip_b.mov", "shorter please")},
                         assets={"b.mov": {"slice": [0.5, 1.9]}})
    assert props == []
    why = {n["note"]: n["why"] for n in needs}
    assert "photo has no trim" in why["c:shot:clip_a.jpg"] and "already" in why["c:shot:clip_b.mov"]


def test_too_long_is_idempotent_so_an_accepted_trim_is_not_proposed_twice(proj):
    first, _ = draft(proj, {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "too long")})
    again, _ = draft(proj, {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "too long")})
    assert first[0]["id"] == again[0]["id"]
    after, needs = draft(proj, {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "too long")}, assets={"b.mov": {"slice": first[0]["payload"]["assets"]["b.mov"]["slice"]}})
    assert after == [] and needs      # the slice is already at the target


def test_use_the_other_shot_swaps_to_the_best_rated_same_moment_asset(proj):
    props, needs = draft(proj, {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "Use the other cow shot")})
    (p,) = props
    assert p["kind"] == "swap" and p["payload"] == {"assets": {"b.mov": {"swap": "b_other.mov"}}} and "same moment" in p["rationale"] and p["confidence"] >= 0.7 and not needs
    # the photo's twin is the same-moment alternative of a.jpg
    props, _ = draft(proj, {"c:shot:clip_a.jpg": ("shot", "clip_a.jpg", "different shot please")})
    assert props[0]["payload"] == {"assets": {"a.jpg": {"swap": "a_twin.jpg"}}}


def test_swap_never_picks_junk_never_or_an_asset_already_in_the_cut(proj):
    props, _ = draft(proj, {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "swap this")}, assets={"b_other.mov": {"never": True}})
    assert props[0]["payload"]["assets"]["b.mov"]["swap"] == "b_dup.mov"       # next best: the near duplicate, never the junk or never-use assets
    conn = db.connect(proj["conn_path"])
    conn.execute("UPDATE library SET status='junk' WHERE asset_id IN ('b_dup.mov', 'far.jpg')")
    conn.close()
    props, needs = draft(proj, {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "swap this")}, assets={"b_other.mov": {"never": True}})
    assert props == [] and "no usable alternative" in needs[0]["why"]


def test_a_swap_from_unused_footage_of_the_chapter_has_low_confidence(proj):
    conn = db.connect(proj["conn_path"])
    conn.execute("DELETE FROM assets WHERE asset_id IN ('b_other.mov', 'b_dup.mov')")
    conn.execute("DELETE FROM library WHERE asset_id IN ('b_other.mov', 'b_dup.mov')")
    conn.close()
    props, _ = draft(proj, {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "show a different shot")})
    assert props[0]["payload"]["assets"]["b.mov"]["swap"] == "far.jpg"
    assert props[0]["confidence"] < 0.5 and "unused footage of the chapter" in props[0]["rationale"]


def test_blurry_is_never_plus_a_swap_when_there_is_an_alternative(proj):
    props, needs = draft(proj, {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "this is blurry"), "c:shot:clip_c.jpg": ("shot", "clip_c.jpg", "out of focus")})
    by = {(p["notes"][0], p["kind"]): p for p in props}
    assert by[("c:shot:clip_b.mov", "never")]["payload"] == {"assets": {"b.mov": {"never": True}}}
    assert by[("c:shot:clip_b.mov", "swap")]["payload"] == {"assets": {"b.mov": {"swap": "b_other.mov"}}}
    assert ("c:shot:clip_c.jpg", "never") in by and ("c:shot:clip_c.jpg", "swap") not in by       # nothing from the same moment: never only
    assert any(n["note"] == "c:shot:clip_c.jpg" and "no same-moment alternative" in n["why"] for n in needs)


def test_keep_and_love_this_mark_must_use(proj):
    for text in ("love this", "Keep this one", "must keep", "my favourite", "don't cut this", "keep it"):
        props, _ = draft(proj, {"c:shot:clip_b.mov": ("shot", "clip_b.mov", text)})
        assert [p["kind"] for p in props] == ["must"], text
        assert props[0]["payload"] == {"assets": {"b.mov": {"must": True, "never": False}}}
    props, _ = draft(proj, {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "keep it shorter")})
    assert [p["kind"] for p in props] == ["trim"]                           # "keep it shorter" is a trim, not a must


def test_star_words(proj):
    cases = {"4 stars": 4, "five stars": 5, "3/5": 3, "this is gorgeous": 4, "boring": 2, "give it 1 star": 1}
    for text, n in cases.items():
        props, _ = draft(proj, {"c:shot:clip_b.mov": ("shot", "clip_b.mov", text)})
        assert [p["kind"] for p in props] == ["stars"] and props[0]["payload"] == {"assets": {"b.mov": {"stars": n}}}, text


def test_praise_proposes_four_stars_never_five():
    """5 stars means always use (the page writes must with it), so a word of praise stays at 4: only an explicit 5 stars note proposes 5."""
    for word in PR.STARS_HIGH.pattern.strip(r"\b()").split("|"):
        assert PR._stars_hit(f"this is {word}", f"this is {word}")[0] == 4, word
    assert PR._stars_hit("five stars", "five stars")[0] == 5 and PR._stars_hit("1 star", "1 star")[0] == 1


def test_negated_phrases_are_not_taken_as_requests(proj):
    for text in ("not too long", "this isn't blurry", "I don't love this", "it is not boring"):
        props, needs = draft(proj, {"c:shot:clip_b.mov": ("shot", "clip_b.mov", text)})
        assert props == [] and needs, text


def test_a_note_that_both_keeps_and_drops_is_left_to_the_agent(proj):
    props, needs = draft(proj, {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "love this but use the other one")})
    assert props == [] and "both keeps" in needs[0]["why"]


def test_one_note_can_give_several_proposals(proj):
    props, needs = draft(proj, {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "love this, 5 stars, but a bit long")})
    assert sorted(p["kind"] for p in props) == ["must", "stars", "trim"] and not needs


def test_chapter_too_long_trims_the_longest_video_shots(proj):
    conn = db.connect(proj["conn_path"])
    conn.execute("UPDATE shots SET src_out=9.5, tl_out=tl_in+9.0, duration=9.0 WHERE asset_id='b.mov'")
    conn.close()
    props, needs = draft(proj, {"c:chapter:ch1": ("chapter", "ch1", "this chapter is too long")})
    (p,) = props
    assert p["kind"] == "chapter_length" and set(p["payload"]["assets"]) == {"b.mov"} and not needs
    lo, hi = p["payload"]["assets"]["b.mov"]["slice"]
    assert lo == pytest.approx(0.5 + 0.15 * 9.0) and hi == pytest.approx(lo + 0.7 * 9.0)   # the middle 70 percent
    props, _ = draft(proj, {"c:chapter:ch1": ("chapter", "ch1", "cut 4 seconds from this chapter, it drags")})
    assert "4.0 s you asked for" in props[0]["rationale"]


def test_chapter_with_nothing_to_shorten_and_a_film_note_need_the_agent(proj):
    conn = db.connect(proj["conn_path"])
    conn.execute("UPDATE shots SET src_out=2.0 WHERE asset_id='b.mov'")          # 1.5 s: already under the planner's minimum once trimmed
    conn.close()
    props, needs = draft(proj, {"c:chapter:ch1": ("chapter", "ch1", "too long"), "c:film:main": ("film", "main", "too long overall")})
    assert props == [] and {n["note"] for n in needs} == {"c:chapter:ch1", "c:film:main"}


def test_unparsable_notes_are_listed_as_needing_the_agent(proj):
    props, needs = draft(proj, {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "more of Elin here"), "c:film:main": ("film", "main", "warmer mood")})
    assert props == [] and len(needs) == 2 and all("no built-in rule" in n["why"] for n in needs)
    stale, needs = draft(proj, {"c:shot:clip_x.mov": ("shot", "clip_x.mov", "too long")})
    assert stale == [] and "not in the current run" in needs[0]["why"]


def test_proposal_ids_are_stable_and_depend_on_the_payload(proj):
    a = PR.make_proposal(["n1"], "must", {"assets": {"x": {"must": True}}}, "r.", 0.5, "agent")
    assert a["id"] == PR.make_proposal(["n1"], "must", {"assets": {"x": {"must": True}}}, "other words.", 0.9, "agent")["id"]
    assert a["id"] != PR.make_proposal(["n1"], "must", {"assets": {"y": {"must": True}}}, "r.", 0.5, "agent")["id"] and PR.ID_RE.match(a["id"])


# ------------------------------------------------------------------------- the draft file

def test_draft_file_keeps_agent_proposals_and_replaces_rule_ones(proj):
    write_notes(proj["project"], {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "too long"), "c:shot:clip_a.jpg": ("shot", "clip_a.jpg", "more of Elin here")})
    agent = PR.make_proposal(["c:shot:clip_a.jpg"], "stars", {"assets": {"a.jpg": {"stars": 5}}}, "Elin is in it.", 0.6, "agent")
    PR.write_proposals(proj["project"], {"schema": PR.SCHEMA_ID, "version": 1, "proposals": [agent, {"id": "p_old", "source": "rule:too_long", "notes": ["gone"]}], "needs_agent": []})
    doc, _ = PR.draft_file(proj["project"])
    assert [p["source"] for p in doc["proposals"]] == ["agent", "rule:too_long"] and doc["author"] == "built-in rules and agent"
    assert doc["needs_agent"] == []          # the agent already answered the second note
    PR.write_proposals(proj["project"], doc)
    rep, n = PR.validate_file(proj["project"])
    assert rep.ok and n == 2


# ------------------------------------------------------------------------- validation

def valid_doc(proj, props, **extra):
    return {"schema": PR.SCHEMA_ID, "version": 1, "project": "demo", "run_id": "demo", "proposals": props, **extra}


def prop(kind, payload, notes=("c:shot:clip_b.mov",), pid="p_t1", **kw):
    return {"id": pid, "notes": list(notes), "kind": kind, "payload": payload, "rationale": "Because.", "confidence": 0.6, **kw}


def check(proj, props, notes=None, **extra):
    write_notes(proj["project"], notes or {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "x")})
    return PR.validate_proposals(valid_doc(proj, props, **extra), NT.ProjectData(proj["project"]))


def errs(rep):
    return "\n".join(rep.errors)


def test_a_good_proposal_validates_clean(proj):
    rep = check(proj, [prop("trim", {"assets": {"b.mov": {"slice": [0.5, 2.25]}}}), prop("swap", {"assets": {"b.mov": {"swap": "b_other.mov"}}}, pid="p_t2"),
                       prop("stars", {"assets": {"b.mov": {"stars": 5}}}, pid="p_t3"), prop("move", {"assets": {"b.mov": {"group": "ch1"}}}, pid="p_t4"),
                       prop("script_edit", {"edits": {"chapters/ch1/script": {"value": "A new script."}}}, pid="p_t5"), prop("other", {}, pid="p_t6")])
    assert rep.ok, rep.text()


def test_file_level_errors(proj):
    d = NT.ProjectData(proj["project"])
    assert "not a proposals file" in PR.validate_proposals({"schema": "x"}, d).errors[0]
    assert "version" in PR.validate_proposals({"schema": PR.SCHEMA_ID}, d).errors[0]
    assert "up to 1" in PR.validate_proposals({"schema": PR.SCHEMA_ID, "version": 2, "proposals": []}, d).errors[0]
    assert "must be a list" in PR.validate_proposals({"schema": PR.SCHEMA_ID, "version": 1, "proposals": {}}, d).errors[0]
    rep, n = PR.validate_file(proj["project"], proj["project"] / "review" / "nothing.json")
    assert "no proposals file" in rep.errors[0] and n == 0
    bad = proj["project"] / "bad.json"
    bad.write_text("{nope")
    assert "not valid JSON" in PR.validate_file(proj["project"], bad)[0].errors[0]


def test_proposal_level_errors(proj):
    rep = check(proj, [prop("trim", {"assets": {"b.mov": {"slice": [0.5, 2.25]}}}, pid="bad id!"), prop("trim", {"assets": {"b.mov": {"slice": [0.5, 2.25]}}}, notes=[], pid="p_a"),
                       prop("trim", {"assets": {"b.mov": {"slice": [0.5, 2.25]}}}, notes=["c:nothing"], pid="p_b"), prop("zoom", {}, pid="p_c"),
                       prop("trim", {"assets": {"b.mov": {"slice": [0.5, 2.25]}}}, pid="p_d", confidence=2), prop("trim", {"assets": {"b.mov": {"slice": [0.5, 2.25]}}}, pid="p_e", rationale=" "),
                       prop("trim", {"assets": {"b.mov": {"slice": [0.5, 2.25]}}}, pid="p_f"), prop("trim", {"assets": {"b.mov": {"slice": [0.5, 2.25]}}}, pid="p_f")])
    t = errs(rep)
    assert "id must be 1 to 64" in t and "p_a: notes must list" in t and "answers note 'c:nothing'" in t and "p_c: kind must be one of" in t
    assert "p_d: confidence" in t and "p_e: rationale" in t and "p_f: duplicate id" in t


def test_payload_errors(proj):
    cases = {
        "payload has unknown key": prop("trim", {"slices": {}}),
        "unknown field": prop("trim", {"assets": {"b.mov": {"slice": [0.5, 2], "ts": {}}}}),
        "a trim proposal sets only slice": prop("trim", {"assets": {"b.mov": {"slice": [0.5, 2], "stars": 3}}}),
        "slice must be [in, out] with in < out": prop("trim", {"assets": {"b.mov": {"slice": [2, 1]}}}),
        "stars must be 1..5": prop("stars", {"assets": {"b.mov": {"stars": 9}}}),
        "stars cannot go with must or never": prop("other", {"assets": {"b.mov": {"stars": 5, "must": True}}}),
        "stars cannot go with must or never in one proposal": prop("other", {"assets": {"b.mov": {"stars": 1, "never": True}}}),
        "swap must be a different asset id": prop("swap", {"assets": {"b.mov": {"swap": "b.mov"}}}),
        "must must be true or false": prop("must", {"assets": {"b.mov": {"must": "yes"}}}),
        "needs a payload": prop("never", {}),
        "needs payload.edits": prop("script_edit", {"assets": {"b.mov": {"must": True}}}),
        "payload.order must be": prop("move", {"assets": {"b.mov": {"group": "ch1"}}, "order": {"shots": "x"}}),
    }
    for needle, p in cases.items():
        assert needle in errs(check(proj, [p])), (needle, errs(check(proj, [p])))


def test_project_checks_assets_trims_swaps_groups_and_edits(proj):
    cases = {
        "asset 'ghost.mov' is not in the project": prop("trim", {"assets": {"ghost.mov": {"slice": [0, 1]}}}),
        "is a photo: it has no slice": prop("trim", {"assets": {"a.jpg": {"slice": [0, 1]}}}),
        "outside the source, which is 10 s long": prop("trim", {"assets": {"b.mov": {"slice": [8, 11]}}}),
        "slice starts before 0": prop("trim", {"assets": {"d.mov": {"slice": [-1, 1]}}}),
        "shorter than 0.2 s": prop("trim", {"assets": {"b.mov": {"slice": [1.0, 1.1]}}}),
        "swap target 'ghost.jpg' is not in the project": prop("swap", {"assets": {"b.mov": {"swap": "ghost.jpg"}}}),
        "swap target sign.jpg cannot be used: curation excluded it as junk": prop("swap", {"assets": {"b.mov": {"swap": "sign.jpg"}}}),
        "swap target nope.jpg cannot be used: you marked it never use": prop("swap", {"assets": {"b.mov": {"swap": "nope.jpg"}}}),
        "group 'nowhere' is not a chapter": prop("move", {"assets": {"b.mov": {"group": "nowhere"}}}),
        "edit path 'chapters/ch1/voice' is not editable": prop("script_edit", {"edits": {"chapters/ch1/voice": {"value": "x"}}}),
        "a chapter script cannot be empty": prop("script_edit", {"edits": {"chapters/ch1/script": {"value": " "}}}),
        "no chapter 'ch9'": prop("script_edit", {"edits": {"chapters/ch9/script": {"value": "x"}}}),
        "order lists assets that are not in the project": prop("move", {"assets": {"b.mov": {"group": "ch1"}}, "order": {"shots": ["ghost.mov"]}}),
    }
    conn = db.connect(proj["conn_path"])
    conn.execute("DELETE FROM library WHERE asset_id='ghost.jpg'")
    conn.close()
    write_notes(proj["project"], {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "x")}, assets={"nope.jpg": {"never": True}})
    d = NT.ProjectData(proj["project"])
    for needle, p in cases.items():
        rep = PR.validate_proposals(valid_doc(proj, [p]), d)
        assert needle in errs(rep), (needle, rep.text())


def test_swap_target_must_be_in_the_library(proj):
    conn = db.connect(proj["conn_path"])
    add_asset(conn, "lonely.jpg", "photo", "2025-05-24T20:00:00", 3.0)
    conn.close()
    assert "not in the library of run demo" in errs(check(proj, [prop("swap", {"assets": {"b.mov": {"swap": "lonely.jpg"}}})]))


def test_warnings_do_not_block(proj):
    rep = check(proj, [prop("trim", {"assets": {"b.mov": {"slice": [0.5, 1.2]}}}), prop("swap", {"assets": {"b.mov": {"swap": "a.jpg"}}}, pid="p_t2"),
                       prop("trim", {"assets": {"b.mov": {"slice": [0.5, 3.0]}}}, pid="p_t3")], run_id="old_run")
    assert rep.ok
    w = "\n".join(rep.warnings)
    assert "under the planner's minimum of 1.6 s" in w and "already in the cut" in w and "the slice is the one already in use" in w and "current run is demo" in w
    assert "b.mov slice is set differently" in w


def test_a_proposal_the_owner_already_decided_gets_a_warning(proj):
    write_notes(proj["project"], {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "x")})
    d = json.loads((proj["project"] / "review" / "decisions.json").read_text())
    d["proposals"] = {"p_t1": {"status": "rejected", "ts": LATER}}
    (proj["project"] / "review" / "decisions.json").write_text(json.dumps(d))
    PR.write_proposals(proj["project"], valid_doc(proj, [prop("stars", {"assets": {"b.mov": {"stars": 5}}})]))
    rep, _ = PR.validate_file(proj["project"])
    assert rep.ok and "already rejected" in rep.warnings[0]


def test_a_deleted_note_is_a_warning_and_a_missing_one_an_error(proj):
    write_notes(proj["project"], {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "x")})
    d = json.loads((proj["project"] / "review" / "decisions.json").read_text())
    d["comments"][0]["deleted"] = True
    (proj["project"] / "review" / "decisions.json").write_text(json.dumps(d))
    rep = PR.validate_proposals(valid_doc(proj, [prop("stars", {"assets": {"b.mov": {"stars": 5}}})]), NT.ProjectData(proj["project"]))
    assert rep.ok and "was deleted" in rep.warnings[0]


# ------------------------------------------------------------------------- statuses in decisions.json

def test_proposal_statuses_merge_by_timestamp_and_round_trip_through_the_database(proj):
    p = proj["project"]
    doc = D.empty_doc("demo")
    doc["proposals"] = {"p_1": {"status": "accepted", "kind": "trim", "notes": ["c:shot:clip_b.mov"], "ts": NOW}, "p_2": {"status": "rejected", "ts": NOW}}
    f = p / "review" / "decisions.json"
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(doc))
    rep = ingest(p)
    assert any(c.kind == "proposal" and c.target == "p_1" and c.new == "accepted" for c in rep.changes)
    conn = db.connect(db.db_path(p))
    assert {r["target_id"]: json.loads(r["value"])["status"] for r in conn.execute("SELECT * FROM decisions WHERE target_kind='proposal'")} == {"p_1": "accepted", "p_2": "rejected"}
    state = D.load_state(conn)
    assert D.state_to_doc(state)["proposals"]["p_1"] == {"status": "accepted", "kind": "trim", "notes": ["c:shot:clip_b.mov"], "ts": NOW}
    conn.close()
    assert ingest(p).total == 0                                  # idempotent
    older = D.empty_doc("demo")
    older["proposals"] = {"p_1": {"status": "rejected", "ts": "2026-10-07T11:00:00+00:00"}}
    (p / "review" / "older.json").write_text(json.dumps(older))
    assert ingest(p, p / "review" / "older.json").total == 0     # an older save never overrides a newer decision
    newer = D.empty_doc("demo")
    newer["proposals"] = {"p_1": {"status": "pending", "ts": LATER}}
    (p / "review" / "newer.json").write_text(json.dumps(newer))
    ingest(p, p / "review" / "newer.json")
    assert D.state_to_doc(D.load_state(db.connect(db.db_path(p))))["proposals"]["p_1"]["status"] == "pending"
    assert NT.load_proposal_status(p)["p_1"]["status"] == "pending"      # the database holds the newer decision, the unsaved decisions.json the older


def test_a_decisions_file_with_a_bad_proposal_status_is_refused():
    doc = D.empty_doc("demo")
    doc["proposals"] = {"p_1": {"status": "maybe"}}
    with pytest.raises(D.DecisionsError, match="proposals must be"):
        D.validate_doc(doc)


def test_proposal_statuses_never_reach_the_planner(proj):
    from src.editorial.overrides import load_overrides
    write_notes(proj["project"], {})
    f = proj["project"] / "review" / "decisions.json"
    d = json.loads(f.read_text())
    before = load_overrides(proj["project"]).fingerprint()
    d["proposals"] = {"p_1": {"status": "accepted", "ts": NOW}}
    f.write_text(json.dumps(d))
    assert load_overrides(proj["project"]).fingerprint() == before


# ------------------------------------------------------------------------- commands

def run(args):
    return CliRunner().invoke(review_app, args)


def test_review_notes_writes_the_bundle_and_prints_it(proj):
    write_notes(proj["project"], {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "too long")})
    out = run(["notes", "--project", str(proj["project"])])
    assert out.exit_code == 0, out.output
    assert "c:shot:clip_b.mov on b.mov" in out.output
    bundle = json.loads((proj["project"] / "review" / "notes_bundle.json").read_text())
    assert bundle["notes"][0]["id"] == "c:shot:clip_b.mov"
    js = run(["notes", "--project", str(proj["project"]), "--json"])
    assert json.loads(js.output)["schema"] == NT.BUNDLE_SCHEMA


def test_review_proposals_draft_then_validate(proj):
    write_notes(proj["project"], {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "use the other one"), "c:film:main": ("film", "main", "more warmth")})
    out = run(["proposals", "draft", "--project", str(proj["project"])])
    assert out.exit_code == 0, out.output
    assert "swap" in out.output and "needs the agent c:film:main" in out.output
    doc = json.loads((proj["project"] / "review" / "proposals.json").read_text())
    assert doc["schema"] == PR.SCHEMA_ID and [p["kind"] for p in doc["proposals"]] == ["swap"] and doc["needs_agent"][0]["note"] == "c:film:main"
    ok = run(["proposals", "validate", "--project", str(proj["project"])])
    assert ok.exit_code == 0 and "1 proposal(s): valid" in ok.output
    doc["proposals"][0]["payload"]["assets"]["b.mov"]["swap"] = "ghost.jpg"
    (proj["project"] / "review" / "proposals.json").write_text(json.dumps(doc))
    bad = run(["proposals", "validate", "--project", str(proj["project"])])
    assert bad.exit_code == 1 and "swap target 'ghost.jpg' is not in the project" in bad.output


def test_draft_dry_run_writes_nothing(proj):
    write_notes(proj["project"], {"c:shot:clip_b.mov": ("shot", "clip_b.mov", "too long")})
    out = run(["proposals", "draft", "--project", str(proj["project"]), "--dry-run"])
    assert out.exit_code == 0 and "dry run" in out.output and not (proj["project"] / "review" / "proposals.json").exists()


def test_a_trim_keeps_the_strongest_window_or_the_middle():
    from src.editorial.proposals import best_window_start
    curve = [[t / 4, 1.0 if 3.0 <= t / 4 <= 4.0 else 0.1] for t in range(0, 21)]   # a peak from 3 to 4 s in a 0 to 5 s slice
    start, how = best_window_start(curve, 0.0, 5.0, 2.0)
    assert 2.0 <= start <= 3.0 and start + 2.0 >= 4.0 and "strongest" in how
    start, how = best_window_start(None, 0.0, 5.0, 2.0)
    assert start == 1.5 and how == "its middle"
