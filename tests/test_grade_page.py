"""C7: the Grade tab's page code under a stub DOM (node): grade writes and their validation, the chapter offset, the mood edit, the filters.
The maths against the Python original is in test_grade.py."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from src.editorial import decisions as D
from src.editorial import sources as SRC
from src.editorial.export import APP_FILE
from src.render import correction as C

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node not installed")

STUB = r"""
class El {
  constructor() { this.innerHTML = ""; this.textContent = ""; this.hidden = false; this.value = ""; this.handlers = {}; this.dataset = {}; this.disabled = false; }
  addEventListener(t, f) { (this.handlers[t] = this.handlers[t] || []).push(f); }
  setAttribute() {} insertAdjacentHTML() {} remove() {} querySelectorAll() { return []; } getContext() { return null; }
}
const els = {}, $ = sel => els[sel] || (els[sel] = new El()), $$ = () => [];
globalThis.window = globalThis; globalThis.requestAnimationFrame = f => 1; globalThis.cancelAnimationFrame = () => {};
const CSS = { escape: x => x };
const document = { activeElement: null, createElement: () => new El(), head: { appendChild: () => {} } };
const toasts = [], toast = m => toasts.push(m);
const pending = []; function debounce(fn) { return (...a) => { pending.length = 0; pending.push(() => fn(...a)); }; }   // the commit waits for flush()
const flush = () => { while (pending.length) pending.pop()(); };
let touches = 0, histKey = null, saves = 0;
const touch = () => { touches++; };
const updateSaveState = () => {};
const requests = [], requestPreview = (...a) => requests.push(a), paintPreview = () => {}, previewId = (c, n) => n ? `${c}_s${n}` : c;
"""


def _page_pieces():
    s = APP_FILE.read_text(encoding="utf-8")
    lines = s.splitlines()
    helpers = "\n".join(ln for ln in lines if ln.startswith(("const esc =", "const nowIso =", "const rec = ", "const getF = ", "const clone = ", "function setF(")))
    story = s[s.index("const ST = S.story || null;"):s.index("const nl = s =>")]
    grade = s[s.index("/* ---- Grade maths"):s.index("/* ---- end Grade tab ---- */")]
    return helpers, story, grade


def _world():
    chapters = [{"id": "cold_open", "kind": "cold_open", "title": "Cold open"}, {"id": "ch1", "kind": "chapter", "title": "One", "card_title": "One"},
                {"id": "ch2", "kind": "chapter", "title": "Two"}]
    shots = [{"id": "s0", "asset": "a0.jpg", "group": "cold_open", "ord": 0, "type": "photo"},
             {"id": "s1", "asset": "a1.jpg", "group": "ch1", "ord": 1, "type": "photo"}, {"id": "s2", "asset": "a2.mov", "group": "ch1", "ord": 2, "type": "video"},
             {"id": "s3", "asset": "a3.jpg", "group": "ch1", "ord": 3, "type": "photo"}, {"id": "s4", "asset": "a4.jpg", "group": "ch2", "ord": 4, "type": "photo"}]
    gshots = {}
    for i, s in enumerate(shots):
        gshots[s["id"]] = {"id": s["id"], "asset": s["asset"], "chapter": s["group"], "type": s["type"], "hlg": s["type"] == "video", "lut": "srgb_x", "w": 512, "h": 288,
                           "before": f"media/grade/{s['id']}-b.jpg", "after": f"media/grade/{s['id']}-a.jpg", "sig": f"media/grade/{s['id']}-sig.js", "wave": "w.png", "vec": "v.png", "fcol": "f.jpg",
                           "auto": {"wb": [1, 1, 1], "ev": 0.1, "confidence": 0.8, "reasons": ["exposure held back from +0.38 to +0.08 EV so the frame does not clip or crush further"], "gain": [1.02, 1.0, 0.98]},
                           "applied": {"text": "exposure +0.10 EV"}, "warnings": [{"check": "clipped highlights", "text": "12 percent clipped"}] if s["id"] == "s2" else []}
    gshots["s4"]["auto"] = None
    grade = {"version": 1, "correction": {"enabled": True, "strength": 1.0}, "shots": gshots, "luts": {"srgb_x": {"n": 17, "src": "media/grade/lut_srgb_x.js"}}, "warn_source": "export",
             "scopes": {"wave_cols": 256, "vec_size": 256, "vec_scale": 240.0, "skin_deg": 123.0, "skin_tol": 20.0, "targets": [], "bands": [{"name": "crushed", "lo": 0, "hi": 6, "rgb": [1, 2, 3]}]}, "moods": ["cool_mist", "golden"]}
    story = {"title": "T", "forbidden": [], "chapters": [{"id": "ch1", "mood": {}}, {"id": "ch2", "mood": {"name": "golden", "intensity": 0.5}}], "moods": ["cool_mist", "golden"]}
    return {"project": {"id": "p"}, "chapters": chapters, "shots": shots, "grade": grade, "story": story, "run": {"run_id": "r"}}


def _run(tmp_path, body):
    helpers, story, grade = _page_pieces()
    world = _world()
    (tmp_path / "world.json").write_text(json.dumps(world))
    src = (STUB + "const fs = require('fs'); const S = JSON.parse(fs.readFileSync(" + json.dumps(str(tmp_path / "world.json")) + ", 'utf8'));\n"
           "const D = { assets: {}, comments: [], lexicon: {}, proposals: {}, edits: {} }, BASE = { assets: {}, comments: [], lexicon: {}, proposals: {}, edits: {} };\n"
           "const ui = { tab: 'grade' }, shotsById = new Map(S.shots.map(s => [s.id, s])), chapById = new Map(S.chapters.map(c => [c.id, c])), shotPlace = s => s.group === 'cold_open' ? 0 : s.ord;\n"
           + helpers + "\n" + story + "\n" + grade + "\n" + body)
    f = tmp_path / "ui.js"
    f.write_text(src)
    r = subprocess.run(["node", str(f)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_the_list_filters_by_chapter_warning_and_manual_grade(tmp_path):
    out = _run(tmp_path, r"""
const res = {};
res.all = grList().map(s => s.id);
G.chap = "ch1"; res.ch1 = grList().map(s => s.id);
G.chap = ""; G.warn = true; res.warn = grList().map(s => s.id);
G.warn = false; G.manual = true; res.noneManual = grList().map(s => s.id);
setF("a3.jpg", "grade", { exposure_ev: 0.5, temperature: 0, tint: 0, saturation: 1, look_strength: 1, auto: true });
res.manual = grList().map(s => s.id); G.manual = false;
res.html = grItemsHtml(); res.sel = (renderGrade(), G.sel);
console.log(JSON.stringify(res));
""")
    assert out["all"] == ["s0", "s1", "s2", "s3", "s4"] and out["ch1"] == ["s1", "s2", "s3"]
    assert out["warn"] == ["s2"] and out["noneManual"] == [] and out["manual"] == ["s3"]
    assert 'class="gr-badge warn"' in out["html"] and 'class="gr-badge man"' in out["html"] and 'src="media/grade/s3-a.jpg"' in out["html"]
    assert out["sel"] == "s0"


def test_a_c8_warning_from_the_render_is_labelled_as_rendered_and_one_from_the_export_as_at_export(tmp_path):
    out = _run(tmp_path, r"""
G.sel = "s2"; const res = {};
grShow(); res.exported = $("#grMain").innerHTML;
GR.warn_source = "film QA report"; grShow(); res.rendered = $("#grMain").innerHTML;
console.log(JSON.stringify(res));
""")
    assert "clipped highlights (at export)" in out["exported"] and "(as rendered)" not in out["exported"]
    assert "clipped highlights (as rendered)" in out["rendered"] and "does not carry the grade on screen" in out["rendered"]
    assert 'id="grLive"' in out["rendered"], "the live clipped and crushed numbers of the preview sit beside it"


def test_a_slider_writes_a_valid_grade_through_the_save_path_and_a_value_outside_the_range_is_refused(tmp_path):
    out = _run(tmp_path, r"""
const res = {}; G.sel = "s1"; res.beforeTouches = touches;
const el = (k, v) => ({ dataset: { gk: k }, value: String(v) });
grSliderInput(el("exposure_ev", 0.5)); res.work = G.work; res.err1 = $("#grErr").textContent;
flush(); res.written = JSON.parse(JSON.stringify(D.assets["a1.jpg"])); res.touches = touches - res.beforeTouches; res.histKey = histKey; res.workAfter = G.work;
grSliderInput(el("saturation", 1.6)); res.bad = G.work; res.err2 = $("#grErr").textContent;
grSliderInput(el("temperature", -0.4)); flush(); res.both = D.assets["a1.jpg"].grade;
grSliderInput(el("exposure_ev", 0)); grSliderInput(el("temperature", 0)); flush(); res.neutralised = D.assets["a1.jpg"].grade;
res.nGrade = $("#nGrade").textContent; res.errors = gradeErrors();
D.assets["a2.mov"] = { grade: { exposure_ev: 9 } }; res.errors2 = gradeErrors().map(e => e.path);
G.work = null; grSliderInput(el("highlights", 1.2)); res.hlBad = G.work; res.hlErr = $("#grErr").textContent; grSliderInput(el("highlights", -0.5)); res.hlOk = G.work && G.work.highlights;
console.log(JSON.stringify(res));
""")
    assert out["work"]["exposure_ev"] == 0.5 and out["err1"] == "" and out["workAfter"] is None
    g = out["written"]["grade"]
    assert g == {"exposure_ev": 0.5, "temperature": 0, "tint": 0, "saturation": 1, "look_strength": 1, "highlights": 0, "auto": True} and out["written"]["ts"]["grade"]
    C.Grade.model_validate(g)
    assert out["touches"] == 1 and out["histKey"] == "grade:a1.jpg", "one write, one undo step per drag"
    assert out["bad"] is None and "saturation 1.6 is outside 0.5 to 1.5" in out["err2"], "refused in the page, never stored"
    assert out["both"]["temperature"] == -0.4 and out["both"]["exposure_ev"] == 0.5
    assert out["neutralised"] is None, "back to neutral stores no grade"
    assert out["errors"] == [] and out["errors2"] == ["grade of a2.mov"]
    assert out["hlBad"] is None and "highlights 1.2 is outside -1 to 1" in out["hlErr"] and out["hlOk"] == -0.5, "the Highlights slider is range-checked like the others"


def test_auto_off_reset_and_the_look_strength_note(tmp_path):
    out = _run(tmp_path, r"""
const res = {}; G.sel = "s1";
const box = { id: "grAuto", checked: false, dataset: {} };
$("#viewGrade").handlers.change[0]({ target: box, }); res.auto = D.assets["a1.jpg"] && D.assets["a1.jpg"].grade;
res.html = $("#grMain").innerHTML; res.autoBox = $("#grAuto1").innerHTML;
grReset(); res.reset = D.assets["a1.jpg"].grade; const t = touches; grReset(); res.resetTwice = touches - t;
G.sel = "s0"; grShow(); res.cold = $("#grMain").innerHTML; G.sel = "s4"; grShow(); res.unmeasured = $("#grMain").innerHTML;
console.log(JSON.stringify(res));
""")
    assert out["auto"] == {"exposure_ev": 0, "temperature": 0, "tint": 0, "saturation": 1, "look_strength": 1, "highlights": 0, "auto": False}, "auto off alone is a grade: it is the whole correction"
    assert "Automatic correction is off for this shot" in out["html"] and "applies after the next pipeline update" in out["html"]
    assert all(f'data-gk="{k}"' in out["html"] for k in ("exposure_ev", "temperature", "tint", "saturation", "highlights", "look_strength"))
    assert "exposure held back from +0.38" in out["autoBox"] and "Confidence in the white balance 80%" in out["autoBox"]
    assert out["reset"] is None and out["resetTwice"] == 0
    assert 'id="grRender" disabled' in out["cold"] and 'id="grRender" disabled' not in out["html"]
    assert "not measured for this shot" in out["unmeasured"]


def test_the_chapter_offset_is_written_as_per_shot_grades_in_one_undo_step_and_refused_whole_when_one_shot_overflows(tmp_path):
    out = _run(tmp_path, r"""
const res = {}; G.sel = "s1";
setF("a3.jpg", "grade", { exposure_ev: 1.8, temperature: 0, tint: 0, saturation: 1, look_strength: 1, auto: true });
setF("a2.mov", "grade", { exposure_ev: 0.25, temperature: 0.1, tint: 0, saturation: 1.1, look_strength: 1, auto: false });
G.off = { exposure_ev: 0.4, temperature: -0.1, tint: 0, saturation: 0.9 }; const before = JSON.stringify(D.assets); const t0 = touches;
grApplyOffset(); res.refusedUnchanged = JSON.stringify(D.assets) === before; res.refusedTouches = touches - t0; res.toast = toasts[toasts.length - 1];
G.off = { exposure_ev: 0.1, temperature: -0.1, tint: 0, saturation: 0.9 }; const t1 = touches; grApplyOffset();
res.grades = Object.fromEntries(["a1.jpg", "a2.mov", "a3.jpg", "a4.jpg", "a0.jpg"].map(a => [a, (D.assets[a] && D.assets[a].grade) ?? null]));
res.touches = touches - t1; res.histKey = histKey; res.offAfter = G.off; res.toast2 = toasts[toasts.length - 1];
console.log(JSON.stringify(res));
""")
    assert out["refusedUnchanged"] and out["refusedTouches"] == 0 and "a3.jpg" in out["toast"] and "Nothing was changed" in out["toast"]
    g = out["grades"]
    assert g["a1.jpg"] == {"exposure_ev": 0.1, "temperature": -0.1, "tint": 0, "saturation": 0.9, "look_strength": 1, "highlights": 0, "auto": True}
    assert g["a2.mov"] == {"exposure_ev": 0.35, "temperature": 0.0, "tint": 0, "saturation": 0.99, "look_strength": 1, "highlights": 0, "auto": False}, "added to the shot's own grade; auto stays"
    assert g["a3.jpg"]["exposure_ev"] == 1.9 and g["a4.jpg"] is None and g["a0.jpg"] is None, "only the shots of this chapter"
    assert out["touches"] == 1 and out["histKey"] == "gradeoffset:ch1"
    assert out["offAfter"] == {"exposure_ev": 0, "temperature": 0, "tint": 0, "saturation": 1} and "3 shot" in out["toast2"]
    for v in g.values():
        if v:
            C.Grade.model_validate(v)


def test_a_chapter_mood_is_a_story_edit_the_ingest_applies_and_a_wrong_name_is_refused(tmp_path):
    out = _run(tmp_path, r"""
const res = {}; G.sel = "s1";
const sel = (v) => ({ id: "", dataset: { gmood: "name" }, value: v });
$("#viewGrade").handlers.change[0]({ target: sel("cool_mist") }); res.afterName = JSON.parse(JSON.stringify(D.edits));
$("#viewGrade").handlers.change[0]({ target: sel("sepia") }); res.afterBad = Object.keys(D.edits); res.toast = toasts[toasts.length - 1];
$("#viewGrade").handlers.input[0]({ target: { dataset: { gmood: "intensity" }, value: "0.7" } }); res.afterIntensity = JSON.parse(JSON.stringify(D.edits));
G.sel = "s4"; $("#viewGrade").handlers.change[0]({ target: sel("") }); res.cleared = JSON.parse(JSON.stringify(D.edits["chapters/ch2/mood/name"]));
res.errors = editErrors(); res.html = (grChapterHtml(grCurrent()), $("#grChapBox").innerHTML);
console.log(JSON.stringify(res));
""")
    assert out["afterName"]["chapters/ch1/mood/name"]["value"] == "cool_mist" and "sepia" not in json.dumps(out["afterBad"]) and "unknown mood" in out["toast"]
    assert out["afterIntensity"]["chapters/ch1/mood/intensity"]["value"] == 0.7
    assert out["cleared"]["value"] == "", "clearing the name of a chapter that has one is an edit"
    assert out["errors"] == []
    assert "Mood" in out["html"] and 'value="golden"' in out["html"]
    # the edits the page wrote are exactly what the ingest applies to story.yaml (name, intensity, and clearing)
    root = tmp_path / "proj"
    root.mkdir()
    data = {"title": "T", "project_id": "p", "chapters": [{"id": "ch1", "name": "One", "center": {"lat": 1, "lon": 2}, "match": {"anything": True}, "script": "Hello there."},
                                                          {"id": "ch2", "name": "Two", "center": {"lat": 1, "lon": 2}, "match": {"anything": True}, "script": "Hello again.",
                                                           "mood": {"name": "golden", "intensity": 0.5}}]}
    (root / "story.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    import os
    os.utime(root / "story.yaml", (1, 1))
    edits = {k: {"value": v["value"], "ts": "2026-10-07T10:00:00+00:00"} for e in (out["afterIntensity"], {"chapters/ch2/mood/name": out["cleared"]}) for k, v in e.items()}
    rep = SRC.apply_edits(root, edits)
    assert not rep.errors, rep.errors
    new = yaml.safe_load((root / "story.yaml").read_text())
    assert new["chapters"][0]["mood"] == {"name": "cool_mist", "intensity": 0.7}
    assert "mood" not in new["chapters"][1], "a chapter left with no name has no mood: the key goes"
    assert not rep.changed_scripts and not any("mood" in c for c in (SRC.read_changed(root).get("cards") or [])), "a mood never marks scripts or cards as changed"


def test_the_ingest_refuses_a_mood_name_that_does_not_exist_and_an_intensity_outside_0_to_1(tmp_path):
    for path, value in (("chapters/ch1/mood/name", "sepia"), ("chapters/ch1/mood/intensity", 1.5), ("chapters/ch1/mood/temperature", 0.3)):
        e = {path: {"value": value, "ts": "2026-10-07T10:00:00+00:00"}}
        root = tmp_path / path.replace("/", "_")
        root.mkdir()
        (root / "story.yaml").write_text(yaml.safe_dump({"title": "T", "project_id": "p", "chapters": [{"id": "ch1", "name": "One", "center": {"lat": 1, "lon": 2}, "match": {"anything": True}, "script": "Hi."}]}))
        import os
        os.utime(root / "story.yaml", (1, 1))
        rep = SRC.apply_edits(root, e)
        assert rep.errors, path


def test_a_mood_edit_does_not_change_what_the_planner_or_the_plan_stage_consumed(tmp_path):
    from src.editorial.overrides import Overrides
    st = D.empty_state()
    base = Overrides(st, {}, {}).fingerprint()
    st["edits"]["chapters/ch1/mood/name"] = {"value": "golden", "ts": "2026-10-07T10:00:00+00:00"}
    assert Overrides(st, {}, {}).fingerprint() == base, "a mood is a picture edit: it must not re-plan"
    st["edits"]["chapters/ch1/script"] = {"value": "New words.", "ts": "2026-10-07T10:00:00+00:00"}
    assert Overrides(st, {}, {}).fingerprint() != base, "a script edit still does"


def test_a_grade_or_a_chapter_mood_does_not_change_the_previews_plan_key(tmp_path):
    """The Grade tab's Render this shot must cost a render of the shot, not a new plan: the preview's plan key leaves the picture-only
    components out, and a grade or a mood is only ever one of those."""
    from test_editorial_fixtures import make_project

    from src.core.manifest import ProjectManifest
    from src.render import preview as PV
    from src.render.checkpoint import project_inputs

    root = make_project(tmp_path)["project"]

    def key():
        full = project_inputs(ProjectManifest.load(root), None)
        return full, {k: v for k, v in full.items() if k not in PV.PICTURE_ONLY_INPUTS}

    full0, plan0 = key()
    (root / "review").mkdir(exist_ok=True)
    grade = {"exposure_ev": 0.5, "temperature": 0.0, "tint": 0.0, "saturation": 1.0, "look_strength": 1.0, "auto": True}
    (root / "review" / "decisions.json").write_text(json.dumps({
        "schema": "movie-maker.review-decisions", "version": 1, "saved_at": "2026-10-07T10:00:00+00:00", "comments": [], "lexicon": {},
        "assets": {"a.jpg": {"grade": grade, "ts": {"grade": "2026-10-07T10:00:00+00:00"}}},
        "edits": {"chapters/ch1/mood/name": {"value": "golden", "ts": "2026-10-07T10:00:00+00:00"}}}))
    data = yaml.safe_load((root / "story.yaml").read_text())
    data["chapters"][0]["mood"] = {"name": "golden", "intensity": 0.6}
    data["outputs"] = ["sdr709"]     # the SDR master alone (the default is an HDR master beside it, O2): an extra picture and encode, never a different plan
    (root / "story.yaml").write_text(yaml.safe_dump(data, allow_unicode=True))
    full1, plan1 = key()
    assert full1 != full0 and "correction" in full1 and "mood" in full1 and "outputs" in full1, "the picture stage still sees all three"
    assert plan1 == plan0, "the plan's key does not"


def test_the_decisions_hash_is_a_denylist_and_a_new_top_level_key_is_a_planning_key_until_someone_says_otherwise(tmp_path):
    """``checkpoint._picture_only_edits_removed``: schema and the page's stamps are not decisions, a grade or a mood is not a planning decision,
    and anything else in the file is, so a field a later version adds cannot be silently ignored."""
    from src.editorial import decisions as D
    from src.render import checkpoint as CP

    classified = set(CP.DECISIONS_NON_PLANNING) | set(CP.DECISIONS_PLANNING)
    assert set(D.empty_doc()) <= classified, f"decisions.empty_doc has keys the planning rule does not classify: {sorted(set(D.empty_doc()) - classified)}"

    def hashed(doc):
        (tmp_path / "review").mkdir(exist_ok=True)
        (tmp_path / "review" / "decisions.json").write_text(json.dumps(doc))
        (tmp_path / "story.yaml").write_text("title: T\n")
        return CP._picture_only_edits_removed(tmp_path, {}).get("decisions.json")
    base = D.empty_doc("p")
    assert hashed(base) is None, "an empty document is no decisions"
    stamped = {**base, "saved_at": "2030-01-01T00:00:00+00:00", "snapshot_id": "x", "run_id": "r", "author": "someone"}
    assert hashed(stamped) is None
    graded = {**base, "assets": {"a.jpg": {"grade": {"exposure_ev": 1.0}, "ts": {"grade": "2026-10-07T10:00:00+00:00"}}}, "edits": {"chapters/c/mood/name": {"value": "golden", "ts": "t"}}}
    assert hashed(graded) is None, "a file of grades and moods only holds nothing the plan reads"
    for key, val in (("assets", {"a.jpg": {"stars": 4, "ts": {"stars": "t"}}}), ("order", {"shots": ["a.jpg"], "ts": "t"}), ("comments", [{"id": "c1", "text": "x"}]),
                     ("lexicon", {"w": {"word": "W"}}), ("edits", {"chapters/c/script": {"value": "x", "ts": "t"}}), ("proposals", {"p1": {"status": "accepted"}}),
                     ("a_future_planning_field", {"x": 1})):
        h = hashed({**base, key: val})
        assert h is not None, f"{key} is a planning decision and must reach the hash"
    assert hashed({**base, "a_future_planning_field": {"x": 1}}) != hashed({**base, "a_future_planning_field": {"x": 2}})
