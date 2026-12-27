"""Q6: the review page's Proposals tab. The page code (decisions access, the undo stack, mergeDoc and the proposals block) runs under node
with a stub DOM, so accepting and rejecting are tested against the page's own logic: the payload lands in the decisions exactly as a hand edit
would, one accept is one undo step, undo and redo restore it, statuses merge by timestamp, and the result is a decisions.json Python accepts."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from src.editorial import decisions as D
from src.editorial.export import APP_FILE

PAGE = APP_FILE
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _between(s, a, b):
    return s[s.index(a):s.index(b)]


def _lines(s, *prefixes):
    return "\n".join(line for line in s.splitlines() if line.startswith(prefixes))


def page_source():
    s = PAGE.read_text(encoding="utf-8")
    helpers = _lines(s, "const esc =", "const nowIso", "const tsNum", "const clone", "const fmtT", "const fmtDur", "const FIELDS", "const nz =", "const show =", "const touch =")
    parts = [
        _between(s, "/* decisions access */", "/* order */"),
        _between(s, "/* order */", "/* ============================================================ lexicon view */"),
        _between(s, "/* ---- one undo/redo stack", "/* ---- Revert:"),
        _between(s, "function mergeDoc(doc", "async function connect"),
        _between(s, "function diffs() {", "function renderNotes() {"),
        _between(s, "/* ============================================================ proposals (Q6)", "/* ---- end Proposals ---- */"),
    ]
    return helpers, "\n".join(parts)


STUBS = r"""
const els = {}; const stub = (id) => els[id] = els[id] || { id, innerHTML: "", textContent: "", hidden: false, dataset: {}, handlers: {}, addEventListener(t, f) { (this.handlers[t] = this.handlers[t] || []).push(f); }, closest() { return null; } };
const $ = (sel) => stub(sel); const $$ = () => [];
const document = { activeElement: { tagName: "BODY", dataset: {}, id: "", className: "", closest() { return null; } }, addEventListener() { } };
const window = { scrollY: 0, scrollTo() { }, addEventListener() { } };
const setInterval = () => 0;
const toasts = []; const toast = m => toasts.push(m);
let dirty = false, LEXCACHE = null, canWrite = false, dirHandle = null; const ui = { tab: "shots" };
const calls = []; const mark = n => (...a) => calls.push(n);
const renderHeader = mark("header"), renderStrip = mark("strip"), renderRows = mark("rows"), updateSaveState = () => { }, scheduleAutosave = () => { }, refreshRevertSoon = () => { }, refreshRevert = () => { };
const rerenderRow = id => calls.push("row:" + id);
const invalidateLex = () => { }, renderPron = () => { }, renderVo = () => { }, renderNotes = () => { }, renderLib = () => { }, renderScript = () => { }, renderScore = () => { }, renderCards = () => { };
const showTab = () => { }, jumpTo = () => { }, safeStore = () => null, edited = () => false;
const baseVal = () => undefined, ev = p => (D.edits[p] || {}).value ?? ({ "chapters/ch1/script": "Old script." })[p];
"""

SNAPSHOT = r"""
const S = { project: { id: "demo" }, run: { run_id: "r1" }, snapshot_id: "s1",
  shots: [
    { id: "clip_b", asset: "b.mov", type: "video", group: "ch1", ord: 1, src_in: 0.5, src_out: 3.0, src_dur: 10, tl_in: 9, dur: 2.5, thumb: "media/thumbs/b.jpg", extra: {}, alternatives: [{ asset_id: "alt.jpg", thumb: "media/thumbs/alt.jpg" }], agent_stars: 3 },
    { id: "clip_s", asset: "slow.mov", type: "video", group: "ch1", ord: 2, src_in: 0, src_out: 4, src_dur: 8, tl_in: 12, dur: 8, thumb: "media/thumbs/s.jpg", extra: { speed: 0.5 }, alternatives: [] },
    { id: "clip_a", asset: "a.jpg", type: "photo", group: "ch2", ord: 3, src_in: 0, src_out: 3, tl_in: 30, dur: 3, thumb: null, extra: {}, alternatives: [] } ],
  chapters: [{ id: "ch1", title: "One", card_title: "One" }, { id: "ch2", title: "Two" }], library: [{ id: "twin.mov", thumb: "media/lib/twin.jpg", type: "video", agent_stars: 4.5 }, { id: "plain.jpg", thumb: null, type: "photo" }] };
const shotsById = new Map(S.shots.map(s => [s.id, s])), shotByAsset = new Map(S.shots.map(s => [s.asset, s])), chapById = new Map(S.chapters.map(c => [c.id, c])), libById = new Map(S.library.map(x => [x.id, x]));
const clipDur = s => s.src_dur || 1;
const NOTE = (id, text, extra) => Object.assign({ id, target_kind: "shot", target_id: "clip_b", asset_id: "b.mov", text, author: "owner", created_at: "2026-10-07T10:00:00Z", updated_at: "2026-10-07T10:00:00Z", deleted: false }, extra || {});
let D = { schema: "movie-maker.review-decisions", version: 1, assets: {}, comments: [NOTE("c:shot:clip_b", "too long, use the other one")], lexicon: {}, edits: {}, order: null, proposals: {} };
let BASE = clone(D), SAVED = clone(D);
let undoStack = null;
"""

PROPOSALS = r"""
const P = (id, kind, payload, extra) => Object.assign({ id, notes: ["c:shot:clip_b"], kind, payload, rationale: "Because.", confidence: 0.7, source: "rule:x" }, extra || {});
const DOC = (list, extra) => Object.assign({ schema: "movie-maker.review-proposals", version: 1, run_id: "r1", generated_at: "2026-10-07T11:00:00Z", author: "built-in rules", proposals: list, needs_agent: [] }, extra || {});
function load(list, extra) { PROP = propParse(DOC(list, extra)); return PROP; }
const steps = () => undoStack.length;
const sleep = ms => new Promise(r => setTimeout(r, ms));   // two actions within 12 ms count as one gesture for undo
"""


def run_node(tmp_path, body):
    helpers, rest = page_source()
    src = STUBS + helpers + SNAPSHOT.replace("let undoStack = null;", "") + rest + PROPOSALS + "\n(async () => { const out = {};\n" + body + "\nconsole.log(JSON.stringify(out)); })();\n"
    f = tmp_path / "t.js"
    f.write_text(src, encoding="utf-8")
    r = subprocess.run(["node", str(f)], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


# ----------------------------------------------------------------------------- parsing

def test_parse_keeps_good_proposals_and_reports_bad_ones(tmp_path):
    o = run_node(tmp_path, r"""
const good = P("p_1", "trim", { assets: { "b.mov": { slice: [0.5, 2.25] } } });
const p = propParse(DOC([good, P("p_1", "trim", {}), { id: "p_2", kind: "zoom", notes: [] }, { kind: "trim" }, null, P("p_3", "other", {}, { confidence: "high" })],
  { needs_agent: [{ note: "c:film:main", text: "warmer", why: "no rule" }, { text: "no note id" }] }));
out.ids = p.list.map(x => x.id); out.problems = p.problems.length; out.conf = p.list.map(x => x.confidence); out.needs = p.needs;
out.foreign = propParse({ schema: "other" }).list.length; out.none = propParse(null).list.length;
out.newer = propParse({ schema: "movie-maker.review-proposals", version: 2, proposals: [good] }); out.meta = [p.runId, p.author];
""")
    assert o["ids"] == ["p_1", "p_3"] and o["problems"] == 4 and o["conf"] == [0.7, None]
    assert o["needs"] == [{"note": "c:film:main", "text": "warmer", "why": "no rule"}] and o["foreign"] == 0 and o["none"] == 0
    assert o["newer"]["list"] == [] and "version 2" in o["newer"]["problems"][0] and o["meta"] == ["r1", "built-in rules"]


# ----------------------------------------------------------------------------- accept

def test_accepting_a_trim_applies_it_like_a_hand_edit_as_one_undo_step(tmp_path):
    o = run_node(tmp_path, r"""
load([P("p_trim", "trim", { assets: { "b.mov": { slice: [0.5, 2.25] } } })]);
out.before = [propStatus("p_trim"), steps()];
propAccept("p_trim");
const r = D.assets["b.mov"]; out.after = { slice: r.slice, sliceTs: !!r.ts.slice, status: propStatus("p_trim"), rec: D.proposals.p_trim, steps: steps(), label: undoStack[0].label, dirty };
out.sliceOf = sliceOf(S.shots[0]); out.dur = (sliceOf(S.shots[0])[1] - sliceOf(S.shots[0])[0]);
out.calls = calls.slice();
out.toast = toasts[toasts.length - 1];
// undo: the slice and the status go back together, stamped fresh so they beat what a save already holds
const stamped = D.proposals.p_trim.ts;
undo(); out.undone = { slice: (D.assets["b.mov"] || {}).slice ?? null, status: propStatus("p_trim"), ts: D.proposals.p_trim.ts !== stamped, redo: redoStack.length };
redo(); out.redone = { slice: D.assets["b.mov"].slice, status: propStatus("p_trim") };
""")
    assert o["before"] == ["pending", 0]
    a = o["after"]
    assert a["slice"] == [0.5, 2.25] and a["sliceTs"] and a["status"] == "accepted" and a["steps"] == 1 and a["label"] == "proposal accepted (trim)" and a["dirty"]
    assert a["rec"]["kind"] == "trim" and a["rec"]["notes"] == ["c:shot:clip_b"] and a["rec"]["ts"]
    assert o["sliceOf"] == [0.5, 2.25] and o["dur"] == 1.75
    assert "row:clip_b" in o["calls"] and "strip" in o["calls"] and "header" in o["calls"] and "Accepted: Trim on b.mov" in o["toast"]
    assert o["undone"] == {"slice": None, "status": "pending", "ts": True, "redo": 1}
    assert o["redone"] == {"slice": [0.5, 2.25], "status": "accepted"}


def test_each_kind_lands_in_the_same_fields_a_hand_edit_sets(tmp_path):
    o = run_node(tmp_path, r"""
load([P("swap", "swap", { assets: { "b.mov": { swap: "twin.mov" } } }), P("stars", "stars", { assets: { "b.mov": { stars: 5 } } }),
      P("never", "never", { assets: { "a.jpg": { never: true } } }), P("must", "must", { assets: { "slow.mov": { must: true, never: false } } }),
      P("move", "move", { assets: { "a.jpg": { group: "ch1" } }, order: { shots: ["a.jpg", "b.mov", "slow.mov"] } }),
      P("len", "chapter_length", { assets: { "b.mov": { slice: [0.5, 1.9] }, "slow.mov": { slice: [0, 2.4] } } }),
      P("script", "script_edit", { edits: { "chapters/ch1/script": { value: "A new script." } } }), P("other", "other", {})]);
// a shot that was must-use turns that off when a never proposal is accepted, as the buttons do
D.assets["a.jpg"] = { must: true, ts: { must: "2026-10-01T00:00:00Z" } };
for (const id of ["swap", "stars", "never", "must", "move", "len", "script", "other"]) { propAccept(id); await sleep(15); }
out.assets = Object.fromEntries(Object.entries(D.assets).map(([k, r]) => [k, Object.fromEntries(Object.entries(r).filter(([f]) => f !== "ts"))]));
out.order = D.order; out.edits = D.edits; out.statuses = Object.fromEntries(Object.entries(D.proposals).map(([k, v]) => [k, v.status])); out.steps = steps();
out.tsFields = Object.keys(D.assets["b.mov"].ts).sort();
out.rows = calls.filter(c => c === "rows").length;
""")
    # a stars proposal is a rating like one made by hand: 5 stars also sets must, as clicking the fifth star does (the flags are what the planner reads)
    assert o["assets"]["b.mov"] == {"swap": "twin.mov", "stars": 5, "must": True, "never": False, "slice": [0.5, 1.9]}
    assert o["assets"]["a.jpg"] == {"must": False, "never": True, "group": "ch1"}
    assert o["assets"]["slow.mov"] == {"must": True, "never": False, "slice": [0, 2.4]}
    assert o["order"]["shots"] == ["a.jpg", "b.mov", "slow.mov"] and o["order"]["run_id"] == "r1" and o["order"]["ts"]
    assert o["edits"]["chapters/ch1/script"]["value"] == "A new script." and o["edits"]["chapters/ch1/script"]["ts"]
    assert set(o["statuses"].values()) == {"accepted"} and len(o["statuses"]) == 8 and o["steps"] == 8 and o["rows"] == 1
    assert o["tsFields"] == ["must", "never", "slice", "stars", "swap"]


def test_accepting_stars_rates_like_the_stars_do_on_never_must_and_unflagged_assets(tmp_path):
    """The real propApplyTo and propChanges: 1 star sets never, 5 stars sets must, 2 to 4 clear both, whatever the asset held before."""
    o = run_node(tmp_path, r"""
const held = { must: { must: true, stars: 3 }, never: { never: true }, none: null }, out2 = {};
for (const [name, start] of Object.entries(held)) for (const n of [1, 3, 5]) {
  D.assets = {}; D.proposals = {}; if (start) D.assets["a.jpg"] = { ...start, ts: { must: "2026-10-01T00:00:00Z" } };
  load([P("p", "stars", { assets: { "a.jpg": { stars: n } } })]);
  const before = propChanges(PROP.list[0]).map(c => c.field + ":" + c.same).sort().join(",");
  propAccept("p");
  const r = D.assets["a.jpg"]; out2[name + n] = { stars: r.stars, must: r.must, never: r.never, ts: ["stars", "must", "never"].every(f => !!r.ts[f]), humanStars: humanStars(r), inEffect: propInEffect(PROP.list[0]), before };
}
out.r = out2;
""")
    r = o["r"]
    for name in ("must", "never", "none"):
        assert r[f"{name}1"]["stars"] == 1 and r[f"{name}1"]["never"] is True and r[f"{name}1"]["must"] is False, name
        assert r[f"{name}3"]["stars"] == 3 and r[f"{name}3"]["never"] is False and r[f"{name}3"]["must"] is False, name
        assert r[f"{name}5"]["stars"] == 5 and r[f"{name}5"]["must"] is True and r[f"{name}5"]["never"] is False, name
        for n in (1, 3, 5):
            assert r[f"{name}{n}"]["ts"] and r[f"{name}{n}"]["humanStars"] == n and r[f"{name}{n}"]["inEffect"] is True
    assert "must:false" in r["none5"]["before"] and "stars:false" in r["none5"]["before"], "the page shows the flag the acceptance will set"
    assert r["must5"]["before"].split(",").count("stars:false") == 1


def test_the_planned_slice_and_the_base_chapter_store_nothing_like_a_hand_edit(tmp_path):
    o = run_node(tmp_path, r"""
load([P("p1", "trim", { assets: { "b.mov": { slice: [0.5, 3.0] } } }), P("p2", "move", { assets: { "b.mov": { group: "ch1" } } })]);
out.same = [propInEffect(PROP.list[0]), propInEffect(PROP.list[1])];
propAccept("p1"); propAccept("p2");
out.rec = [D.assets["b.mov"].slice, D.assets["b.mov"].group];
""")
    assert o["same"] == [True, True] and o["rec"] == [None, None]


def test_slow_motion_trim_shows_film_seconds(tmp_path):
    o = run_node(tmp_path, r"""
load([P("p1", "trim", { assets: { "slow.mov": { slice: [0, 2.0] } } })]);
out.html = propCardHTML(PROP.list[0]);
""")
    assert "(8.0 s in the film)" in o["html"] and "(4.0 s)" in o["html"]   # 4 s of source at half speed is 8 s of film


# ----------------------------------------------------------------------------- reject, reopen, undo

def test_rejecting_records_the_status_and_changes_nothing_else(tmp_path):
    o = run_node(tmp_path, r"""
load([P("p1", "swap", { assets: { "b.mov": { swap: "twin.mov" } } })]);
const before = JSON.stringify(D.assets);
propReject("p1"); await sleep(15);
out.rec = D.proposals.p1; out.assets = JSON.stringify(D.assets) === before; out.steps = steps(); out.label = undoStack[0].label; out.tab = [els['.tab[data-tab="prop"]'].hidden, els["#nProp"].textContent];
out.again = (propReject("p1"), steps());
propReopen("p1"); out.reopened = [propStatus("p1"), steps()]; await sleep(15);
propAccept("p1"); await sleep(15); propReopen("p1"); out.acceptedStaysAccepted = propStatus("p1");     // only a rejection can be offered again
undo(); undo(); undo(); out.afterUndo = [propStatus("p1"), D.assets["b.mov"] ? D.assets["b.mov"].swap ?? null : null];
""")
    assert o["rec"]["status"] == "rejected" and o["rec"]["kind"] == "swap" and o["assets"] and o["steps"] == 1 and o["label"] == "proposal rejected (swap)"
    assert o["tab"] == [False, "0"] or o["tab"] == [False, ""]
    assert o["again"] == 1 and o["reopened"] == ["pending", 2] and o["acceptedStaysAccepted"] == "accepted" and o["afterUndo"] == ["pending", None]


def test_a_decided_proposal_is_not_offered_again(tmp_path):
    o = run_node(tmp_path, r"""
load([P("p1", "stars", { assets: { "b.mov": { stars: 4 } } }), P("p2", "stars", { assets: { "a.jpg": { stars: 2 } } })]);
propReject("p1"); renderProposals();
const h = els["#viewProp"].innerHTML;
out.todo = [h.includes('data-pacc="p1"'), h.includes('data-pacc="p2"')]; out.sections = [h.includes("To decide (1)"), h.includes("Decided (1)")]; out.offer = h.includes('data-preopen="p1"');
out.summary = (h.match(/<b>1<\/b> to decide/) || []).length;
""")
    assert o["todo"] == [False, True] and o["sections"] == [True, True] and o["offer"] and o["summary"] == 1


# ----------------------------------------------------------------------------- saving and merging

def test_statuses_travel_in_the_saved_document_and_merge_by_timestamp(tmp_path):
    o = run_node(tmp_path, r"""
load([P("p1", "trim", { assets: { "b.mov": { slice: [0.5, 2.25] } } }), P("p2", "stars", { assets: { "a.jpg": { stars: 2 } } })]);
propAccept("p1"); propReject("p2");
out.saved = clone(D);
// an older save must not undo a newer decision, a newer one wins
const T = { assets: {}, comments: [], lexicon: {}, edits: {}, proposals: { p1: { status: "rejected", ts: "2000-01-01T00:00:00Z" }, p9: { status: "accepted", ts: "2999-01-01T00:00:00Z" } } };
const n = mergeDoc({ schema: "movie-maker.review-decisions", saved_at: "2026-10-07T12:00:00Z", proposals: D.proposals, assets: {} }, T);
out.merged = [n, T.proposals.p1.status, T.proposals.p2.status, T.proposals.p9.status];
const d2 = clone(D); const n2 = mergeDoc({ schema: "movie-maker.review-decisions", proposals: { p1: { status: "rejected", ts: "2000-01-01T00:00:00Z" } } }, d2); out.older = [n2, d2.proposals.p1.status];
const d3 = clone(D); mergeDoc({ schema: "movie-maker.review-decisions", proposals: { p1: { status: "rejected", ts: "2999-01-01T00:00:00Z" } } }, d3); out.newer = d3.proposals.p1.status;
out.diffs = diffs().filter(x => x.kind === "proposal").map(x => [x.id, x.e.status]);
""")
    assert o["merged"] == [2, "accepted", "rejected", "accepted"] and o["older"] == [0, "accepted"] and o["newer"] == "rejected"
    assert o["diffs"] == [["p1", "accepted"], ["p2", "rejected"]]
    doc = o["saved"]
    # what the page saves is a decisions.json the Python side accepts, merges and hands back
    doc.update(project="demo", run_id="r1", saved_at="2026-10-07T12:00:00+00:00")
    D.validate_doc(doc)
    state, changes = D.merge(D.empty_state(), doc)
    assert state["assets"]["b.mov"]["slice"] == [0.5, 2.25]
    assert {(c.kind, c.target, c.new) for c in changes if c.kind == "proposal"} == {("proposal", "p1", "accepted"), ("proposal", "p2", "rejected")}
    assert D.state_to_doc(state)["proposals"]["p1"]["status"] == "accepted"


def test_a_pending_entry_left_by_undo_validates_and_merges(tmp_path):
    o = run_node(tmp_path, r"""
load([P("p1", "must", { assets: { "b.mov": { must: true } } })]);
propAccept("p1"); undo(); out.doc = clone(D);
""")
    doc = o["doc"]
    doc.update(project="demo", saved_at="2026-10-07T12:00:00+00:00")
    assert doc["proposals"]["p1"]["status"] == "pending"
    D.validate_doc(doc)
    state, _ = D.merge(D.empty_state(), doc)
    assert state["proposals"]["p1"]["value"]["status"] == "pending"


# ----------------------------------------------------------------------------- what the page shows

def test_cards_show_the_note_thumbnails_and_a_trim_bar(tmp_path):
    o = run_node(tmp_path, r"""
load([P("swap", "swap", { assets: { "b.mov": { swap: "twin.mov" } } }, { confidence: 0.75, rationale: "Uses twin.mov instead of b.mov: <same moment>." }),
      P("trim", "trim", { assets: { "b.mov": { slice: [0.5, 2.25] } } }), P("noimg", "swap", { assets: { "b.mov": { swap: "plain.jpg" } } }),
      P("chap", "chapter_length", { assets: { "b.mov": { slice: [0.5, 1.9] } } }, { notes: ["c:gone"] }), P("scr", "script_edit", { edits: { "chapters/ch1/script": { value: "A <new> script." } } }), P("adv", "other", {})],
     { needs_agent: [{ note: "c:film:main", text: "more of Elin", why: "no built-in rule matches this wording" }] });
out.swap = propCardHTML(PROP.list[0]); out.trim = propCardHTML(PROP.list[1]); out.noimg = propCardHTML(PROP.list[2]); out.chap = propCardHTML(PROP.list[3]); out.scr = propCardHTML(PROP.list[4]); out.adv = propCardHTML(PROP.list[5]);
renderProposals(); out.page = els["#viewProp"].innerHTML; propTab(); out.tab = [els['.tab[data-tab="prop"]'].hidden, els["#nProp"].textContent];
""")
    sw = o["swap"]
    assert "too long, use the other one" in sw and 'src="media/thumbs/b.jpg"' in sw and 'src="media/lib/twin.jpg"' in sw and "75% sure" in sw and "One · 0:09.0" in sw
    assert "&lt;same moment&gt;" in sw and "<same moment>" not in sw and 'data-pacc="swap"' in sw and 'data-prej="swap"' in sw and "agent 4.5" in sw
    tr = o["trim"]
    assert 'class="ptrack"' in tr and "now 0.5 to 3 s (2.5 s in the film), proposed 0.5 to 2.25 s (1.8 s)" in tr and "left:5.00%;width:25.00%" in tr and "left:5.00%;width:17.50%" in tr
    assert "no preview" in o["noimg"] and "(that note was deleted)" in o["chap"] and "2.5 s → 1.4 s" in o["chap"] and "1 shot, 1.1 s shorter in all" in o["chap"]
    assert "A &lt;new&gt; script." in o["scr"] and "Old script." in o["scr"] and "No change to the cut" in o["adv"]
    p = o["page"]
    assert "Needs the agent (1)" in p and "more of Elin" in p and "To decide (6)" in p and "Nothing changes the cut until you accept" in p
    assert o["tab"] == [False, "6"]


def test_empty_page_explains_what_to_do_and_the_tab_hides(tmp_path):
    o = run_node(tmp_path, r"""
load([]); renderProposals(); out.html = els["#viewProp"].innerHTML; propTab(); out.hidden = els['.tab[data-tab="prop"]'].hidden;
PROP = propParse(DOC([P("p1", "other", {})], { run_id: "older_run" })); renderProposals(); out.other = els["#viewProp"].innerHTML;
""")
    assert "No proposals yet" in o["html"] and "movie-maker review proposals draft --project projects/demo" in o["html"] and o["hidden"] is True
    assert "These were made for older_run" in o["other"]


def test_a_proposal_already_in_effect_says_so(tmp_path):
    o = run_node(tmp_path, r"""
load([P("p1", "stars", { assets: { "b.mov": { stars: 4 } } })]);
D.assets["b.mov"] = { stars: 4, ts: { stars: "2026-10-01T00:00:00Z" } };
out.html = propCardHTML(PROP.list[0]);
""")
    assert "already the case" in o["html"]


# ----------------------------------------------------------------------------- the page is wired

def test_the_page_wires_the_tab_the_snapshot_and_the_folder_reload():
    s = PAGE.read_text(encoding="utf-8")
    assert 'data-tab="prop"' in s and '<section id="viewProp" hidden>' in s and 'id="nProp"' in s
    assert '$("#viewProp").hidden = t !== "prop"' in s and 'if (t === "prop") renderProposals()' in s
    assert "propInit();" in s and "propRefresh();" in s and 'readReviewFile(dirHandle, "proposals.json")' in s and "PROP = propParse(S.proposals)" in s
    assert 'if (ui.tab === "prop") renderProposals(); propTab();' in s, "undo and redo refresh the tab"
    assert "D.proposals = D.proposals || {}" in s and "T.proposals[k] = e" in s and "after.proposals[k]" in s
    # the proposals block sits outside the other tested blocks
    assert s.index("/* ---- end Proposals ---- */") < s.index("/* ---- Compare: pure helpers") and s.index("/* ---- end of the testable part ---- */") < s.index("/* ============================================================ proposals (Q6)")
