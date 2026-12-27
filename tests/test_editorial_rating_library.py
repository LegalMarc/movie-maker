"""The Library as a picker: one star scale (1 never use, 5 always use), the agent's rating shown as outlined stars,
the large viewer's walk and keys, the motion tags (slow motion, time-lapse) and how they are detected.

The page code from `/* decisions access */` to `/* ---- end rating helpers */` (the decision records, the rating helpers, `applyRating`) runs under node."""

import json
import re
import shutil
import subprocess

import pytest

from src.editorial import db as DB
from src.editorial import library as LB
from src.editorial.export import APP_FILE, build_library
from src.editorial.overrides import load_overrides

HAS_NODE = shutil.which("node") is not None
needs_node = pytest.mark.skipif(not HAS_NODE, reason="node not installed")

PRELUDE = r"""
let D = { assets: {} }, touches = 0; const nowIso = () => "2026-10-09T10:00:00.000Z", touch = () => { touches++; };
const shotByAsset = new Map([["shot.jpg", { id: "clip_shot.jpg" }], ["moved.jpg", { id: "clip_moved.jpg" }]]);
const calls = []; const rerenderRow = id => calls.push("row:" + id), renderStrip = () => calls.push("strip"), renderHeader = () => calls.push("header"), libRefresh = id => calls.push("card:" + id);
"""


def _page():
    return APP_FILE.read_text(encoding="utf-8")


def _block():
    s = _page()
    esc = re.search(r"^const esc = .*$", s, re.M).group(0)
    lib_rate = re.search(r"^function libRate\(.*$", s, re.M).group(0)
    hooks = re.search(r"^const RATING_HOOKS = .*$", s, re.M).group(0)
    return esc + "\n" + PRELUDE + s[s.index("/* decisions access */"):s.index("/* ---- end rating helpers */")] + "\n" + hooks + "\n" + lib_rate + "\n"


def _node(tmp_path, body):
    f = tmp_path / "rating.js"
    f.write_text(_block() + "\n" + body)
    run = subprocess.run(["node", str(f)], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------------ stars

@needs_node
def test_a_decision_made_before_the_stars_carried_the_flags_still_reads_as_one_or_five_stars(tmp_path):
    r = _node(tmp_path, r"""
console.log(JSON.stringify({ never: humanStars({ never: true }), must: humanStars({ must: true, stars: 3 }), both: humanStars({ must: true, never: true }),
  plain: humanStars({ stars: 4 }), none: humanStars(null), cleared: humanStars({ stars: null, must: false, never: false }), bad: humanStars({ stars: 9 }) }));
""")
    assert r == {"never": 1, "must": 5, "both": 1, "plain": 4, "none": None, "cleared": None, "bad": None}, "never wins when both are set, as in the planner"


@needs_node
def test_every_rating_writes_stars_must_and_never_together(tmp_path):
    r = _node(tmp_path, r"""
console.log(JSON.stringify({ one: ratingChange({}, 1), five: ratingChange(undefined, 5), three: ratingChange({}, 3), two: ratingChange({ must: true, stars: 5 }, 2),
  fromNever: ratingChange({ never: true, stars: 1 }, 5), fromNeverTo4: ratingChange({ never: true }, 4), zero: ratingChange({ stars: 3 }, 0), zeroFlag: ratingChange({ must: true, stars: 5 }, 0) }));
""")
    assert r["one"] == {"stars": 1, "must": False, "never": True}
    assert r["five"] == {"stars": 5, "must": True, "never": False}
    assert r["three"] == {"stars": 3, "must": False, "never": False}, "an ordinary rating writes both flags false"
    assert r["two"] == {"stars": 2, "must": False, "never": False}
    assert r["fromNever"] == {"stars": 5, "must": True, "never": False}, "never and must are never both set"
    assert r["fromNeverTo4"] == {"stars": 4, "must": False, "never": False}
    assert r["zero"] == {"stars": None, "must": False, "never": False} and r["zeroFlag"] == {"stars": None, "must": False, "never": False}


@needs_node
def test_the_same_star_again_clears_it_and_the_number_keys_set_without_toggling(tmp_path):
    r = _node(tmp_path, r"""
const clear = { stars: null, must: false, never: false };
console.log(JSON.stringify({ oneAgain: ratingChange({ stars: 1, never: true }, 1), legacyNever: ratingChange({ never: true }, 1), fiveAgain: ratingChange({ stars: 5, must: true }, 5),
  legacyMust: ratingChange({ must: true, stars: 3 }, 5), keyNoToggle: ratingChange({ stars: 3 }, 3, false), threeAgain: ratingChange({ stars: 3 }, 3),
  ratingOnlyFive: ratingChange({ stars: 5 }, 5), keyOnRatingOnlyFive: ratingChange({ stars: 5 }, 5, false), clear }));
""")
    clear = r["clear"]
    assert r["oneAgain"] == clear and r["legacyNever"] == clear and r["fiveAgain"] == clear and r["legacyMust"] == clear and r["threeAgain"] == clear
    assert r["keyNoToggle"] == {"stars": 3, "must": False, "never": False}, "the number keys set, they do not toggle"
    assert r["ratingOnlyFive"] == clear, "a click on the star you have clears it"
    assert r["keyOnRatingOnlyFive"] == {"stars": 5, "must": True, "never": False}, "pressing 5 makes a stored rating of 5 into always use"


@needs_node
def test_the_agents_rating_shows_as_outlined_stars_until_you_rate_and_never_implies_a_flag(tmp_path):
    r = _node(tmp_path, r"""
const cls = h => (h.match(/<button[^>]*class="([^"]*)"/g) || []).map(b => b.match(/class="([^"]*)"/)[1]);
const agent = starsMarkup({ rec: undefined, agent: 3.6, attr: "data-lstar" });
const mine = starsMarkup({ rec: { stars: 2 }, agent: 3.6, attr: "data-lstar" });
const nobody = starsMarkup({ rec: null, agent: null, attr: "data-lstar" });
const five = starsMarkup({ rec: {}, agent: 5, attr: "data-lstar" });
console.log(JSON.stringify({ agent: cls(agent), mine: cls(mine), nobody: cls(nobody), five: cls(five), agentTitle: agent.match(/title="([^"]*)"/)[1], mineTitle: mine.match(/title="([^"]*)"/)[1],
  hasAttr: /data-lstar="5"/.test(agent), agentWrites: JSON.stringify(D.assets), touches }));
""")
    assert r["agent"] == ["ag", "ag", "ag", "ag", ""], "3.6 rounds to 4 outlined stars"
    assert r["mine"] == ["on", "on", "", "", ""], "your rating replaces the agent's display"
    assert r["nobody"] == ["", "", "", "", ""]
    assert r["five"] == ["ag"] * 5, "an agent 5 is outlined, not the green always-use"
    assert r["agentTitle"].replace("&#39;", "'").startswith("Agent's rating: 4 stars (3.6)")
    assert "1 star: never use. 5 stars: always use. 2 to 4: how much you like it. Click the same star again to clear." in r["agentTitle"]
    assert "Agent" not in r["mineTitle"] and r["hasAttr"]
    assert r["agentWrites"] == "{}" and r["touches"] == 0, "showing the agent's rating writes no decision"


@needs_node
def test_the_stars_show_the_human_rating_of_the_decision_record_the_card_and_the_row_pass(tmp_path):
    """starsMarkup reads the record itself, so the grid card, the viewer and the Shots row (all three pass `rec: D.assets[...]`) agree for every stored shape."""
    r = _node(tmp_path, r"""
const cls = rec => (starsMarkup({ rec, agent: 4.4, attr: "a" }).match(/<button[^>]*class="([^"]*)"/g) || []).map(b => b.match(/class="([^"]*)"/)[1]).join("|");
console.log(JSON.stringify({ never: cls({ never: true }), must: cls({ must: true, stars: 2 }), three: cls({ stars: 3 }), flagOne: cls({ stars: 1, never: true }), flagFive: cls({ stars: 5, must: true }),
  ratingOnlyOne: cls({ stars: 1 }), ratingOnlyFive: cls({ stars: 5 }), cleared: cls({ stars: null, must: false, never: false }) }));
""")
    assert r["never"] == "on lo||||" and r["flagOne"] == "on lo||||", "an old never decision is one red star"
    assert r["must"] == "|".join(["on hi"] * 5) and r["flagFive"] == r["must"], "an old must decision is five green stars"
    assert r["three"] == "on|on|on||"
    assert r["cleared"] == "ag|ag|ag|ag|", "clear yours and the agent's outlined stars come back"
    assert r["ratingOnlyOne"] == "on||||" and r["ratingOnlyFive"] == "|".join(["on"] * 5), "a stored rating of 1 or 5 with no flag is plain filled stars"
    s = _page()
    assert s.count("starsMarkup({ rec: D.assets[") == 3, "the Shots row, the library card and the viewer all pass the decision record"


@needs_node
def test_a_rating_only_one_or_five_says_so_on_hover(tmp_path):
    r = _node(tmp_path, r"""
const t = h => h.match(/title="([^"]*)"/)[1];
console.log(JSON.stringify({ card5: t(starsMarkup({ rec: { stars: 5 }, attr: "a", card: true })), card1: t(starsMarkup({ rec: { stars: 1 }, attr: "a", card: true })), cardFlagged: t(starsMarkup({ rec: { stars: 5, must: true }, attr: "a", card: true })),
  only5: t(starsMarkup({ rec: { stars: 5 }, attr: "a" })), flagged5: t(starsMarkup({ rec: { stars: 5, must: true }, attr: "a" })), three: t(starsMarkup({ rec: { stars: 3 }, attr: "a" })) }));
""")
    assert r["only5"] == "A rating only. Press 1 or 5 to make it never or always use."
    assert r["card5"] == "A rating only. Click it twice, or press 5 in the viewer, to make it always use.", "a Library card has no number keys: click twice, or press in the viewer"
    assert r["card1"] == "A rating only. Click it twice, or press 1 in the viewer, to make it never use."
    assert r["cardFlagged"].startswith("1 star: never use."), "a flagged 5 is the usual hover"
    assert r["flagged5"].startswith("1 star: never use. 5 stars: always use.") and r["three"] == r["flagged5"]


@needs_node
def test_one_and_five_stars_are_coloured_for_never_and_always(tmp_path):
    r = _node(tmp_path, r"""
const cls = h => (h.match(/class="([^"]*)" role="radio"/g) || []).map(b => b.match(/class="([^"]*)"/)[1]);
console.log(JSON.stringify({ one: cls(starsMarkup({ rec: { never: true, stars: 1 }, attr: "a" })), five: cls(starsMarkup({ rec: { must: true, stars: 5 }, attr: "a" })) }));
""")
    assert r["one"] == ["on lo", "", "", "", ""]
    assert r["five"] == ["on hi"] * 5


@needs_node
def test_the_pages_own_applyrating_writes_what_ingest_and_the_planner_read(tmp_path):
    """Run the page's real applyRating, save the result as decisions.json, and read it back with the planner's loader."""
    r = _node(tmp_path, r"""
applyRating("always.jpg", 5); applyRating("never.jpg", 1); applyRating("liked.jpg", 4, false); applyRating("flip.jpg", 5); applyRating("flip.jpg", 1); applyRating("gone.jpg", 1); applyRating("gone.jpg", 1);
const ts = Object.fromEntries(Object.entries(D.assets).map(([k, v]) => [k, Object.keys(v.ts).sort()]));
console.log(JSON.stringify({ D: D.assets, ts, touches }));
""")
    assert all(v == ["must", "never", "stars"] for v in r["ts"].values()), "all three fields are stamped, so the newest value of each wins in a merge"
    ts = "2026-10-09T10:00:00+00:00"
    doc = {"schema": "movie-maker.review-decisions", "version": 1, "saved_at": ts, "comments": [], "lexicon": {},
           "assets": {a: {k: v for k, v in rec.items() if k != "ts"} | {"ts": {k: ts for k in ("stars", "must", "never")}} for a, rec in r["D"].items()}}
    root = tmp_path / "proj"
    (root / "review").mkdir(parents=True)
    (root / "review" / "decisions.json").write_text(json.dumps(doc))
    ov = load_overrides(root)
    assert ov.must("always.jpg") and not ov.never("always.jpg") and ov.rating("always.jpg") == 5
    assert ov.never("never.jpg") and not ov.must("never.jpg") and ov.rating("never.jpg") == 1
    assert not ov.must("liked.jpg") and not ov.never("liked.jpg") and ov.rating("liked.jpg") == 4, "2 to 4 stay an ordinary rating"
    assert ov.never("flip.jpg") and not ov.must("flip.jpg"), "5 then 1 leaves only never"
    assert not ov.never("gone.jpg") and ov.rating("gone.jpg") is None, "clearing 1 star clears the flag"


# ------------------------------------------------------------------ rating from the library redraws every place and keeps chapter moves

@needs_node
def test_libRate_redraws_the_shots_row_the_strip_the_header_and_the_card(tmp_path):
    r = _node(tmp_path, r"""
libRate("shot.jpg", 5, true); const a = calls.splice(0);
libRate("free.jpg", 3, true); const b = calls.splice(0);
libRate("moved.jpg", 1, false); const c = calls.splice(0);
console.log(JSON.stringify({ a, b, c, rec: D.assets["shot.jpg"].must }));
""")
    assert r["a"] == ["row:clip_shot.jpg", "strip", "header", "card:shot.jpg"], "the asset's shot row is drawn again, so the Shots tab shows the new stars"
    assert r["b"] == ["strip", "header", "card:free.jpg"], "an asset that is not a shot has no row to draw"
    assert r["c"][0] == "row:clip_moved.jpg" and r["rec"] is True


@needs_node
def test_a_rating_never_drops_a_chapter_move_of_a_shot_but_forgets_the_chapter_it_named_itself(tmp_path):
    r = _node(tmp_path, r"""
D.assets["moved.jpg"] = { must: true, stars: 5, group: "ch2", ts: {} };      // a shot dragged to chapter 2 on the Shots tab
D.assets["pick.jpg"] = { must: true, stars: 5, group: "ch1", ts: {} };       // a library asset whose always-use named chapter 1
D.assets["plain.jpg"] = { stars: 3, group: "ch3", ts: {} };
libRate("moved.jpg", 3, true); libRate("pick.jpg", 3, true); libRate("plain.jpg", 1, true);
const keep = { moved: D.assets["moved.jpg"].group, pick: D.assets["pick.jpg"].group, plain: D.assets["plain.jpg"].group };
D.assets["pick.jpg"].group = "ch1"; applyRating("pick.jpg", 5, false, { forgetGroup: true });   // choosing always use again with a chapter named
console.log(JSON.stringify({ keep, stillChosen: D.assets["pick.jpg"].group }));
""")
    assert r["keep"]["moved"] == "ch2", "a shot's chapter move survives any rating"
    assert r["keep"]["pick"] is None, "leaving 5 stars forgets the chapter that always-use named, for an asset that is not a shot"
    assert r["keep"]["plain"] is None, "a library asset's chapter only ever comes from the always-use choice"
    assert r["stillChosen"] == "ch1", "staying at 5 stars keeps the chapter"


# ------------------------------------------------------------------ the viewer's keys, walk and grid

@needs_node
def test_the_viewer_keys_use_the_rating_and_step_keys_and_block_every_other_key(tmp_path):
    r = _node(tmp_path, r"""
const k = (key, o = {}, typing = false, ctx) => viewerKeyAction(Object.assign({ key }, o), typing, ctx);
console.log(JSON.stringify({ slash: k("/"), p: k("p"), f: k("f"), j: k("j"), question: k("?"), esc: k("Escape"), escTyping: k("Escape", {}, true),
  left: k("ArrowLeft"), right: k("ArrowRight"), five: k("5"), zero: k("0"), m: k("m"), M: k("M"), x: k("x"), n: k("n"), space: k(" "),
  save: k("s", { metaKey: true }), saveCtrl: k("s", { ctrlKey: true }), undo: k("z", { metaKey: true }), altUp: k("ArrowUp", { altKey: true }),
  tab: k("Tab"), shiftTab: k("Tab", { shiftKey: true }), typingA: k("ArrowLeft", {}, true), typingP: k("p", {}, true),
  clipStar: k(" ", {}, false, { clip: true, focus: "star" }), clipNav: k(" ", {}, false, { clip: true, focus: "nav" }), clipOther: k(" ", {}, false, { clip: true, focus: "other" }),
  photoStar: k(" ", {}, false, { clip: false, focus: "star" }), photoNav: k(" ", {}, false, { clip: false, focus: "nav" }), photoOther: k(" ", {}, false, { clip: false, focus: "other" }) }));
""")
    assert r["slash"] == r["p"] == r["f"] == r["j"] == r["question"] == {"a": "block"}, "the page's own keys do nothing behind the viewer"
    assert r["esc"] == r["escTyping"] == {"a": "close"}
    assert r["left"] == {"a": "step", "dir": -1} and r["right"] == {"a": "step", "dir": 1}
    assert r["five"] == {"a": "rate", "n": 5} and r["zero"] == {"a": "rate", "n": 0} and r["m"] == r["M"] == {"a": "rate", "n": 5} and r["x"] == r["n"] == {"a": "rate", "n": 1}
    assert r["clipStar"] == r["clipOther"] == {"a": "space"}, "on a clip Space plays and pauses, even with a star focused"
    assert r["clipNav"] == {"a": "pass"}, "close, previous and next take Space as a click"
    assert r["photoStar"] == r["photoNav"] == {"a": "pass"} and r["photoOther"] == {"a": "block"}, "on a photo a focused star takes Space as a click"
    assert r["save"] == r["saveCtrl"] == r["undo"] == r["altUp"] == {"a": "pass"}, "Cmd or Ctrl with S or Z still reach the page"
    assert r["tab"] == {"a": "tab", "back": False} and r["shiftTab"] == {"a": "tab", "back": True}
    assert r["typingA"] == r["typingP"] == {"a": "pass"}, "typing in the chapter select is left alone"


@needs_node
def test_a_click_beside_the_drawn_picture_closes_and_a_click_on_it_or_on_the_control_bar_does_not(tmp_path):
    r = _node(tmp_path, r"""
// a 1000 x 600 stage holding a 4:3 picture (800 x 600 drawn, 100 px bars left and right) and a 16:9 clip (1000 x 562.5 drawn, 18.75 px bars above and below)
const out = (px, py, nw, nh, clip) => clickOutsideDrawn(px, py, 1000, 600, nw, nh, clip);
console.log(JSON.stringify({ rect: drawnRect(1000, 600, 4000, 3000), unknown: drawnRect(1000, 600, 0, 0),
  photoBar: out(50, 300, 4000, 3000, false), photoIn: out(500, 300, 4000, 3000, false), photoEdge: out(101, 10, 4000, 3000, false), photoRight: out(950, 300, 4000, 3000, false),
  clipTopBar: out(500, 5, 1920, 1080, true), clipIn: out(500, 300, 1920, 1080, true), clipControls: out(500, 590, 1920, 1080, true), clipControlsBelowDrawn: out(500, 585, 1920, 1080, true),
  smallPhoto: out(500, 20, 400, 300, false), bar: [onClipBar(543, 600), onClipBar(544, 600), onClipBar(545, 600), onClipBar(10, 600)] }));
""")
    assert r["rect"] == {"x": 100, "y": 0, "w": 800, "h": 600}
    assert r["unknown"] == {"x": 0, "y": 0, "w": 1000, "h": 600}
    assert r["photoBar"] is True and r["photoRight"] is True and r["photoIn"] is False and r["photoEdge"] is False
    assert r["clipTopBar"] is True and r["clipIn"] is False, "the black bars of a clip close it, the drawn clip does not"
    assert r["clipControls"] is False and r["clipControlsBelowDrawn"] is False, "the control bar's own clicks never close it"
    assert r["smallPhoto"] is False, "a small photo is scaled up to fill, so the point is on it"
    assert r["bar"] == [False, False, True, False], "the bottom 56 px of a clip belong to its controls"


@needs_node
def test_tab_stays_inside_the_dialog(tmp_path):
    r = _node(tmp_path, r"""
console.log(JSON.stringify({ fwd: [0, 1, 2].map(i => trapIndex(3, i, false)), back: [0, 1, 2].map(i => trapIndex(3, i, true)), outside: [trapIndex(3, -1, false), trapIndex(3, -1, true)], none: trapIndex(0, -1, false) }));
""")
    assert r == {"fwd": [1, 2, 0], "back": [2, 0, 1], "outside": [0, 2], "none": -1}


def test_the_page_closes_the_viewer_on_a_tab_change_and_pauses_the_film_when_it_opens():
    s = _page()
    assert re.search(r"function showTab\(t\) \{\n  if \(LV\.open\) closeViewer\(", s), "showTab closes the viewer first"
    assert re.search(r"function openViewer\(id\) \{[^}]*filmPause\(\)", s), "the film stops when the viewer opens"
    assert 'aria-modal="true"' in s and "trapIndex(" in s
    assert re.search(r'<span class="lv-count" data-lvcount aria-live="polite">', s) and 'data-lvinfo aria-live' not in s, "only the small status line is a live region"
    assert "onClipBar(e.touches[0].clientY - r.top, r.height)" in s and '!e.target.closest("video")' not in s, "a swipe works on a clip, except from its control bar"


@needs_node
def test_the_viewer_steps_through_exactly_the_rows_shown_and_skips_files_that_are_not_media(tmp_path):
    r = _node(tmp_path, r"""
const lib = [{ id: "a", status: "in_cut" }, { id: "b", status: "unused" }, { id: "c", status: "sidecar", other: true }, { id: "d", status: "moment" }, { id: "e", status: "in_cut" }, { id: "f", status: "junk" }];
const shown = lib.filter(notInCut), ids = viewableIds(shown);
console.log(JSON.stringify({ shown: shown.map(x => x.id), ids, next: neighbourId(ids, "b", 1), prev: neighbourId(ids, "d", -1), start: neighbourId(ids, "b", -1), end: neighbourId(ids, "f", 1),
  all: viewableIds(lib), stale: neighbourId(ids, "zzz", 1), staleBack: neighbourId(ids, "zzz", -1), empty: neighbourId([], "x", 1) }));
""")
    assert r["shown"] == ["b", "d", "f"]
    assert r["ids"] == ["b", "d", "f"], "files that are not media are skipped"
    assert r["next"] == "d" and r["prev"] == "b" and r["start"] is None and r["end"] is None
    assert r["all"] == ["a", "b", "d", "e", "f"]
    assert r["stale"] == "b" and r["staleBack"] == "f" and r["empty"] is None


@needs_node
def test_the_not_in_this_cut_filter_keeps_only_usable_assets_the_cut_does_not_hold(tmp_path):
    r = _node(tmp_path, r"""
const st = ["in_cut", "unused", "moment", "out_of_focus", "near_duplicate", "junk", "excluded", "never", "sidecar", "companion", "unsupported"];
console.log(JSON.stringify(st.filter(s => notInCut({ status: s }))));
""")
    assert r == ["unused", "moment", "out_of_focus", "near_duplicate", "junk", "excluded", "never"]


@needs_node
def test_the_your_stars_sort_puts_your_rating_first_then_the_agents_then_time(tmp_path):
    r = _node(tmp_path, r"""
const recs = { never: { never: true }, must: { must: true }, four: { stars: 4 }, four2: { stars: 4 } };
const rows = [{ id: "plain", agent_stars: 5, captured: "1" }, { id: "never", agent_stars: 5, captured: "2" }, { id: "four", agent_stars: 2, captured: "3" }, { id: "four2", agent_stars: 3, captured: "4" },
  { id: "must", agent_stars: 1, captured: "5" }, { id: "plain2", agent_stars: 5, captured: "0" }];
console.log(JSON.stringify(rows.sort((a, b) => cmpYourStars(a, b, recs)).map(x => x.id)));
""")
    assert r == ["must", "four2", "four", "never", "plain2", "plain"], "unrated assets come last, the agent's rating breaks ties"
    s = _page()
    assert 'value="mine">Your stars, highest first' in s and 'libUI.sort === "mine"' in s


@needs_node
def test_the_grid_is_responsive_with_pictures_about_double_the_old_150_px(tmp_path):
    r = _node(tmp_path, r"""
console.log(JSON.stringify({ phone: libGrid(335, 12, 300, 206), narrow: libGrid(620, 12, 300, 206), desktop: libGrid(1560, 12, 300, 206), zero: libGrid(0, 12, 300, 206) }));
""")
    assert r["phone"]["cols"] == 1 and r["phone"]["cardW"] == 335, "one full-width card at phone width, so no sideways scroll"
    assert r["phone"]["thumbH"] == 188
    assert r["narrow"]["cols"] == 2
    assert r["desktop"]["cols"] == 5 and r["desktop"]["cardW"] > 300
    assert r["desktop"]["thumbH"] >= 2 * 84 - 5, "the old picture was 150 by 84"
    assert r["zero"]["cols"] == 1


@needs_node
def test_motion_tags_say_slow_motion_or_time_lapse_and_nothing_else(tmp_path):
    r = _node(tmp_path, r"""
console.log(JSON.stringify({ slow: motionTag("slowmo"), tl: motionTag("timelapse"), badge: motionTag("slowmo", "badge motion"), none: motionTag(null), other: motionTag("x") }));
""")
    assert ">Slow motion<" in r["slow"] and ">Time-lapse<" in r["tl"] and r["badge"].startswith('<span class="badge motion"')
    assert r["none"] == "" and r["other"] == ""


def test_the_page_has_no_must_or_never_buttons_left_and_the_picker_is_keyboard_reachable():
    s = _page()
    assert 'data-lact' not in s and 'class="tog must"' not in s and 'class="tog never"' not in s
    assert "data-lview" in s and 'id="libViewer"' in s and 'data-lflag="notcut"' in s
    assert 'type="button" data-lview aria-label="View ${esc(x.id)} large"' in s, "the picture that opens the viewer is a real button"
    assert "button.lthumb{cursor:zoom-in}" in s and ".ratehint" not in s
    m = re.search(r"function libMotionTag\(.*", s).group(0)
    assert "time_lapse" not in m, "the Time-lapse tag is shown whether or not the planner agrees"
    assert "your rating ${st.v} star${st.v === 1" in s, "the Compare tab says '1 star', not '1 stars'"


# ------------------------------------------------------------------ motion detection

APPLE_TL = {"fps": 30.0, "has_audio": False, "streams": 1, "apple": True, "playback_intent": False}
APPLE_NORMAL = {"fps": 30.0, "has_audio": True, "streams": 9, "apple": True, "playback_intent": True}


def test_classify_motion_slow_motion_is_a_capture_at_100_fps_or_more():
    assert LB.classify_motion({**APPLE_NORMAL, "fps": 120.0}) == "slowmo"
    assert LB.classify_motion({**APPLE_NORMAL, "fps": 240.0}) == "slowmo"
    assert LB.classify_motion({**APPLE_NORMAL, "fps": 60.0}) is None
    assert LB.classify_motion({**APPLE_NORMAL, "fps": 29.97}) is None


def test_classify_motion_time_lapse_is_the_iphone_signature_and_needs_every_part_of_it():
    assert LB.classify_motion(APPLE_TL) == "timelapse"
    assert LB.classify_motion(APPLE_NORMAL) is None
    for part, value in (("apple", False), ("has_audio", True), ("streams", 2), ("playback_intent", True)):
        assert LB.classify_motion({**APPLE_TL, part: value}) is None, f"without {part}"
    assert LB.classify_motion(None) is None


def test_time_lapse_needs_the_signature_that_the_four_sample_time_lapses_share_not_just_a_missing_audio_track():
    """The shape measured on the sample clips (no sound, one stream, no playback-intent tag) against the three shapes of the normal iPhone clips
    (nine, five and four streams, all with sound and the tag). Plain dicts: this reads no media."""
    assert LB.classify_motion({"fps": 30.0, "has_audio": False, "streams": 1, "apple": True, "playback_intent": False}) == "timelapse"
    for streams in (9, 5, 4):
        assert LB.classify_motion({"fps": 30.0, "has_audio": True, "streams": streams, "apple": True, "playback_intent": True}) is None
    assert LB.classify_motion({"fps": 30.0, "has_audio": False, "streams": 4, "apple": True, "playback_intent": True}) is None, "a muted clip that keeps its tracks is not one"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_probe_reads_the_container_facts_from_a_real_file(tmp_path):
    f = tmp_path / "tl.mov"
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=d=1:s=64x64:r=30", "-an", "-c:v", "libx264", "-movflags", "use_metadata_tags",
                        "-metadata", "com.apple.quicktime.make=Apple", str(f)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    facts = LB.probe_motion_facts(str(f))
    assert facts["fps"] == 30.0 and facts["has_audio"] is False and facts["streams"] == 1 and facts["playback_intent"] is False
    assert facts["apple"] is True and LB.classify_motion(facts) == "timelapse"
    g = tmp_path / "normal.mov"
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=d=1:s=64x64:r=30", "-f", "lavfi", "-i", "sine=d=1", "-c:v", "libx264", "-c:a", "aac",
                        "-movflags", "use_metadata_tags", "-metadata", "com.apple.quicktime.make=Apple", str(g)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert LB.classify_motion(LB.probe_motion_facts(str(g))) is None, "a clip with sound is not a time-lapse"
    assert LB.probe_motion_facts(str(tmp_path / "missing.mov")) is None


def test_motion_tags_cache_the_probed_facts_and_decide_on_every_read(tmp_path, monkeypatch):
    a, b, c = tmp_path / "a.mov", tmp_path / "b.mov", tmp_path / "c.mov"
    for p in (a, b, c):
        p.write_bytes(b"x" * 10)
    calls = []
    facts = {str(a): {**APPLE_TL, "v": 1}, str(b): {**APPLE_NORMAL, "fps": 120.0, "v": 1}, str(c): {**APPLE_NORMAL, "v": 1}}

    def fake(path):
        calls.append(path)
        return facts[path]
    monkeypatch.setattr(LB, "probe_motion_facts", fake)
    monkeypatch.setattr(LB, "_planner_time_lapse", lambda p: False)
    cache = tmp_path / "cache" / "motion.json"
    vids = {"a": str(a), "b": str(b), "c": str(c), "gone": str(tmp_path / "gone.mov")}
    assert LB.motion_tags(vids, cache_file=cache) == {"a": "timelapse", "b": "slowmo", "c": None}
    assert len(calls) == 3 and cache.exists()
    assert LB.motion_tags(vids, cache_file=cache) == {"a": "timelapse", "b": "slowmo", "c": None}
    assert len(calls) == 3, "the second read probes nothing"
    a.write_bytes(b"changed!!")   # a new size is a new key
    LB.motion_tags(vids, cache_file=cache)
    assert len(calls) == 4


def test_the_motion_cache_drops_entries_of_files_that_are_gone_or_changed_and_is_written_whole(tmp_path, monkeypatch):
    keep, gone, changed = tmp_path / "keep.mov", tmp_path / "gone.mov", tmp_path / "changed.mov"
    for p in (keep, gone, changed):
        p.write_bytes(b"x" * 10)
    monkeypatch.setattr(LB, "probe_motion_facts", lambda path: {**APPLE_NORMAL, "v": 1})
    monkeypatch.setattr(LB, "_planner_time_lapse", lambda p: False)
    cache = tmp_path / "motion.json"
    LB.motion_tags({"k": str(keep), "g": str(gone), "c": str(changed)}, cache_file=cache)
    assert len(json.loads(cache.read_text())) == 3
    gone.unlink()
    changed.write_bytes(b"y" * 11)
    seen = []
    real_replace = LB.os.replace
    monkeypatch.setattr(LB.os, "replace", lambda a, b: (seen.append((a, b)), real_replace(a, b))[1])
    LB.motion_tags({"k": str(keep), "c": str(changed)}, cache_file=cache)
    keys = list(json.loads(cache.read_text()))
    assert sorted(k.rsplit("|", 2)[0] for k in keys) == sorted([str(keep), str(changed)]) and len(keys) == 2, "the gone file's and the old size's entries are dropped"
    assert seen and str(seen[-1][1]) == str(cache) and not list(tmp_path.glob("*.tmp")), "written to a temporary file, then moved into place"


def test_a_probe_that_failed_is_remembered_so_the_next_export_does_not_try_again(tmp_path, monkeypatch):
    p = tmp_path / "bad.mov"
    p.write_bytes(b"not a video")
    calls = []
    monkeypatch.setattr(LB, "probe_motion_facts", lambda path: calls.append(path))   # returns None, as a failed ffprobe does
    monkeypatch.setattr(LB, "_planner_time_lapse", lambda path: False)
    cache = tmp_path / "motion.json"
    assert LB.motion_tags({"bad": str(p)}, cache_file=cache) == {"bad": None} and len(calls) == 1
    assert LB.motion_tags({"bad": str(p)}, cache_file=cache) == {"bad": None} and len(calls) == 1, "not probed twice"
    p.write_bytes(b"a different file now")
    LB.motion_tags({"bad": str(p)}, cache_file=cache)
    assert len(calls) == 2, "but a changed file is"


def test_a_clip_the_planner_measured_as_a_time_lapse_is_tagged_too(tmp_path, monkeypatch):
    p = tmp_path / "x.mov"
    p.write_bytes(b"x")
    monkeypatch.setattr(LB, "probe_motion_facts", lambda path: {**APPLE_NORMAL, "v": 1})
    monkeypatch.setattr(LB, "_planner_time_lapse", lambda path: True)
    assert LB.motion_tags({"x": str(p)}, cache_file=tmp_path / "m.json") == {"x": "timelapse"}


def test_the_library_entry_carries_the_motion_tag_with_the_slow_motion_flag_as_the_fallback(tmp_path):
    conn = DB.connect(tmp_path / "edit.sqlite")
    now = DB.now_iso()
    for aid, mt, slow in (("tl.mov", "video", 0), ("sm.mov", "video", 1), ("n.mov", "video", 0), ("p.jpg", "photo", 0)):
        conn.execute("INSERT INTO assets(asset_id, path, media_type, slowmo, duration_sec, updated_at) VALUES (?,?,?,?,?,?)", (aid, "/m/" + aid, mt, slow, 3.0, now))
    rows = [{"asset_id": a, "status": "unused", "reason": "", "ref": None, "chapter": None} for a in ("tl.mov", "sm.mov", "n.mov", "p.jpg")]
    out = {x["id"]: x["motion"] for x in build_library(conn, "r", {}, rows, {}, None, {"tl.mov": "timelapse", "n.mov": None, "p.jpg": "slowmo"})}
    assert out == {"tl.mov": "timelapse", "sm.mov": "slowmo", "n.mov": None, "p.jpg": None}, "a photo never gets a tag"
