"""Q3: the review page's Preview buttons. The page code between its markers runs under node with a fake folder handle: the request
file the page writes, how a watcher's answer is read, what the page shows while it waits, and the player once it is done."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "src" / "editorial" / "app" / "index.html"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")

HARNESS = r"""
function mkDir(tree) {
  return {
    async getFileHandle(n, opt) {
      let v = tree[n];
      if (v === undefined && opt && opt.create) { tree[n] = ""; v = ""; }
      if (v === undefined || typeof v === "object") throw new Error("NotFound");
      return { async getFile() { return { async text() { return tree[n]; } }; },
               async createWritable() { let buf = ""; return { async write(x) { buf += x; }, async close() { tree[n] = buf; } }; } };
    },
    async getDirectoryHandle(n, opt) {
      let v = tree[n];
      if (v === undefined && opt && opt.create) { tree[n] = {}; v = tree[n]; }
      if (!v || typeof v !== "object") throw new Error("NotFound");
      return mkDir(v);
    },
  };
}
(async () => {
  const out = {};
  out.ids = [previewId("cluster_3"), previewId("cluster_3", 7)];
  out.chapterReq = previewRequest("cluster_3", null, null, "T0", 540);
  out.shotReq = previewRequest("cluster_3", 7, "IMG_1133.MOV", "T1");
  const tree = {};
  await writePreviewRequest(mkDir(tree), out.shotReq);
  out.written = { dirs: Object.keys(tree), files: Object.keys(tree.preview_requests), body: JSON.parse(tree.preview_requests["cluster_3_s7.json"]) };
  await writePreviewRequest(mkDir(tree), Object.assign({}, out.shotReq, { requested_at: "T2" }));    // asking again replaces the file
  out.rewritten = JSON.parse(tree.preview_requests["cluster_3_s7.json"]).requested_at;

  const req = { id: "cluster_3", requested_at: "T0" };
  const done = { id: "cluster_3", status: "done", requested_at: "T0", duration_sec: 33.5, seconds: 61, output: "media/previews/cluster_3.mp4",
    notes: ["chapter length changed", "<b>x</b>"], decisions: { file: "ab12cd34", saved_at: "2026-10-07T09:30:00+00:00", assets: 3, edits: 1 } };
  out.none = previewView(null, req, 500, "sample_trip");
  out.wait = previewView(null, req, 9000, "sample_trip");
  out.giveUp = previewView(null, req, 16 * 60 * 1000, "sample_trip");
  out.running = previewView({ status: "running", requested_at: "T0" }, req, 20000, "p");
  out.done = previewView(done, req, 70000, "p");
  out.error = previewView({ status: "error", requested_at: "T0", message: "no chapter 'x'" }, req, 3000, "p");
  out.stale = previewView(Object.assign({}, done, { requested_at: "OLD" }), req, 3000, "p");           // an answer to an earlier request of the same id
  out.staleLate = previewView(Object.assign({}, done, { requested_at: "OLD" }), req, 9000, "sample_trip");
  out.doneFlags = [previewDone(out.none), previewDone(out.running), previewDone(out.done), previewDone(out.error)];
  out.html = previewHtml(out.done, "cluster_3");
  out.waitHtml = previewHtml(out.wait, "cluster_3");
  out.decisions = [previewDecisionsText(null), previewDecisionsText({ file: null }), previewDecisionsText({ file: "ab12cd34", saved_at: "nonsense", edits: 0 })];

  const rtree = { media: { previews: { "cluster_3.json": JSON.stringify(done), "bad.json": "{nope" } } };
  out.read = (await readPreviewResult(mkDir(rtree), "cluster_3")).status;
  out.readMissing = await readPreviewResult(mkDir(rtree), "ghost");
  out.readBad = await readPreviewResult(mkDir(rtree), "bad");
  out.readNoDir = await readPreviewResult(mkDir({}), "cluster_3");
  console.log(JSON.stringify(out));
})();
"""


@pytest.fixture(scope="module")
def r(tmp_path_factory):
    s = PAGE.read_text(encoding="utf-8")
    esc = re.search(r"^const esc = .*$", s, re.M).group(0)
    block = s[s.index("/* ---- Preview requests:"):s.index("/* ---- end of the testable part ---- */")]
    f = tmp_path_factory.mktemp("pv") / "preview.js"
    f.write_text(esc + "\n" + block + HARNESS)
    res = subprocess.run(["node", str(f)], capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout.strip().splitlines()[-1])


def test_request_ids_and_documents_match_the_watcher_protocol(r):
    assert r["ids"] == ["cluster_3", "cluster_3_s7"]
    assert r["chapterReq"] == {"id": "cluster_3", "chapter": "cluster_3", "height": 540, "requested_at": "T0"}      # a chapter request has no shot or asset
    assert r["shotReq"] == {"id": "cluster_3_s7", "chapter": "cluster_3", "height": 540, "requested_at": "T1", "shot": 7, "asset": "IMG_1133.MOV"}


def test_the_request_is_written_to_preview_requests_through_the_folder_handle(r):
    w = r["written"]
    assert w["dirs"] == ["preview_requests"] and w["files"] == ["cluster_3_s7.json"]
    assert w["body"]["id"] == "cluster_3_s7" and w["body"]["shot"] == 7 and w["body"]["asset"] == "IMG_1133.MOV"
    assert r["rewritten"] == "T2"


def test_before_an_answer_the_page_waits_then_names_the_command_to_start(r):
    assert r["none"]["state"] == "wait" and "Waiting for the watcher" in r["none"]["text"]
    assert r["wait"]["state"] == "wait" and "movie-maker review watch --project projects/sample_trip" in r["wait"]["text"]
    assert r["giveUp"]["state"] == "error" and "15 minutes" in r["giveUp"]["text"]


def test_an_answer_counts_only_when_it_echoes_this_request(r):
    assert r["stale"]["state"] == "wait"                                       # the older answer of the same id is not this request's
    assert r["staleLate"]["state"] == "wait" and "review watch" in r["staleLate"]["text"]
    assert r["running"]["state"] == "running"
    assert r["done"]["state"] == "done" and r["done"]["text"] == "Ready: a 34s clip, made in 1m 01s" and r["done"]["output"] == "media/previews/cluster_3.mp4"
    assert r["error"] == {"state": "error", "text": "The preview failed: no chapter 'x'", "notes": []}
    assert r["doneFlags"] == [False, False, True, True]                         # polling stops on done and on error


def test_the_result_html_is_escaped_and_says_which_decisions_it_used(r):
    h = r["html"]
    assert "&lt;b&gt;x&lt;/b&gt;" in h and "<b>x</b>" not in h and "chapter length changed" in h
    assert 'data-pvclose="cluster_3"' in h and "data-pvvideo" in h
    assert "decisions.json ab12cd34, 1 text edit(s)" in h
    assert "data-pvclose" not in r["waitHtml"]
    assert r["decisions"][0] == "" and "edit database" in r["decisions"][1] and "saved earlier" in r["decisions"][2]


def test_results_are_read_from_media_previews_and_a_missing_or_bad_file_is_none(r):
    assert r["read"] == "done" and r["readMissing"] is None and r["readBad"] is None and r["readNoDir"] is None


def test_the_page_puts_a_button_on_every_chapter_and_every_shot_and_saves_before_it_asks():
    s = PAGE.read_text(encoding="utf-8")
    assert 'data-pvchap="${esc(c.id)}"' in s and 'c.kind === "chapter"' in s           # chapters only: not the cold open or the reprise
    assert 'data-pvshot="${esc(s.id)}"' in s and "Preview shot" in s
    assert "if (dirty) await save(false)" in s                                        # decisions.json is written first, so the preview reads what is on the page
    assert "writePreviewRequest(dirHandle, req)" in s and "paintPreviews();" in s     # a re-rendered row or chapter gets its player back
    assert "movie-maker review watch" in s
