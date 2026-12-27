"""Q2: the review page's run-status panel. The page code between its markers runs under node with a fake folder handle,
so the state logic (active or idle polling, stalled run, error display, hidden without a file, hint without the
connection) is tested without a browser."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "src" / "editorial" / "app" / "index.html"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")

HARNESS = r"""
const NOW = Date.parse("2026-10-07T12:00:00+00:00");
const iso = (secAgo) => new Date(NOW - secAgo * 1000).toISOString();
const doc = (o) => Object.assign({ schema: 1, project: "p", run_id: "r1", command: "iterate", state: "running", step: "picture", step_index: 6, step_count: 11,
  started_at: iso(600), updated_at: iso(1), finished_at: null, stages: [], progress: { stage: "picture", done: 12, total: 30, unit: "shots", fraction: 0.4 },
  overall_fraction: 0.5, eta: { seconds: 125, finish_at: new Date(NOW + 125000).toISOString(), basis: "history", history_runs: 3 }, error: null, preview: null }, o || {});
function mkDir(tree) { return { async getFileHandle(n) { const v = tree[n]; if (v === undefined || typeof v === "object") throw new Error("NotFound");
    return { async getFile() { return { async text() { return v; } }; } }; },
  async getDirectoryHandle(n) { const v = tree[n]; if (!v || typeof v !== "object") throw new Error("NotFound"); return mkDir(v); } }; }
(async () => {
  const out = {};
  const active = statusView(doc(), NOW);
  out.active = { active: active.active, poll: statusPollMs(active), fraction: active.fraction, eta: active.etaText, step: active.stepText, prog: active.progText };
  const done = statusView(doc({ state: "done", finished_at: iso(0), progress: null, eta: { seconds: 0, finish_at: null, basis: "history" } }), NOW);
  out.done = { active: done.active, poll: statusPollMs(done), fraction: done.fraction, eta: done.etaText, html: statusHtml(done) };
  const stalled = statusView(doc({ updated_at: iso(300) }), NOW);
  out.stalled = { active: stalled.active, stalled: stalled.stalled, poll: statusPollMs(stalled), label: stalled.label };
  const failed = statusView(doc({ state: "failed", step: null, step_index: null, stages: [{ name: "audio", status: "failed" }], error: { message: "ValueError: <b>bad</b> & worse", stage: "audio", at: iso(5) } }), NOW);
  out.failed = { poll: statusPollMs(failed), error: failed.error, html: statusHtml(failed), stepText: failed.stepText };
  out.unknownEta = statusView(doc({ eta: { seconds: null, finish_at: null, basis: "unknown" } }), NOW).etaText;
  out.noProgress = statusView(doc({ progress: null, overall_fraction: 0.25 }), NOW).fraction;
  out.preview = statusHtml(statusView(doc({ preview: { path: "preview/family.mp4", label: "family" } }), NOW));
  out.hiddenNull = statusHtml(statusView(null, NOW));
  out.hiddenForeign = statusView({ schema: 2, state: "running" }, NOW);
  out.pollNoView = statusPollMs(null);
  out.missing = await loadStatus(mkDir({}));
  out.bad = await loadStatus(mkDir({ "status.json": "{not json" }));
  out.ok = (await loadStatus(mkDir({ "status.json": JSON.stringify(doc()) }))).doc.run_id;
  out.span = [fmtSpan(38), fmtSpan(252), fmtSpan(3900)];
  const f = await readReviewFile(mkDir({ preview: { "family.mp4": "VIDEO" } }), "preview/family.mp4");
  out.read = await f.text();
  try { await readReviewFile(mkDir({}), "../secret"); out.escape = "allowed"; } catch (e) { out.escape = "refused"; }
  console.log(JSON.stringify(out));
})();
"""


def run_panel(tmp_path):
    s = PAGE.read_text(encoding="utf-8")
    esc = re.search(r"^const esc = .*$", s, re.M).group(0)
    block = s[s.index("/* ---- Run status:"):s.index("/* ---- end of the testable part ---- */")]
    f = tmp_path / "panel.js"
    f.write_text(esc + "\n" + block + HARNESS)
    out = subprocess.run(["node", str(f)], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def r(tmp_path_factory):
    return run_panel(tmp_path_factory.mktemp("panel"))


def test_active_run_polls_every_two_seconds_and_shows_the_step_progress_and_eta(r):
    a = r["active"]
    assert a["active"] is True and a["poll"] == 2000
    assert a["fraction"] == 0.4                                   # the running stage's own progress, not the overall one
    assert a["step"] == "step 6 of 11: picture" and a["prog"] == "12 of 30 shots"
    assert a["eta"] == "ETA 2m 05s"


def test_stage_without_known_progress_shows_the_overall_fraction_and_unknown_eta_says_so(r):
    assert r["noProgress"] == 0.25
    assert r["unknownEta"] == "ETA unknown"


def test_idle_states_poll_every_thirty_seconds(r):
    assert r["done"]["active"] is False and r["done"]["poll"] == 30000 and r["pollNoView"] == 30000
    assert r["failed"]["poll"] == 30000
    assert r["done"]["fraction"] == 1 and r["done"]["eta"] == "Finished in 10m 00s"
    assert 'class="rs done"' in r["done"]["html"]


def test_a_run_that_stopped_updating_is_not_active_and_says_so(r):
    s = r["stalled"]
    assert s["active"] is False and s["stalled"] is True and s["poll"] == 30000
    assert s["label"].startswith("No update for 5m") and "may have stopped" in s["label"]


def test_last_error_is_shown_with_its_stage_and_escaped(r):
    f = r["failed"]
    assert f["error"] == {"message": "ValueError: <b>bad</b> & worse", "stage": "audio"}
    assert 'class="rs-err"' in f["html"] and "audio: ValueError: &lt;b&gt;bad&lt;/b&gt; &amp; worse" in f["html"]
    assert "<b>bad</b>" not in f["html"]
    assert f["stepText"] == "audio"                                  # no running step: the failed one is named


def test_the_panel_is_hidden_without_a_status_file(r):
    assert r["missing"] == {"missing": True}
    assert r["hiddenNull"] == "" and r["hiddenForeign"] is None      # no file, or a file that is not ours
    assert r["bad"] == {"bad": True}


def test_preview_button_carries_the_relative_path(r):
    assert 'data-preview="preview/family.mp4"' in r["preview"] and "Preview: family" in r["preview"]


def test_status_file_is_read_through_the_folder_handle_and_paths_stay_inside_it(r):
    assert r["ok"] == "r1" and r["read"] == "VIDEO"
    assert r["escape"] == "refused"
    assert r["span"] == ["38s", "4m 12s", "1h 05m"]


def test_the_page_wires_polling_focus_and_the_connect_hint():
    s = PAGE.read_text(encoding="utf-8")
    assert 'id="runStatus"' in s and "STATUS_HINT" in s and "Connect the review folder" in s
    assert 'window.addEventListener("focus"' in s and "pollStatus" in s
    assert "STATUS_ACTIVE_MS = 2000" in s and "STATUS_IDLE_MS = 30000" in s
    tail = s[s.index("async function pollStatus()"):s.index("async function showPreview")]
    assert "!dirHandle || !canWrite" in tail and "hint = true" in tail      # read-only page: the hint, no polling of a folder it cannot read
