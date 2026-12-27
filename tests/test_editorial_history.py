"""R8: decision history is append-only (files in review/history, rows in edit.sqlite), and the page keeps the previous file."""
import json
import re
import shutil
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.editorial import build as B
from src.editorial import db
from src.editorial import decisions as D
from src.editorial import history as H
from src.editorial.ingest import ingest
from test_editorial_fixtures import fake_transcriber, make_project

T1, T2 = "2026-10-04T10:00:00+00:00", "2026-10-04T11:00:00+00:00"
NAME = re.compile(r"^decisions-\d{8}T\d{6}Z-[0-9a-f]{8}\.json$")
PAGE = Path(__file__).resolve().parents[1] / "src" / "editorial" / "app" / "index.html"


def doc(stars, ts):
    d = D.empty_doc("demo")
    d.update(run_id="demo", saved_at=ts, assets={"a.jpg": {"stars": stars, "ts": {"stars": ts}}})
    return json.dumps(d).encode()


@pytest.fixture
def project(tmp_path):
    paths = make_project(tmp_path)
    B.build_project(paths["project"], storyboard=paths["storyboard"], render=paths["render"], transcribe_fn=fake_transcriber(),
                    scan_manifest=tmp_path / "none.json", read_ratings=False, say=lambda m: None)
    (paths["project"] / "review").mkdir(exist_ok=True)
    return paths


def test_archive_file_is_exclusive_and_skips_the_same_sha(tmp_path):
    t0 = datetime(2026, 10, 7, 12, 0, 0, tzinfo=timezone.utc)
    p1 = H.archive_file(tmp_path, b"one", t0)
    assert p1.name == f"decisions-20261007T120000Z-{H.sha256_of(b'one')[:8]}.json" and p1.read_bytes() == b"one"
    assert H.archive_file(tmp_path, b"one", t0) is None                  # same sha as the newest entry
    p2 = H.archive_file(tmp_path, b"two", t0.replace(second=1))
    assert p2 is not None and p2 != p1
    p3 = H.archive_file(tmp_path, b"one", t0.replace(second=5))          # back to an old state: a new entry, the order is the record
    assert p3 is not None and [e.read_bytes() for e in H.entries(tmp_path)] == [b"one", b"two", b"one"]
    # an existing entry is never rewritten, even when a name collides
    t9 = t0.replace(second=9)
    stray = tmp_path / "history" / H.entry_name(H.sha256_of(b"three"), t9)
    stray.write_bytes(b"precious")
    assert H.archive_file(tmp_path, b"three", t9) is None and stray.read_bytes() == b"precious"


def test_ingest_keeps_every_distinct_file_in_both_places(project):
    proj = project["project"]
    jp = proj / "review" / "decisions.json"
    jp.write_bytes(doc(3, T1))
    rep = ingest(proj)
    assert len(rep.history) == 1 and "history: kept" in rep.summary()
    assert ingest(proj).history == []                                      # identical content: nothing new is kept
    jp.write_bytes(doc(5, T2))
    rep2 = ingest(proj)
    assert len(rep2.history) == 1
    files = sorted((proj / "review" / "history").iterdir())
    assert len(files) == 2 and all(NAME.match(f.name) for f in files)
    assert {f.read_bytes() for f in files} == {doc(3, T1), doc(5, T2)}
    conn = db.connect(db.db_path(proj))
    rows = conn.execute("SELECT sha256, prev_sha256, content, source FROM decisions_history ORDER BY id").fetchall()
    assert [r["content"].encode() for r in rows] == [doc(3, T1), doc(5, T2)]
    assert rows[0]["prev_sha256"] is None and rows[1]["prev_sha256"] == rows[0]["sha256"] == H.sha256_of(doc(3, T1))
    assert rows[0]["source"] == "ingest"


def test_ingesting_another_file_also_keeps_the_page_file_that_is_on_disk(project, tmp_path):
    proj = project["project"]
    (proj / "review" / "decisions.json").write_bytes(doc(2, T1))
    other = tmp_path / "other.json"
    other.write_bytes(doc(4, T2))
    ingest(proj, file=other)
    conn = db.connect(db.db_path(proj))
    assert [r["source"] for r in conn.execute("SELECT source FROM decisions_history ORDER BY id")] == ["ingest-current", "ingest"]
    assert {f.read_bytes() for f in (proj / "review" / "history").iterdir()} == {doc(2, T1), doc(4, T2)}


def test_dry_run_keeps_nothing(project):
    proj = project["project"]
    (proj / "review" / "decisions.json").write_bytes(doc(3, T1))
    ingest(proj, dry_run=True)
    assert not (proj / "review" / "history").exists()
    assert db.connect(db.db_path(proj)).execute("SELECT COUNT(*) FROM decisions_history").fetchone()[0] == 0


def test_history_table_is_append_only(tmp_path):
    conn = db.connect(tmp_path / "edit.sqlite")
    H.record_row(conn, b"{}", "ingest")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("UPDATE decisions_history SET content='x'")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("DELETE FROM decisions_history")
    assert conn.execute("SELECT COUNT(*) FROM decisions_history").fetchone()[0] == 1


def test_migration_four_is_additive_on_a_v3_database(tmp_path):
    p = tmp_path / "edit.sqlite"
    conn = db.connect(p, db.MIGRATIONS[:3])
    conn.execute("INSERT INTO runs(run_id, created_at, built_at) VALUES ('r1','t','t')")
    conn.close()
    conn = db.connect(p)
    assert db.current_version(conn) == 4 and conn.execute("SELECT run_id FROM runs").fetchone()[0] == "r1"
    assert conn.execute("SELECT COUNT(*) FROM decisions_history").fetchone()[0] == 0


def test_ingest_never_touches_older_copies_or_backups(project):
    rv = project["project"] / "review"
    (rv / "decisions_r1.json").write_text("{}")
    (rv / "backups").mkdir()
    (rv / "backups" / "story-old.yaml").write_text("x")
    (rv / "decisions.json").write_bytes(doc(3, T1))
    ingest(project["project"])
    assert (rv / "decisions_r1.json").read_text() == "{}" and (rv / "backups" / "story-old.yaml").read_text() == "x"


# ---- the page: it copies the file on disk into review/history before every overwrite

def test_page_keeps_the_previous_file_before_overwriting():
    s = PAGE.read_text(encoding="utf-8")
    save = s[s.index("async function save(manual)"):s.index("function mergeDoc(")]
    assert save.index("await keepPrevious(fh)") < save.index("createWritable()")      # the copy comes first


NODE_HARNESS = r"""
const crypto2 = require("crypto");
function mkDir(files) { return {
  files, async getFileHandle(n, o) { if (!(n in files)) { if (!(o && o.create)) throw new Error("NotFound"); files[n] = Buffer.alloc(0); }
    return { async getFile() { return { async arrayBuffer() { const b = files[n]; return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); } }; },
             async createWritable() { return { async write(b) { files[n] = Buffer.from(b); }, async close() {} }; } }; },
  async *keys() { for (const k of Object.keys(files)) yield k; } }; }
const hist = {};
globalThis.dirHandle = { async getDirectoryHandle() { return mkDir(hist); } };
globalThis.window = { crypto: crypto2.webcrypto };
globalThis.crypto = crypto2.webcrypto;
(async () => {
  const fh = (txt) => ({ async getFile() { return { async arrayBuffer() { const b = Buffer.from(txt); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); } }; } });
  await keepPrevious(fh(""));
  await keepPrevious(fh('{"a":1}')); await keepPrevious(fh('{"a":1}'));
  await keepPrevious(fh('{"a":2}'));
  const names = Object.keys(hist).sort();
  const sha = (t) => crypto2.createHash("sha256").update(t).digest("hex").slice(0, 8);
  console.log(JSON.stringify({ names, sha1: sha('{"a":1}'), sha2: sha('{"a":2}'), bodies: names.map(n => hist[n].toString()) }));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_page_history_code_behaves(tmp_path):
    s = PAGE.read_text(encoding="utf-8")
    block = s[s.index("/* ---- History: the file on disk"):s.index("async function save(manual)")]
    f = tmp_path / "t.js"
    f.write_text(block + NODE_HARNESS)
    out = subprocess.run(["node", str(f)], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    r = json.loads(out.stdout.strip().splitlines()[-1])
    assert len(r["names"]) == 2 and all(NAME.match(n) for n in r["names"])      # empty file kept nothing, the repeat kept nothing
    assert {n[-13:-5] for n in r["names"]} == {r["sha1"], r["sha2"]}            # same sha256 prefix as the Python side
    assert sorted(r["bodies"]) == ['{"a":1}', '{"a":2}']
