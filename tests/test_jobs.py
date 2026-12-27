"""Central job scheduler (leases, exclusive slots, memory budget) and the run registry with safe stop."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from src.core import config, jobs as J
from src.core.jobs_cli import jobs_app

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("MOVIE_MAKER_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setenv("MOVIE_MAKER_RUNS_DIR", str(tmp_path / "runs"))
    for k in ("MOVIE_MAKER_MEM_BUDGET_GB", "MOVIE_MAKER_CPU_SLOTS", "MOVIE_MAKER_RUN_ID", "MOVIE_MAKER_NO_SETPGID"):
        monkeypatch.delenv(k, raising=False)
    J._EXCL_HELD.clear()
    yield tmp_path
    J._EXCL_HELD.clear()


def spawn(code: str, **env) -> subprocess.Popen:
    """A python child in this repo's environment; its stdout is read line by line."""
    e = {**os.environ, "PYTHONPATH": str(ROOT), **env}
    return subprocess.Popen([sys.executable, "-u", "-c", code], cwd=str(ROOT), env=e, stdout=subprocess.PIPE, text=True)


def reap(*procs: subprocess.Popen) -> None:
    for p in procs:
        if p.poll() is None:
            p.kill()
        p.wait(timeout=10)
        if p.stdout:
            p.stdout.close()


HOLD_ACE = """
import time
from src.core.jobs import job
with job("ace", description="child generation"):
    print("ready", flush=True)
    time.sleep(60)
"""


def wait_gone(pid: int, timeout: float = 10.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if not J._pid_alive(pid) or J._is_zombie(pid):
            return True
        time.sleep(0.05)
    return False


# ------------------------------------------------------------------ exclusivity

def test_ace_is_exclusive_across_two_real_processes():
    child = spawn(HOLD_ACE)
    try:
        assert child.stdout.readline().strip() == "ready"
        with pytest.raises(J.JobBusy) as e:
            J.acquire("ace", wait=False)
        msg = str(e.value)
        assert f"pid {child.pid}" in msg and "child generation" in msg and "job ace" in msg
        assert e.value.holders and e.value.holders[0]["pid"] == child.pid
        # waiting with a timeout gives up and still names the holder
        t0 = time.monotonic()
        with pytest.raises(J.JobBusy, match="gave up") as e2:
            J.acquire("ace", timeout=0.4, poll=0.1)
        assert f"pid {child.pid}" in str(e2.value)
        assert time.monotonic() - t0 < 5
        # a different job type is not blocked by it (23 + 3 GB is inside the 48 GB budget)
        with J.job("whisper", wait=False):
            pass
        # the holder dies without cleaning up: the kernel frees the slot, no stale lock handling needed
        child.kill()
        child.wait(timeout=10)
        with J.job("ace", wait=False):
            pass
    finally:
        reap(child)


def test_waiting_caller_proceeds_when_holder_releases():
    child = spawn(HOLD_ACE.replace("time.sleep(60)", "time.sleep(1.0)"))
    try:
        assert child.stdout.readline().strip() == "ready"
        t0 = time.monotonic()
        with J.job("ace", timeout=20, poll=0.1):
            assert 0.2 < time.monotonic() - t0 < 15
    finally:
        reap(child)


def test_exclusive_job_reenters_within_one_process():
    with J.job("ace", description="outer") as outer:
        with J.job("ace", description="inner", wait=False) as inner:
            assert inner is outer
        # the inner exit must not have released the slot
        assert [x["kind"] for x in J.list_leases()] == ["ace"]
    assert J.list_leases() == []


def test_lease_removed_when_the_block_raises():
    with pytest.raises(RuntimeError):
        with J.job("f5"):
            raise RuntimeError("boom")
    assert J.list_leases() == []
    assert not list((Path(os.environ["MOVIE_MAKER_LOCK_DIR"]) / "leases").glob("*.json"))


def test_release_is_idempotent_and_exclusive_sidecar_is_removed():
    lease = J.acquire("captioner", description="sidecar check")
    sidecar = Path(os.environ["MOVIE_MAKER_LOCK_DIR"]) / "captioner.lock.json"
    assert json.loads(sidecar.read_text())["description"] == "sidecar check"
    lease.release()
    lease.release()
    assert not sidecar.exists()
    with J.job("captioner", wait=False):
        pass


# ------------------------------------------------------------------ budget

def test_budget_arithmetic(monkeypatch):
    monkeypatch.setenv("MOVIE_MAKER_MEM_BUDGET_GB", "10")
    a = J.acquire("f5", wait=False)          # 4
    b = J.acquire("f5", wait=False)          # 8
    with pytest.raises(J.JobBusy, match=r"8 GB in use \+ 4 GB requested exceeds 10 GB"):
        J.acquire("f5", wait=False)
    with pytest.raises(J.JobBusy, match="memory budget"):
        J.acquire("whisper", wait=False)     # 8 + 3 = 11 > 10
    assert J.usage()["memory_gb"] == 8
    b.release()
    with J.job("whisper", wait=False):       # 4 + 3 = 7
        assert J.usage()["memory_gb"] == 7
    a.release()
    assert J.usage()["memory_gb"] == 0


def test_default_budget_fits_one_large_model_and_the_small_ones():
    assert J.memory_budget_gb() == 48
    for large, other in (("ace", "captioner"), ("captioner", "ace")):       # 23 + 27 = 50
        with J.job(large), J.job("f5"), J.job("whisper"):
            assert J.usage()["memory_gb"] == J.JOB_TYPES[large].memory_gb + 7
            with pytest.raises(J.JobBusy):
                J.acquire(other, wait=False)


def test_job_larger_than_the_whole_budget_fails_fast(monkeypatch):
    monkeypatch.setenv("MOVIE_MAKER_MEM_BUDGET_GB", "20")
    with pytest.raises(ValueError, match="whole memory budget"):
        J.acquire("ace")
    with pytest.raises(ValueError, match="unknown job type"):
        J.acquire("nope")


def test_ffmpeg_is_budgeted_in_cpu_slots_not_memory(monkeypatch):
    monkeypatch.setenv("MOVIE_MAKER_CPU_SLOTS", "6")
    a = J.acquire("ffmpeg", cpu_slots=4, wait=False)
    with pytest.raises(J.JobBusy, match=r"CPU slots: 4 in use \+ 4 requested exceeds 6"):
        J.acquire("ffmpeg", cpu_slots=4, wait=False)
    with J.job("ffmpeg", cpu_slots=2, wait=False):
        assert J.usage()["cpu_slots"] == 6
    a.release()
    # a request for more cores than the machine has is clamped, not refused forever
    with J.job("ffmpeg", cpu_slots=64, wait=False):
        assert J.usage()["cpu_slots"] == 6


# ------------------------------------------------------------------ dead holders

def _write_lease(d: Path, name: str, pid: int, memory_gb: float, kind: str = "f5") -> Path:
    (d / "leases").mkdir(parents=True, exist_ok=True)
    f = d / "leases" / f"{name}.json"
    f.write_text(json.dumps({"lease_id": name, "kind": kind, "pid": pid, "memory_gb": memory_gb, "cpu_slots": 0,
                             "started_ts": time.time(), "description": "ghost"}))
    return f


def test_dead_pid_lease_is_dropped_and_does_not_count():
    d = Path(os.environ["MOVIE_MAKER_LOCK_DIR"])
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait(timeout=20)
    ghost = _write_lease(d, "f5-dead", p.pid, 40.0)
    assert J.list_leases() == []
    assert not ghost.exists()
    ghost = _write_lease(d, "f5-dead2", p.pid, 40.0)
    with J.job("ace", wait=False):      # 40 GB of dead lease would have blocked 23 more
        pass
    assert not ghost.exists()


def test_lease_of_a_live_pid_that_holds_no_lock_is_dropped():
    """A recycled pid: the pid exists but the lease file is no longer locked by anyone."""
    d = Path(os.environ["MOVIE_MAKER_LOCK_DIR"])
    ghost = _write_lease(d, "f5-recycled", os.getpid(), 40.0)
    assert J.list_leases() == []
    assert not ghost.exists()


def test_a_crashed_holder_frees_budget_for_waiters():
    budget = {"MOVIE_MAKER_MEM_BUDGET_GB": "26"}
    child = spawn("import time\nfrom src.core.jobs import acquire\nacquire('ace')\nprint('ready', flush=True)\ntime.sleep(60)\n", **budget)
    try:
        assert child.stdout.readline().strip() == "ready"
        os.environ.update(budget)
        try:
            with pytest.raises(J.JobBusy, match="memory budget"):
                J.acquire("f5", wait=False)         # 23 + 4 = 27 > 26
            child.kill()
            child.wait(timeout=10)
            with J.job("f5", wait=False):
                pass
        finally:
            os.environ.pop("MOVIE_MAKER_MEM_BUDGET_GB", None)
    finally:
        reap(child)


# ------------------------------------------------------------------ run registry and stop

RUN_CHILD = """
import subprocess, time, os
from src.core.jobs import register_run
with register_run("testrun") as r:
    g = subprocess.Popen(["sleep", "60"])
    print(r.run_id, os.getpid(), os.getpgrp(), g.pid, flush=True)
    time.sleep(60)
"""


def start_run():
    p = spawn(RUN_CHILD)
    run_id, pid, pgid, gpid = p.stdout.readline().split()
    return p, run_id, int(pid), int(pgid), int(gpid)


def test_register_run_records_pid_group_and_command_and_cleans_up(dirs):
    code = ("from src.core.jobs import register_run, list_runs\nimport os, json\n"
            "with register_run('probe') as r:\n"
            "    print(json.dumps({'leader': os.getpgrp() == os.getpid(), 'rec': r.data, 'env': os.environ['MOVIE_MAKER_RUN_ID']}))\n"
            "    print(len(list_runs()))\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=60,
                         env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert out.returncode == 0, out.stderr
    first, count = out.stdout.splitlines()
    d = json.loads(first)
    assert d["leader"] is True
    assert d["rec"]["pid"] == d["rec"]["pgid"] and d["rec"]["run_id"] == d["env"]
    assert d["rec"]["command"] and d["rec"]["proc_start"]
    assert count == "1"
    assert not list((dirs / "runs" / "active").glob("*.json"))      # removed on exit


def test_jobs_stop_signals_only_its_own_process_group():
    a = b = None
    pids = []
    try:
        a, run_a, pid_a, pgid_a, gpid_a = start_run()
        b, run_b, pid_b, pgid_b, gpid_b = start_run()
        pids = [pid_a, gpid_a, pid_b, gpid_b]
        assert pgid_a == pid_a and pgid_b == pid_b and pgid_a != pgid_b
        assert {r["run_id"] for r in J.list_runs()} == {run_a, run_b}

        msg = J.stop_run(run_a, grace=5)
        assert "stopped" in msg and str(pgid_a) in msg
        a.wait(timeout=10)
        assert wait_gone(pid_a) and wait_gone(gpid_a)               # the child and its sleep both ended
        assert J.group_members(pgid_a) == []
        assert J._pid_alive(pid_b) and J._pid_alive(gpid_b)         # the other group is untouched
        assert not J._is_zombie(pid_b) and not J._is_zombie(gpid_b)
        assert [r["run_id"] for r in J.list_runs()] == [run_b]
    finally:
        for p in (a, b):
            if p is not None:
                reap(p)
        for pid in pids:                                            # specific pids only, never a pattern
            if J._pid_alive(pid):
                try:
                    os.kill(pid, 9)
                except ProcessLookupError:
                    pass


def test_jobs_stop_escalates_to_sigkill_when_sigterm_is_ignored():
    code = ("import signal, subprocess, time, os\nfrom src.core.jobs import register_run\n"
            "with register_run('stubborn') as r:\n"
            "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "    print(r.run_id, flush=True)\n"
            "    while True: time.sleep(0.2)\n")
    p = spawn(code)
    try:
        run_id = p.stdout.readline().strip()
        msg = J.stop_run(run_id, grace=0.6)
        assert "SIGKILL" in msg
        p.wait(timeout=10)
    finally:
        reap(p)


def test_jobs_stop_refuses_unknown_dead_and_reused_pids(dirs):
    adir = dirs / "runs" / "active"
    adir.mkdir(parents=True)
    with pytest.raises(J.StopRefused, match="no active run"):
        J.stop_run("nothing-here")

    # recorded pid is dead: refuse and drop the stale record
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait(timeout=20)
    (adir / "old-1.json").write_text(json.dumps({"run_id": "old-1", "pid": dead.pid, "pgid": dead.pid, "own_group": True}))
    with pytest.raises(J.StopRefused, match="already gone"):
        J.stop_run("old-1")
    assert not (adir / "old-1.json").exists()

    # recorded pid now runs a different command (pid reuse): refuse, and the innocent process survives
    victim = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        ident = J.ps_identity(victim.pid)
        assert ident is not None and "sleep" in ident[1]
        rec = {"run_id": "reused-1", "pid": victim.pid, "pgid": victim.pid, "own_group": True,
               "proc_start": ident[0], "proc_command": "python -m src.cli render"}
        (adir / "reused-1.json").write_text(json.dumps(rec))
        with pytest.raises(J.StopRefused, match="different command"):
            J.stop_run("reused-1")
        assert J._pid_alive(victim.pid) and not J._is_zombie(victim.pid)

        # same command but the group moved: refuse as well
        rec.update(proc_command=ident[1], pgid=victim.pid + 7)
        (adir / "reused-1.json").write_text(json.dumps(rec))
        with pytest.raises(J.StopRefused, match="process group"):
            J.stop_run("reused-1")
        assert J._pid_alive(victim.pid) and not J._is_zombie(victim.pid)

        # the lstart differs (a different process with the same pid and command line): refuse
        rec.update(pgid=victim.pid, proc_start="Mon Jan  1 00:00:00 2001")
        (adir / "reused-1.json").write_text(json.dumps(rec))
        with pytest.raises(J.StopRefused, match="different command"):
            J.stop_run("reused-1")
        assert J._pid_alive(victim.pid) and not J._is_zombie(victim.pid)
    finally:
        victim.kill()
        victim.wait(timeout=10)


def test_jobs_stop_never_signals_its_own_group(dirs):
    adir = dirs / "runs" / "active"
    adir.mkdir(parents=True)
    ident = J.ps_identity(os.getpid())
    rec = {"run_id": "self-1", "pid": os.getpid(), "pgid": os.getpgrp(), "own_group": True,
           "proc_start": ident[0], "proc_command": ident[1]}
    (adir / "self-1.json").write_text(json.dumps(rec))
    with pytest.raises(J.StopRefused, match="not safe"):
        J.stop_run("self-1")


def test_list_runs_prunes_records_of_dead_processes(dirs):
    adir = dirs / "runs" / "active"
    adir.mkdir(parents=True)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait(timeout=20)
    f = adir / "gone-1.json"
    f.write_text(json.dumps({"run_id": "gone-1", "pid": dead.pid, "pgid": dead.pid}))
    assert J.list_runs() == []
    assert not f.exists()


# ------------------------------------------------------------------ cli and config

def test_cli_list_and_stop(dirs):
    runner = CliRunner()
    with J.job("f5", description="narration model"):
        res = runner.invoke(jobs_app, ["list"])
    assert res.exit_code == 0, res.output
    assert "Active runs (0)" in res.output and "narration model" in res.output and "Held job slots (1)" in res.output
    res = runner.invoke(jobs_app, ["stop", "missing-run"])
    assert res.exit_code == 1 and "refused" in res.output


def test_shared_root_resolves_a_worktree_to_the_main_checkout(tmp_path):
    main = tmp_path / "main"
    (main / ".git" / "worktrees" / "wt").mkdir(parents=True)
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / ".git").write_text(f"gitdir: {main}/.git/worktrees/wt\n")
    assert config._shared_root(wt) == main
    assert config._shared_root(main) == main          # a plain checkout (its .git is a directory) is itself
    assert config._shared_root(tmp_path / "nowhere") == tmp_path / "nowhere"


def test_ace_worker_pool_holds_the_ace_slot_for_its_whole_life(tmp_path):
    from src.music.ace_generator import _WorkerPool

    script = tmp_path / "serve.py"
    script.write_text("import sys\nfor line in sys.stdin:\n    if line.strip() == 'quit':\n        break\n")

    class FakeGen:
        ace_python = Path(sys.executable)
        script_path = script
        ace_dir = tmp_path

        def sync_script(self):
            pass

    with _WorkerPool(FakeGen(), 1, tmp_path / "logs"):
        leases = J.list_leases()
        assert [(x["kind"], x["memory_gb"]) for x in leases] == [("ace", 23.0)]
        with pytest.raises(J.JobBusy):
            # another process would be refused; from this process the slot is re-entrant, so ask the budget instead
            J.acquire("captioner", memory_gb=26, wait=False)         # 23 + 26 > 48
    assert J.list_leases() == []
    with pytest.raises(ValueError, match="whole memory budget"):
        with _WorkerPool(FakeGen(), 3, tmp_path / "logs"):           # three servers cannot fit in 48 GB
            pass
    assert J.list_leases() == []
