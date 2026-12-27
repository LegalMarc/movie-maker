"""Idle decision logic: ioreg and pmset parsing, the decision, the wait loop and the job slot check, all on injected data."""

import pytest

from src.core import jobs as J
from src.core.idle import (Decision, IdleGate, IdleState, decide, parse_hid_idle_sec, parse_on_ac, read_state,
                           slot_decision)

IOREG = """+-o IOHIDSystem  <class IOHIDSystem, id 0x10000040f, registered, matched, active, busy 0 (46 ms), retain 14>
    | {
    |   "HIDIdleTime" = 99154497291
    |   "HIDParameters" = {"HIDClickTime"=500000000}
    | }
"""
PMSET_AC = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=25231459)\t80%; AC attached; not charging present: true\n"
PMSET_BATT = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=25231459)\t79%; discharging; 4:10 remaining present: true\n"
TEN_MIN = 600.0


def test_parse_hid_idle_reads_nanoseconds():
    assert parse_hid_idle_sec(IOREG) == pytest.approx(99.154497291)
    assert parse_hid_idle_sec('"HIDIdleTime" = 5000000000\n"HIDIdleTime" = 2000000000') == pytest.approx(2.0)   # smallest wins
    assert parse_hid_idle_sec("") is None
    assert parse_hid_idle_sec("no such key") is None


def test_parse_power_source():
    assert parse_on_ac(PMSET_AC) is True
    assert parse_on_ac(PMSET_BATT) is False
    assert parse_on_ac("Now drawing from 'UPS Power'") is False
    assert parse_on_ac("") is None


def test_decide_requires_every_condition():
    ok = IdleState(idle_sec=700.0, on_ac=True, other_runs=[])
    assert decide(ok, TEN_MIN).ok
    assert not decide(IdleState(300.0, True, []), TEN_MIN).ok
    assert "in use" in decide(IdleState(300.0, True, []), TEN_MIN).reason
    assert decide(IdleState(700.0, False, []), TEN_MIN).reason == "on battery"
    d = decide(IdleState(700.0, True, ["render (render-1)"]), TEN_MIN)
    assert not d.ok and "render (render-1)" in d.reason
    # unreadable inputs never count as idle
    assert not decide(IdleState(None, True, []), TEN_MIN).ok
    assert not decide(IdleState(700.0, None, []), TEN_MIN).ok


def test_decide_threshold_is_inclusive():
    assert decide(IdleState(TEN_MIN, True, []), TEN_MIN).ok
    assert not decide(IdleState(TEN_MIN - 0.1, True, []), TEN_MIN).ok


def test_read_state_uses_injected_commands_and_ignores_own_run():
    seen = []

    def run(cmd):
        seen.append(tuple(cmd))
        return IOREG if cmd[0] == "ioreg" else PMSET_AC

    runs = [{"name": "index", "run_id": "index-1"}, {"name": "render", "run_id": "render-9"}]
    st = read_state(own_run_id="index-1", run=run, list_runs=lambda: runs)
    assert ("ioreg", "-c", "IOHIDSystem") in seen and ("pmset", "-g", "batt") in seen
    assert st.on_ac is True and st.idle_sec == pytest.approx(99.15, abs=0.01)
    assert st.other_runs == ["render (render-9)"]


def test_read_state_with_failing_commands_is_not_idle():
    st = read_state(run=lambda cmd: "", list_runs=lambda: [])
    assert st.idle_sec is None and st.on_ac is None
    assert not decide(st, TEN_MIN).ok


class FakeClock:
    def __init__(self):
        self.t = 0.0
        self.naps = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.naps.append(s)
        self.t += s


def _gate(states, clock, slot=lambda kind: Decision(True, "free")):
    it = iter(states)
    last = [None]

    def state():
        try:
            last[0] = next(it)
        except StopIteration:
            pass
        return last[0]

    return IdleGate(TEN_MIN, poll_sec=30.0, state_fn=state, slot_fn=slot, sleep=clock.sleep, clock=clock.now)


def test_wait_polls_until_idle_then_returns_true():
    clock = FakeClock()
    busy, idle = IdleState(10.0, True, []), IdleState(900.0, True, [])
    why = []
    g = _gate([busy, busy, idle], clock)
    assert g.wait(on_wait=why.append) is True
    assert clock.naps == [30.0, 30.0]
    assert len(why) == 1 and "in use" in why[0]          # the same reason is reported once, not every poll


def test_wait_gives_up_at_the_deadline():
    clock = FakeClock()
    g = _gate([IdleState(10.0, True, [])], clock)
    assert g.wait(deadline=100.0) is False
    assert clock.t == pytest.approx(100.0)               # the last nap is cut to the deadline


def test_check_consults_the_job_slot_only_when_the_machine_is_idle():
    clock = FakeClock()
    asked = []

    def slot(kind):
        asked.append(kind)
        return Decision(False, f"slot {kind} busy")

    idle = IdleState(900.0, True, [])
    g = _gate([idle], clock, slot)
    d = g.check("whisper")
    assert not d.ok and d.reason == "slot whisper busy" and asked == ["whisper"]
    g2 = _gate([IdleState(1.0, True, [])], clock, slot)
    assert not g2.check("whisper").ok and asked == ["whisper"]    # not idle: the slot was never asked


@pytest.fixture
def lock_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("MOVIE_MAKER_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setenv("MOVIE_MAKER_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.delenv("MOVIE_MAKER_MEM_BUDGET_GB", raising=False)
    J._EXCL_HELD.clear()
    yield
    J._EXCL_HELD.clear()


def test_slot_decision_uses_the_scheduler(lock_dirs):
    assert slot_decision(None).ok
    assert slot_decision("whisper").ok
    assert slot_decision("captioner").ok
    assert J.list_leases() == []                          # the probe released what it took


def test_slot_decision_reports_a_busy_budget(lock_dirs, monkeypatch):
    monkeypatch.setenv("MOVIE_MAKER_MEM_BUDGET_GB", "4")
    with J.job("whisper", description="holder"):          # 3 of 4 GB taken
        d = slot_decision("f5")                           # needs 4 GB
    assert not d.ok and "f5" in d.reason
    assert slot_decision("f5").ok                         # free again
