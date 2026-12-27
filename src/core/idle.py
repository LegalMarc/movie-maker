"""Is this machine idle enough to do background work?

``movie-maker index --idle`` runs only while all of these hold, and pauses (after the current asset) when one stops
holding:

* the keyboard and mouse have been untouched for the threshold (``HIDIdleTime`` from ``ioreg -c IOHIDSystem``,
  default 10 minutes),
* the Mac runs on AC power (``pmset -g batt``),
* no other registered run is active (a render, a captioning run, another index run; ``core.jobs.list_runs``),
* the job scheduler grants the model slot the next step needs (``core.jobs.acquire(..., wait=False)``).

Parsing and the decision are pure functions over the text the two commands print, so they are tested with injected
outputs. Anything that cannot be read (no ``ioreg``, an unexpected format) counts as not idle: background work never
starts on a guess.
"""

from __future__ import annotations

import logging
import re
import subprocess
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

logger = logging.getLogger(__name__)

DEFAULT_IDLE_MINUTES = 10.0
DEFAULT_POLL_SEC = 30.0


def parse_hid_idle_sec(ioreg_text: str) -> Optional[float]:
    """Seconds since the last keyboard or mouse event, from ``ioreg -c IOHIDSystem`` (nanoseconds). The smallest
    value wins when several HID objects report one. None when the output has no ``HIDIdleTime``."""
    vals = [int(m) for m in re.findall(r'"HIDIdleTime"\s*=\s*(\d+)', ioreg_text or "")]
    return min(vals) / 1e9 if vals else None


def parse_on_ac(pmset_text: str) -> Optional[bool]:
    """True on AC power, False on battery or UPS, None when ``pmset -g batt`` says neither."""
    m = re.search(r"Now drawing from '([^']+)'", pmset_text or "")
    if not m:
        return None
    return m.group(1).strip().lower() == "ac power"


def _run_cmd(cmd: Sequence[str]) -> str:
    try:
        return subprocess.run(list(cmd), capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError) as e:
        logger.debug("idle probe %s failed: %s", cmd[0], e)
        return ""


@dataclass
class IdleState:
    idle_sec: Optional[float]
    on_ac: Optional[bool]
    other_runs: List[str] = field(default_factory=list)   # "name (run id)" of every other registered run


@dataclass
class Decision:
    ok: bool
    reason: str


def read_state(own_run_id: Optional[str] = None, run: Callable[[Sequence[str]], str] = _run_cmd,
               list_runs: Optional[Callable[[], List[dict]]] = None) -> IdleState:
    """Read the machine state. ``run`` and ``list_runs`` are injectable for tests."""
    if list_runs is None:
        from src.core import jobs as J
        list_runs = J.list_runs
    runs = [f"{r.get('name', '?')} ({r.get('run_id')})" for r in list_runs() if r.get("run_id") != own_run_id]
    return IdleState(parse_hid_idle_sec(run(["ioreg", "-c", "IOHIDSystem"])), parse_on_ac(run(["pmset", "-g", "batt"])), runs)


def decide(state: IdleState, min_idle_sec: float) -> Decision:
    """The idle verdict and, when it is no, the first reason."""
    if state.idle_sec is None:
        return Decision(False, "cannot read the HID idle time")
    if state.idle_sec < min_idle_sec:
        return Decision(False, f"in use (idle {state.idle_sec / 60:.1f} min, need {min_idle_sec / 60:.1f})")
    if state.on_ac is None:
        return Decision(False, "cannot read the power source")
    if not state.on_ac:
        return Decision(False, "on battery")
    if state.other_runs:
        return Decision(False, "another run is active: " + ", ".join(state.other_runs))
    return Decision(True, f"idle {state.idle_sec / 60:.1f} min, on AC, no other run")


def slot_decision(kind: Optional[str]) -> Decision:
    """Does the job scheduler grant a slot of this type right now? Takes and at once releases it (never waits)."""
    if not kind:
        return Decision(True, "no model slot needed")
    from src.core import jobs as J
    try:
        J.acquire(kind, "index idle probe", wait=False).release()
    except J.JobBusy as e:
        return Decision(False, str(e))
    return Decision(True, f"slot {kind} free")


class IdleGate:
    """Asks whether to run, and waits until the answer is yes.

    ``check(slot)`` is one reading. ``wait(slot, deadline)`` polls every ``poll_sec`` until idle (True) or until the
    monotonic ``deadline`` passes (False). ``state_fn``, ``slot_fn``, ``sleep`` and ``clock`` are injectable."""

    def __init__(self, min_idle_sec: float = DEFAULT_IDLE_MINUTES * 60, own_run_id: Optional[str] = None,
                 poll_sec: float = DEFAULT_POLL_SEC, state_fn: Optional[Callable[[], IdleState]] = None,
                 slot_fn: Callable[[Optional[str]], Decision] = slot_decision,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        self.min_idle_sec, self.poll_sec = min_idle_sec, poll_sec
        self._state = state_fn or (lambda: read_state(own_run_id))
        self._slot, self._sleep, self._clock = slot_fn, sleep, clock

    def check(self, slot: Optional[str] = None) -> Decision:
        d = decide(self._state(), self.min_idle_sec)
        return self._slot(slot) if d.ok else d

    def wait(self, slot: Optional[str] = None, deadline: Optional[float] = None,
             on_wait: Optional[Callable[[str], None]] = None) -> bool:
        """Block until ``check`` says yes (True), or return False once ``deadline`` (a ``clock()`` value) has passed."""
        last = None
        while True:
            d = self.check(slot)
            if d.ok:
                return True
            if deadline is not None and self._clock() >= deadline:
                return False
            if on_wait is not None and d.reason != last:
                on_wait(d.reason)
            last = d.reason
            nap = self.poll_sec if deadline is None else max(0.0, min(self.poll_sec, deadline - self._clock()))
            self._sleep(nap)
