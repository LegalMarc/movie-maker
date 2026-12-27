"""Result types shared by every film QA check."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class Status(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


_ORDER = {Status.PASS: 0, Status.WARN: 1, Status.FAIL: 2}


def worst(statuses) -> Status:
    out = Status.PASS
    for s in statuses:
        if _ORDER[s] > _ORDER[out]:
            out = s
    return out


@dataclass
class CheckResult:
    """One check: a name, a verdict, a plain-language detail and where on the timeline it applies."""
    name: str
    status: Status
    detail: str = ""
    timestamps: List[float] = field(default_factory=list)   # seconds on the master timeline, ascending
    data: Dict = field(default_factory=dict)                # numbers behind the verdict, JSON-serialisable

    def as_dict(self) -> dict:
        return {"name": self.name, "status": self.status.value, "detail": self.detail,
                "timestamps": [round(float(t), 3) for t in self.timestamps], "data": self.data}


def passed(name: str, detail: str = "", **data) -> CheckResult:
    return CheckResult(name, Status.PASS, detail, [], data)


def warned(name: str, detail: str, timestamps=(), **data) -> CheckResult:
    return CheckResult(name, Status.WARN, detail, sorted(float(t) for t in timestamps), data)


def failed(name: str, detail: str, timestamps=(), **data) -> CheckResult:
    return CheckResult(name, Status.FAIL, detail, sorted(float(t) for t in timestamps), data)


MAX_ITEMS_IN_DETAIL = 8


def verdict(name: str, fails: list, warns: list, ok_detail: str, **data) -> CheckResult:
    """FAIL when ``fails`` is non-empty, else WARN when ``warns`` is, else PASS. Items are (text, timestamps) pairs;
    the detail lists the first few, ``data["items"]`` all of them."""
    items = fails + warns
    if not items:
        return passed(name, ok_detail, **data)
    texts = [t for t, _ in items]
    shown = "; ".join(texts[:MAX_ITEMS_IN_DETAIL]) + (f"; and {len(texts) - MAX_ITEMS_IN_DETAIL} more" if len(texts) > MAX_ITEMS_IN_DETAIL else "")
    data = dict(data, items=texts)
    stamps = [x for _, ts in items for x in ts]
    return (failed if fails else warned)(name, shown, stamps, **data)


@dataclass
class QAReport:
    master: str
    results: List[CheckResult] = field(default_factory=list)
    seconds: float = 0.0
    timings: Dict[str, float] = field(default_factory=dict)   # seconds per stage

    @property
    def status(self) -> Status:
        return worst(r.status for r in self.results)

    @property
    def failed(self) -> List[CheckResult]:
        return [r for r in self.results if r.status is Status.FAIL]

    @property
    def warnings(self) -> List[CheckResult]:
        return [r for r in self.results if r.status is Status.WARN]

    @property
    def counts(self) -> Dict[str, int]:
        return {s.value: sum(1 for r in self.results if r.status is s) for s in Status}

    @property
    def exit_code(self) -> int:
        """1 when any check FAILs, else 0 (a WARN does not block)."""
        return 1 if self.failed else 0

    def as_dict(self) -> dict:
        return {"master": self.master, "status": self.status.value, "ok": self.exit_code == 0, "counts": self.counts,
                "seconds": round(self.seconds, 1), "timings": {k: round(v, 1) for k, v in self.timings.items()},
                "checks": [r.as_dict() for r in self.results]}

    def summary(self, report_path: Optional[str] = None, allow_fail: bool = False) -> dict:
        """The short form recorded in render.json."""
        out = {"status": self.status.value, "counts": self.counts, "seconds": round(self.seconds, 1),
               "failed": [{"name": r.name, "detail": r.detail[:400], "timestamps": [round(t, 2) for t in r.timestamps[:12]]}
                          for r in self.failed],
               "warnings": [r.name for r in self.warnings],
               "blocked": bool(self.failed) and not allow_fail, "allowed_fail": bool(self.failed) and allow_fail}
        if report_path:
            out["report"] = report_path
        return out

    def to_markdown(self) -> str:
        lines = [f"# Film QA: {self.master}", "", f"Result: **{self.status.value}** ({self.counts['PASS']} pass, {self.counts['WARN']} warn, "
                 f"{self.counts['FAIL']} fail) in {self.seconds:.0f} s", "", "| Check | Result | Detail |", "|---|---|---|"]
        for r in self.results:
            detail = r.detail.replace("|", "/").replace("\n", " ")
            lines.append(f"| {r.name} | {r.status.value} | {detail} |")
        return "\n".join(lines) + "\n"
