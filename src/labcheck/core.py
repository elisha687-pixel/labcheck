"""Core abstractions: Verdict, Check, Pipeline.

Every check is a pure function: data in → verdict out.
Every pipeline is fail-closed by default: an unresolved check is a failure, not a pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Protocol, runtime_checkable


class Status(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    WARNING = "warning"
    ERROR = "error"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class Verdict:
    """Result of a single check."""

    status: Status
    check_name: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status in (Status.PASS, Status.WARNING, Status.SKIPPED)


@runtime_checkable
class Check(Protocol):
    """A single sanity check. Must be a callable returning a Verdict."""

    name: str
    failure_mode: str

    def __call__(self, data: Any, **kwargs: Any) -> Verdict: ...


def check(
    name: str,
    failure_mode: str,
) -> Callable[[Callable[..., Verdict]], CheckImpl]:
    """Decorator to turn a function into a Check."""

    def decorator(fn: Callable[..., Verdict]) -> CheckImpl:
        return CheckImpl(name=name, failure_mode=failure_mode, fn=fn)

    return decorator


@dataclass(frozen=True)
class CheckImpl:
    name: str
    failure_mode: str
    fn: Callable[..., Verdict]

    def __call__(self, data: Any, **kwargs: Any) -> Verdict:
        try:
            return self.fn(data, **kwargs)
        except Exception as exc:
            return Verdict(
                status=Status.ERROR,
                check_name=self.name,
                message=f"Check raised {type(exc).__name__}: {exc}",
            )


@dataclass
class Pipeline:
    """Composable chain of checks. Fail-closed: errors count as failures."""

    checks: list[Check] = field(default_factory=list)
    fail_closed: bool = True

    def add(self, c: Check) -> Pipeline:
        self.checks.append(c)
        return self

    def run(self, data: Any, **kwargs: Any) -> PipelineResult:
        verdicts: list[Verdict] = []
        for c in self.checks:
            v = c(data, **kwargs)
            verdicts.append(v)
        return PipelineResult(verdicts=verdicts, fail_closed=self.fail_closed)


@dataclass(frozen=True)
class PipelineResult:
    verdicts: list[Verdict]
    fail_closed: bool

    @property
    def passed(self) -> bool:
        for v in self.verdicts:
            if v.status == Status.FAIL:
                return False
            if self.fail_closed and v.status == Status.ERROR:
                return False
        return True

    @property
    def failures(self) -> list[Verdict]:
        out = [v for v in self.verdicts if v.status == Status.FAIL]
        if self.fail_closed:
            out.extend(v for v in self.verdicts if v.status == Status.ERROR)
        return out

    @property
    def warnings(self) -> list[Verdict]:
        return [v for v in self.verdicts if v.status == Status.WARNING]

    def summary(self) -> str:
        counts = {}
        for v in self.verdicts:
            counts[v.status.value] = counts.get(v.status.value, 0) + 1
        status = "PASS" if self.passed else "FAIL"
        parts = [f"{status}:"]
        parts.extend(f"{cnt} {name}" for name, cnt in sorted(counts.items()))
        return " | ".join(parts)
