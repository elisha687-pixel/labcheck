"""Tests for core abstractions."""

from labcheck.core import Check, CheckImpl, Pipeline, PipelineResult, Status, Verdict, check


def test_verdict_ok():
    assert Verdict(Status.PASS, "t", "ok").ok
    assert Verdict(Status.WARNING, "t", "warn").ok
    assert Verdict(Status.SKIPPED, "t", "skip").ok
    assert not Verdict(Status.FAIL, "t", "bad").ok
    assert not Verdict(Status.ERROR, "t", "err").ok


def test_check_decorator():
    @check(name="always_pass", failure_mode="test")
    def always_pass(data, **kw):
        return Verdict(Status.PASS, "always_pass", "ok")

    assert isinstance(always_pass, Check)
    assert always_pass.name == "always_pass"
    v = always_pass({})
    assert v.status == Status.PASS


def test_check_catches_exceptions():
    @check(name="boom", failure_mode="test")
    def boom(data, **kw):
        raise ValueError("kaboom")

    v = boom({})
    assert v.status == Status.ERROR
    assert "kaboom" in v.message


def test_pipeline_pass():
    @check(name="p1", failure_mode="t")
    def p1(data, **kw):
        return Verdict(Status.PASS, "p1", "ok")

    @check(name="p2", failure_mode="t")
    def p2(data, **kw):
        return Verdict(Status.WARNING, "p2", "meh")

    pipe = Pipeline(checks=[p1, p2])
    result = pipe.run({})
    assert result.passed
    assert len(result.warnings) == 1
    assert len(result.failures) == 0


def test_pipeline_fail_closed():
    @check(name="ok", failure_mode="t")
    def ok(data, **kw):
        return Verdict(Status.PASS, "ok", "fine")

    @check(name="err", failure_mode="t")
    def err(data, **kw):
        raise RuntimeError("oops")

    pipe = Pipeline(checks=[ok, err], fail_closed=True)
    result = pipe.run({})
    assert not result.passed
    assert len(result.failures) == 1

    pipe_open = Pipeline(checks=[ok, err], fail_closed=False)
    result_open = pipe_open.run({})
    assert result_open.passed


def test_pipeline_summary():
    @check(name="f", failure_mode="t")
    def f(data, **kw):
        return Verdict(Status.FAIL, "f", "bad")

    result = Pipeline(checks=[f]).run({})
    s = result.summary()
    assert "FAIL" in s
