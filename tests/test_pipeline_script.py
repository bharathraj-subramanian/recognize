"""The one-command runner: every documented step exists, unknown steps are refused, and a failing step stops the run."""
from scripts import pipeline


def test_documented_steps_all_exist():
    for step in ("check", "smoke", "demo", "app", "bundle", "all"):
        assert step in pipeline.STEPS and step in pipeline.__doc__


def test_unknown_step_is_refused_and_no_step_runs(monkeypatch, capsys):
    monkeypatch.setitem(pipeline.STEPS, "check", lambda: (_ for _ in ()).throw(AssertionError("must not run")))
    assert pipeline.main(["check", "bogus"]) == 2
    assert pipeline.main([]) == 0                              # no arguments: print the help, nothing runs
    assert "Steps" in capsys.readouterr().out


def test_first_failure_stops_the_run(monkeypatch):
    ran = []
    monkeypatch.setitem(pipeline.STEPS, "check", lambda: ran.append("check") or 3)
    monkeypatch.setitem(pipeline.STEPS, "smoke", lambda: ran.append("smoke") or 0)
    assert pipeline.main(["check", "smoke"]) == 3 and ran == ["check"]
