from types import SimpleNamespace

import pytest

from text2motion.app.service import stream
from text2motion.app.service.stream import StreamRun, wait_for_token_slot


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def perf_counter(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def paced_run(monkeypatch) -> tuple[StreamRun, FakeClock]:
    clock = FakeClock()
    monkeypatch.setattr(stream, "time", clock)
    pipeline = SimpleNamespace(downsample=2, fps=20)
    return StreamRun(pipeline, False, 0.0), clock  # type: ignore[arg-type]


def test_tokens_inside_the_lead_run_without_waiting(monkeypatch):
    run, clock = paced_run(monkeypatch)
    policy = {"max_realtime_factor": 1.25, "lead_seconds": 2.0}
    for _ in range(20):
        wait_for_token_slot(run, policy, 0.1)
        run.timing["tokens"] += 1

    assert clock.sleeps == []


def test_tokens_after_the_lead_are_paced_to_the_realtime_factor(monkeypatch):
    run, clock = paced_run(monkeypatch)
    policy = {"max_realtime_factor": 1.25, "lead_seconds": 2.0}
    run.timing["tokens"] = 30

    wait_for_token_slot(run, policy, 0.1)

    assert clock.now == pytest.approx(1.0 / 1.25)
    assert run.timing["paced"] == pytest.approx(0.8)


def test_a_zero_factor_turns_pacing_off(monkeypatch):
    run, clock = paced_run(monkeypatch)
    run.timing["tokens"] = 1000

    wait_for_token_slot(run, {"max_realtime_factor": 0.0, "lead_seconds": 0.0}, 0.1)

    assert clock.sleeps == []
