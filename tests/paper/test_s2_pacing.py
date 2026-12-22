import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "s2_pacing", Path(__file__).parents[2] / "docs/paper/orchestra/s2_pacing.py"
)
s2_pacing = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(s2_pacing)

URL = "https://api.semanticscholar.org/graph/v1/paper/search"


class FakeClock:
    def __init__(self):
        self.now, self.sleeps = 0.0, []

    def sleep(self, s):
        self.sleeps.append(s)
        self.now += s

    def clock(self):
        return self.now


def paced(codes):
    clock = FakeClock()
    replies = iter(SimpleNamespace(status_code=c) for c in codes)
    return s2_pacing.PacedRequests(
        sleep=clock.sleep, clock=clock.clock, get=lambda url, **kw: next(replies)
    ), clock


def test_requests_are_spaced_by_minimum_gap():
    session, clock = paced([200, 200])
    session.get(URL)
    session.get(URL)
    assert clock.sleeps == [pytest.approx(s2_pacing.MIN_GAP_S)]


def test_refused_request_is_retried_with_backoff():
    session, clock = paced([429, 503, 200])
    assert session.get(URL).status_code == 200
    assert [s for s in clock.sleeps if s >= 1] == [2, pytest.approx(1.0), 4]


def test_persistent_refusal_fails_loud():
    session, _ = paced([429] * s2_pacing.MAX_TRIES)
    with pytest.raises(RuntimeError, match="kept refusing"):
        session.get(URL)


def test_other_hosts_pass_through_unpaced():
    session, clock = paced([200, 200])
    session.get("https://example.org")
    session.get("https://example.org")
    assert clock.sleeps == []
