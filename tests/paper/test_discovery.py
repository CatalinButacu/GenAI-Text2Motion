import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).parents[2] / "docs/paper/orchestra"
SPEC = importlib.util.spec_from_file_location("discovery", HERE / "discovery.py")
discovery = importlib.util.module_from_spec(SPEC)
sys.modules["discovery"] = discovery
SPEC.loader.exec_module(discovery)

PLAN = {
    "queries": ["selective state space", "mamba sequence"],
    "candidates": [
        {"title": "Mamba: Linear-Time Sequence Modeling", "year": 2023, "reason": "known"}
    ],
}


def reply(status, body):
    return SimpleNamespace(status_code=status, json=lambda: body)


def make(s2_rows, serp_rows=(), serp_key="k", tmp_path=None):
    calls = []

    def get(url, params, timeout, headers=None):
        calls.append(url)
        if "semanticscholar" in url:
            return reply(200, {"data": s2_rows})
        return reply(200, {"organic_results": list(serp_rows)})

    finder = discovery.HybridDiscovery(
        lambda **kw: {"parsed_response": PLAN},
        get,
        "gemini-4-helium",
        serp_key,
        tmp_path / "serp.csv",
    )
    return finder, calls


def test_semantic_scholar_is_primary_and_serp_is_not_called_when_enough(tmp_path):
    rows = [{"title": f"Paper {i}", "year": 2020} for i in range(4)]
    finder, calls = make(rows, tmp_path=tmp_path)
    found = finder.discover({"focus": "mamba"}, "2026-12")
    assert all("semanticscholar" in url for url in calls) and len(calls) == 2
    assert found[0]["title"].startswith("Mamba")
    assert len(found) == 5


def test_serp_fills_in_when_semantic_scholar_finds_too_little(tmp_path):
    serp = [
        {
            "title": "Scholar Paper",
            "publication_info": {"summary": "A Author - NeurIPS, 2021 - proceedings"},
        }
    ]
    finder, calls = make([], serp, tmp_path=tmp_path)
    found = finder.discover({"focus": "mamba"}, "2026-12")
    assert sum("serpapi" in url for url in calls) == 1
    assert {
        "title": "Scholar Paper",
        "year": 2021,
        "reason": "Google Scholar: selective state space",
    } in found
    assert discovery.serp_used_this_month(tmp_path / "serp.csv") == 1


def test_serp_respects_the_per_run_cap(tmp_path):
    finder, calls = make([], [{"title": "X"}], tmp_path=tmp_path)
    finder.serp_calls = discovery.SERP_MAX_PER_RUN
    finder.discover({"focus": "mamba"}, "2026-12")
    assert not any("serpapi" in url for url in calls)


def test_duplicate_titles_are_merged(tmp_path):
    finder, _ = make(
        [{"title": "Mamba: linear-time sequence modeling!", "year": 2023}], tmp_path=tmp_path
    )
    titles = [c["title"] for c in finder.discover({"focus": "mamba"}, "2026-12")]
    assert len(titles) == len(set(t.lower() for t in titles)) and len(titles) == 1


def test_failed_search_is_loud(tmp_path):
    finder = discovery.HybridDiscovery(
        lambda **kw: {"parsed_response": PLAN},
        lambda url, params, timeout, headers=None: reply(500, {}),
        "m",
        "",
        tmp_path / "s.csv",
    )
    with pytest.raises(RuntimeError, match="Semantic Scholar search failed"):
        finder.discover({"focus": "mamba"}, "2026-12")
