import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "deepseek_backend", Path(__file__).parents[2] / "docs/paper/orchestra/deepseek_backend.py"
)
backend = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(backend)


def answer(text, prompt=1000, completion=500, finish="stop"):
    body = {
        "choices": [{"message": {"content": text}, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": prompt,
        },
    }
    return SimpleNamespace(status_code=200, json=lambda: body, text="")


def make(replies, tmp_path, budget=1.0):
    sent, queue = [], list(replies)

    def post(url, json, headers, timeout):
        sent.append(json)
        return queue.pop(0)

    return backend.DeepSeekBackend(
        "key", "deepseek-flash", budget, post=post, sleep=lambda s: None, ledger=tmp_path / "u.csv"
    ), sent


def test_reply_is_parsed_and_charged_at_peak_price(tmp_path):
    ds, sent = make([answer('```json {"a": 1} ```')], tmp_path)
    out = ds.call_contents(
        ["hello", "world"],
        "ignored",
        result_parsing_func=lambda raw: {"a": 1},
        generation_configs={"system_instruction": "be brief", "temperature": 0.2},
    )
    assert out["parsed_response"] == {"a": 1}
    assert sent[0]["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hello\n\nworld"},
    ]
    assert sent[0]["temperature"] == 0.2
    assert ds.spent == pytest.approx(1000 * 0.30e-6 + 500 * 1.20e-6)


def test_budget_stops_further_calls(tmp_path):
    ds, _ = make([answer("x", prompt=10_000_000)], tmp_path, budget=1.0)
    ds.call_text("first", check_parsed_response_not_none=False)
    with pytest.raises(backend.BudgetExceeded):
        ds.call_text("second")


def test_search_tool_request_is_refused(tmp_path):
    ds, _ = make([], tmp_path)
    with pytest.raises(ValueError, match="no Google Search tool"):
        ds.call_contents(["q"], generation_configs={"tools": ["search"]})


def test_truncated_reply_fails_loud(tmp_path):
    ds, _ = make([answer("cut", finish="length")], tmp_path)
    with pytest.raises(RuntimeError, match="max_tokens"):
        ds.call_text("long")


def test_busy_server_is_retried(tmp_path):
    busy = SimpleNamespace(status_code=503, json=dict, text="busy")
    ds, sent = make([busy, answer("ok")], tmp_path)
    assert ds.call_text("q", check_parsed_response_not_none=False)["raw_response"] == "ok"
    assert len(sent) == 2


def test_default_parser_reads_a_json_block_like_the_gemini_path(tmp_path):
    ds, _ = make([answer('plan:\n```json\n{"queries": ["a"]}\n```')], tmp_path)
    assert ds.call_contents(["q"])["parsed_response"] == {"queries": ["a"]}
