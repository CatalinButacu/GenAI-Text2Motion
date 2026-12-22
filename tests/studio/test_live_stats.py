from types import MappingProxyType

from text2motion.studio.session.live_stats import (
    HISTORY,
    LiveStatsHistory,
    model_lines,
    stream_lines,
)

LIVE = MappingProxyType(
    {
        "tokens": 40,
        "frames": 80,
        "elapsed_s": 3.2,
        "stream_s": 4.0,
        "realtime_factor": 1.25,
        "first_chunk_ms": 310.0,
        "chunk_ms": 41.0,
        "chunk_budget_ms": 400.0,
        "chunk_generate_ms": 80.0,
        "ms_per_token": 20.0,
        "state_bytes": 1_459_200,
        "peak_state_bytes": 1_459_200,
        "cache_tokens": 0,
        "gpu_allocated_mb": 520.0,
        "gpu_peak_mb": 574.0,
        "gpu_reserved_mb": 600.0,
        "host_rss_mb": 2070.0,
    }
)
MODEL = MappingProxyType(
    {
        "parameters": 15_553_480,
        "layers": 15,
        "d_model": 320,
        "position": "rotary",
        "codebooks": 8,
        "codebook_size": 1024,
        "anchor_every": 0,
        "anchor_context": 16,
        "fps": 20,
    }
)
HELLO = MappingProxyType({"backbone": "mamba", "device": "cuda", "model": MODEL})


def test_history_keeps_a_bounded_series_per_plot():
    history = LiveStatsHistory()
    for index in range(HISTORY + 5):
        history.record({**LIVE, "chunk_ms": float(index)})
    assert len(history.series["chunk_ms"]) == HISTORY
    assert history.series["chunk_ms"][-1] == HISTORY + 4
    assert history.latest is not None and history.latest["state_mb"] == 1.4592


def test_clear_forgets_the_previous_stream():
    history = LiveStatsHistory()
    history.record(dict(LIVE))
    history.clear()
    assert history.latest is None
    assert all(len(values) == 0 for values in history.series.values())


def test_model_lines_name_the_model_and_its_memory_policy():
    lines = model_lines(dict(HELLO))
    assert lines[0] == "mamba: 15.55M parameters, 15 layers x 320, rotary positions"
    assert lines[-1] == "memory policy: continuous history"
    windowed = {**HELLO, "model": {**MODEL, "anchor_every": 8}}
    assert model_lines(windowed)[-1] == "memory policy: re-anchor every 8 tokens over 16"


def test_stream_lines_show_state_timing_and_memory():
    history = LiveStatsHistory()
    history.record(dict(LIVE))
    assert history.latest is not None
    text = "\n".join(stream_lines(history.latest))
    assert "model state 1.459 MB" in text
    assert "last chunk 41 ms for 400 ms of motion" in text
    assert "20.0 ms per token" in text
    assert "(1.25x real time)" in text
