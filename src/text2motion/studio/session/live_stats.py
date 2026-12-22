from __future__ import annotations

from collections import deque
from types import MappingProxyType

HISTORY = 300
PLOTS = MappingProxyType(
    {
        "chunk_ms": "chunk ms",
        "ms_per_token": "ms per token",
        "state_mb": "model state MB",
        "gpu_allocated_mb": "GPU allocated MB",
    }
)


############################################################
#       LiveStatsHistory
############################################################
class LiveStatsHistory:
    def __init__(self) -> None:
        self.latest: dict | None = None
        self.series: dict[str, deque[float]] = {key: deque(maxlen=HISTORY) for key in PLOTS}

    def clear(self) -> None:
        self.latest = None
        for values in self.series.values():
            values.clear()

    def record(self, live: dict) -> None:
        self.latest = {**live, "state_mb": live["state_bytes"] / 1e6}
        for key, values in self.series.items():
            values.append(float(self.latest[key]))


def model_lines(hello: dict) -> list[str]:
    facts = hello.get("model")
    if not facts:
        return [f"{hello.get('backbone')} (the service sent no model facts)"]
    policy = (
        "continuous history"
        if facts["anchor_every"] == 0
        else f"re-anchor every {facts['anchor_every']} tokens over {facts['anchor_context']}"
    )
    return [
        f"{hello['backbone']}: {facts['parameters'] / 1e6:.2f}M parameters, "
        f"{facts['layers']} layers x {facts['d_model']}, {facts['position']} positions",
        f"tokens: {facts['codebooks']} codes of {facts['codebook_size']}, "
        f"{facts['fps']} fps, device {hello.get('device')}",
        f"memory policy: {policy}",
    ]


def stream_lines(live: dict) -> list[str]:
    return [
        f"tokens {live['tokens']}   motion {live['stream_s']:.1f} s   wall {live['elapsed_s']:.1f} s"
        f"   ({live['realtime_factor']:.2f}x real time)",
        f"first chunk {live['first_chunk_ms']:.0f} ms   last chunk {live['chunk_ms']:.0f} ms"
        f" for {live['chunk_budget_ms']:.0f} ms of motion",
        f"generate {live['chunk_generate_ms']:.0f} ms per chunk, {live['ms_per_token']:.1f} ms per token",
        f"model state {live['state_mb']:.3f} MB (peak {live['peak_state_bytes'] / 1e6:.3f} MB)"
        f"   cached tokens {live['cache_tokens']}",
        f"GPU {live['gpu_allocated_mb']:.0f} MB allocated, {live['gpu_peak_mb']:.0f} peak,"
        f" {live['gpu_reserved_mb']:.0f} reserved   host {live['host_rss_mb']:.0f} MB",
    ]
