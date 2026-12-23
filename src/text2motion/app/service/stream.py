from __future__ import annotations

import select
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from text2motion.app.service.pipeline import LoadedInferencePipeline
from text2motion.app.service.protocol import MotionStreamProtocol
from text2motion.app.service.stats import process_memory_gb
from text2motion.app.service.steering import StreamSteering
from text2motion.evaluation.benchmark import streaming_state_size_bytes
from text2motion.generation.contracts import SamplingConfig, StreamAnchors
from text2motion.generation.model.streaming.loop import stream_decodable
from text2motion.motion.recovery import StreamingSkeletonRecovery


############################################################
#       StreamRun
############################################################
@dataclass
class StreamRun:
    pipeline: LoadedInferencePipeline
    on_cuda: bool
    started: float
    recovery: StreamingSkeletonRecovery = field(default_factory=StreamingSkeletonRecovery)
    timing: dict = field(
        default_factory=lambda: {"generate": 0.0, "send": 0.0, "paced": 0.0, "tokens": 0}
    )
    frames: int = 0
    cancelled: bool = False
    encode_seconds: float = 0.0
    state_bytes: int = 0
    peak_state_bytes: int = 0
    cache_tokens: int = 0
    last_chunk: tuple[float, float, int, int] = (0.0, 0.0, 0, 0)

    def note_state(self, state: list) -> None:
        self.state_bytes = streaming_state_size_bytes(state)
        self.peak_state_bytes = max(self.peak_state_bytes, self.state_bytes)
        self.cache_tokens = cached_tokens(state)

    def state_report(self) -> dict[str, int]:
        return {"state_bytes": self.state_bytes, "peak_state_bytes": self.peak_state_bytes}


def pending_request(sock: socket.socket, io) -> dict | None:
    readable, _, _ = select.select([sock], [], [], 0)
    if not readable:
        return None
    return MotionStreamProtocol.recv_json(io)


def synchronize_cuda(on_cuda: bool) -> None:
    if on_cuda:
        torch.cuda.synchronize()


def timed_tokens(token_source, run: StreamRun, policy: dict):
    timing, on_cuda = run.timing, run.on_cuda
    token_seconds = run.pipeline.downsample / run.pipeline.fps
    while True:
        wait_for_token_slot(run, policy, token_seconds)
        token_started = time.perf_counter()
        tokens = next(token_source, None)
        synchronize_cuda(on_cuda)
        timing["generate"] += time.perf_counter() - token_started
        if tokens is None:
            return
        timing["tokens"] += 1
        yield tokens


def start_stream(pipeline: LoadedInferencePipeline, run: StreamRun, request: dict):
    encode_started = time.perf_counter()
    text_emb = pipeline.generator.text_encoder([request["prompt"]]).to(pipeline.device)
    synchronize_cuda(run.on_cuda)
    run.encode_seconds = time.perf_counter() - encode_started
    steering = StreamSteering(pipeline.anchor_every, pipeline.downsample, text_emb)
    token_source = stream_decodable(
        pipeline.generator.token_generator,
        pipeline.decoder.tokenizer,
        text_emb,
        int(request["steps"]),
        sampling=SamplingConfig(
            temperature=float(request["temperature"]),
            top_p=float(request["top_p"]),
            cfg_scale=float(request["cfg_scale"]),
            stop_at_end=False,
            drawn_codes=pipeline.drawn_codes,
        ),
        anchors=StreamAnchors(
            every=pipeline.anchor_every,
            context=pipeline.anchor_context,
            text_at=steering.text_at if pipeline.anchor_every else None,
        ),
        on_state=run.note_state,
    )
    return steering, token_source


def inference_record(
    pipeline: LoadedInferencePipeline,
    policy: dict[str, object],
    request: dict,
    run: StreamRun,
    stats: dict,
) -> dict:
    return {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "prompt": request["prompt"],
        "backbone": pipeline.backbone,
        "checkpoint": pipeline.checkpoint,
        "identity": pipeline.identity,
        "policy": policy,
        "device": pipeline.device,
        "cancelled": run.cancelled,
        "requested_steps": int(request["steps"]),
        "cfg_scale": float(request["cfg_scale"]),
        **stats,
    }


def send_no_model_error(io) -> None:
    MotionStreamProtocol.send_json(
        io,
        {
            "type": "error",
            "message": "no model loaded -- the last load failed and freed the previous "
            "one; pick a model and press Load model again",
        },
    )


def send_failure(io, exc: Exception) -> None:
    MotionStreamProtocol.send_json(io, {"type": "error", "message": f"{type(exc).__name__}: {exc}"})


RELEASE_FILE_KEYS = ("config", "ckpt", "tokenizer_ckpt")


def reject_missing_release(io, request: dict) -> bool:
    missing = [
        str(request[key]) for key in RELEASE_FILE_KEYS if not Path(str(request[key])).is_file()
    ]
    if missing:
        send_failure(
            io, FileNotFoundError(f"missing files {missing}; the loaded model is unchanged")
        )
    return bool(missing)


def wait_for_token_slot(run: StreamRun, policy: dict, token_seconds: float) -> None:
    factor = float(policy.get("max_realtime_factor", 0.0))
    if factor <= 0:
        return
    ahead = run.timing["tokens"] * token_seconds - float(policy.get("lead_seconds", 0.0))
    wait = run.started + max(0.0, ahead) / factor - time.perf_counter()
    if wait > 0:
        time.sleep(wait)
        run.timing["paced"] += wait


def placement_message(yaw: float, run: StreamRun) -> dict:
    return {"type": "placement", "yaw": yaw, "live": live_stats(run, time.perf_counter())}


def cached_tokens(state: list) -> int:
    first = state[0]
    return int(first[0].size(2)) if first is not None and first[0].dim() == 4 else 0


def live_stats(run: StreamRun, now: float) -> dict:
    at, generated, tokens, frames = run.last_chunk
    timing = run.timing
    chunk_generate = timing["generate"] - generated
    elapsed = now - run.started
    run.last_chunk = (now, timing["generate"], timing["tokens"], run.frames)
    return {
        "tokens": timing["tokens"],
        "frames": run.frames,
        "elapsed_s": elapsed,
        "stream_s": run.frames / run.pipeline.fps,
        "realtime_factor": run.frames / run.pipeline.fps / elapsed if elapsed > 0 else 0.0,
        "first_chunk_ms": timing.get("first_chunk", elapsed) * 1e3,
        "chunk_ms": (now - (at or run.started)) * 1e3,
        "chunk_budget_ms": (run.frames - frames) / run.pipeline.fps * 1e3,
        "chunk_generate_ms": chunk_generate * 1e3,
        "ms_per_token": chunk_generate / max(1, timing["tokens"] - tokens) * 1e3,
        "state_bytes": run.state_bytes,
        "peak_state_bytes": run.peak_state_bytes,
        "cache_tokens": run.cache_tokens,
        **memory_mb(run.on_cuda),
    }


def memory_mb(on_cuda: bool) -> dict[str, float]:
    host_rss, _ = process_memory_gb()
    if not on_cuda:
        return {
            "gpu_allocated_mb": 0.0,
            "gpu_peak_mb": 0.0,
            "gpu_reserved_mb": 0.0,
            "host_rss_mb": host_rss * 1e3,
        }
    return {
        "gpu_allocated_mb": torch.cuda.memory_allocated() / 1e6,
        "gpu_peak_mb": torch.cuda.max_memory_allocated() / 1e6,
        "gpu_reserved_mb": torch.cuda.memory_reserved() / 1e6,
        "host_rss_mb": host_rss * 1e3,
    }
