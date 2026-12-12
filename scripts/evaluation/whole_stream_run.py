from __future__ import annotations

import logging
import time
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from scripts.evaluation.long_stream_timeline import (
    TimelineEntry,
    body_health,
    fixed_length_sampling,
    text_schedule,
    timeline_generate,
)
from scripts.evaluation.whole_stream_data import (
    Bucket,
    HeldOutRecording,
    bucket_windows,
    check_bucket_counts,
    late_mean_fid,
    token_runs,
)
from scripts.qa.long_stream_probe import STATISTIC_KEYS, MemoryPolicy

from text2motion.evaluation.metrics import fid, motion_quality_metrics
from text2motion.generation.contracts import SamplingConfig, StudioSamplingConfig
from text2motion.generation.model.decode_step import CapturedDecodeStep
from text2motion.generation.model.sampling import seeded_sampling_uniforms
from text2motion.generation.model.streaming.decoding import (
    project_text,
    sample_step,
    start_decoding,
)
from text2motion.motion.recovery import recover_skeleton
from text2motion.motion.representation import DIM, FPS

logger = logging.getLogger(__name__)
PER_TOKEN = "per_token"
AT_REANCHORS = "at_reanchors"


@dataclass(frozen=True)
class WholeSetup:
    recordings: tuple[HeldOutRecording, ...]
    buckets: tuple[Bucket, ...]
    window_frames: int
    samples: int
    sampling: StudioSamplingConfig
    reference: dict[str, dict]


def text_follow(policy: MemoryPolicy, per_step_text: bool) -> str:
    if policy.anchor_every:
        return AT_REANCHORS
    if not per_step_text:
        raise ValueError(
            f"{policy.name} cannot follow a label timeline: the generator has no per_step_text "
            "and the policy never re-anchors; choose a re-anchoring policy"
        )
    return PER_TOKEN


def stream_seeds(samples: int) -> list[int]:
    return [zlib.crc32(f"2026:timeline:{stream}".encode()) for stream in range(samples)]


def swap_text(step, vector: torch.Tensor) -> None:
    if isinstance(step, CapturedDecodeStep):
        step.load_text_vector(vector)
    else:
        step.text_vector = vector


def per_token_indices(
    model, schedule: Callable, total: int, config: SamplingConfig, uniforms
) -> torch.Tensor:
    guided = config.cfg_scale != 1.0
    first = schedule(0)
    prefix, vector = project_text(model, first, guided)
    model.check_stream_budget(total, prefix.size(1), uniforms)
    logits, step = start_decoding(model, [], prefix, vector, prefix.size(0), first.device)
    chosen = []
    for index in range(total):
        tokens = sample_step(model, logits, config, uniforms, index)
        chosen.append(tokens)
        if index + 1 < total:
            swap_text(step, project_text(model, schedule(index + 1), guided)[1])
            logits = step(torch.cat([tokens, tokens], dim=0) if guided else tokens)
    return torch.stack(chosen, dim=1)


def decoded_streams(pipeline, resources, indices: torch.Tensor) -> list[np.ndarray]:
    array = pipeline.tokenizer.network.decode(indices).cpu().numpy()
    expected = (indices.size(0), indices.size(1) * pipeline.downsample, DIM)
    if array.shape != expected or not np.isfinite(array).all():
        raise RuntimeError(f"expected finite motion {expected}, got {array.shape}")
    return [np.asarray(resources.denormalize(clip)) for clip in array]


def per_token_streams(pipeline, resources, runs, samples: int, sampling) -> list[np.ndarray]:
    model = pipeline.token_generator
    counts = [count for _, count in runs]
    conditions = [pipeline.text_encoder([text] * samples) for text, _ in runs]
    uniforms = seeded_sampling_uniforms(
        stream_seeds(samples), sum(counts), model.cfg.num_codebooks, resources.device
    )
    indices = per_token_indices(
        model,
        text_schedule(conditions, counts),
        sum(counts),
        fixed_length_sampling(sampling),
        uniforms,
    )
    return decoded_streams(pipeline, resources, indices)


def recording_streams(policy, pipeline, resources, recording, setup: WholeSetup) -> list:
    tokens = len(recording.features) // pipeline.downsample
    runs = token_runs(recording.timeline, tokens, pipeline.downsample, len(recording.features))
    if not policy.anchor_every:
        return per_token_streams(pipeline, resources, runs, setup.samples, setup.sampling)
    seconds = [count * pipeline.downsample / FPS for _, count in runs]
    entries = [TimelineEntry(text, value) for (text, _), value in zip(runs, seconds, strict=True)]
    args = SimpleNamespace(prompts=setup.samples, batch_size=setup.samples, timeline=entries)
    counts = [count for _, count in runs]
    return timeline_generate(pipeline, resources, args, counts, policy, setup.sampling)


def window_health(windows: Sequence[np.ndarray]) -> dict:
    joints = [recover_skeleton(window) for window in windows]
    statistics = [motion_quality_metrics(j) for j in joints]
    means = {key: float(np.mean([s[key] for s in statistics])) for key in STATISTIC_KEYS}
    return {**body_health(joints), **means}


def real_clips(recordings: Sequence[HeldOutRecording], downsample: int) -> list[np.ndarray]:
    return [r.features[: len(r.features) // downsample * downsample] for r in recordings]


def reference(
    evaluator, recordings, chosen: Sequence[Bucket], window_frames: int, downsample: int
) -> dict[str, dict]:
    windows = bucket_windows(real_clips(recordings, downsample), window_frames, chosen)
    check_bucket_counts({label: len(found) for label, found in windows.items()})
    return {
        label: {
            "embeddings": evaluator.compute_motion_embeddings(found),
            "health": window_health(found),
            "windows": len(found),
        }
        for label, found in windows.items()
    }


def score_streams(evaluator, streams: list[np.ndarray], setup: WholeSetup) -> list[dict]:
    windows = bucket_windows(streams, setup.window_frames, setup.buckets)
    rows = []
    for bucket in setup.buckets:
        found, real = windows[bucket.label], setup.reference[bucket.label]
        generated = evaluator.compute_motion_embeddings(found)
        row = {"bucket": bucket.label, "start_seconds": bucket.start_seconds}
        row.update(real_windows=real["windows"], generated_windows=len(found))
        row["fid"] = float(fid(real["embeddings"], generated, warn_rank_deficient=False))
        rows.append({**row, **window_health(found)})
        logger.info("%s: FID %.3f over %s windows", bucket.label, row["fid"], len(found))
    return rows


def run_policy(policy, pipeline, evaluator, setup: WholeSetup, per_step_text: bool) -> dict:
    follow = text_follow(policy, per_step_text)
    started, streams = time.perf_counter(), []
    for recording in setup.recordings:
        streams.extend(recording_streams(policy, pipeline, evaluator.resources, recording, setup))
        logger.info("%s: streamed %s (%.1f s)", policy.name, recording.name, recording.seconds)
    seconds = time.perf_counter() - started
    tokens = sum(len(r.features) // pipeline.downsample for r in setup.recordings)
    rows = score_streams(evaluator, streams, setup)
    return {
        "text_follow": follow,
        "buckets": rows,
        "mean_fid_from_10s": late_mean_fid(rows),
        "generate_seconds": seconds,
        "ms_per_batch_token": seconds * 1000 / tokens,
    }
