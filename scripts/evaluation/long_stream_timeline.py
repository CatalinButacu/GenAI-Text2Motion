from __future__ import annotations

import json
import logging
import math
import time
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scripts.qa.long_stream_probe import STATISTIC_KEYS, MemoryPolicy, paired_change

from text2motion.evaluation.embeddings import compute_guo_text_embeddings
from text2motion.evaluation.metrics import fid, motion_quality_metrics
from text2motion.generation.contracts import SamplingConfig, StreamAnchors, StudioSamplingConfig
from text2motion.generation.model.sampling import seeded_sampling_uniforms
from text2motion.motion.recovery import recover_skeleton
from text2motion.motion.representation import DIM, FPS

logger = logging.getLogger(__name__)
SEGMENT_FRAME_RANGE = (40, 196)
REQUIRED_KEYS = frozenset({"text", "seconds"})
OPTIONAL_KEYS = frozenset({"tokens"})
HALF_WINDOW = FPS // 2
STILL_SPEED = 0.05
TEXT_SKIP_NOTE = "skipped: timeline entries carry no word/POS tokens for the Guo matcher"


@dataclass(frozen=True)
class TimelineEntry:
    text: str
    seconds: float
    tokens: tuple[str, ...] = ()


def segment_frame_count(tokens: int, downsample: int) -> int:
    frames = tokens * downsample
    low, high = SEGMENT_FRAME_RANGE
    if not low <= frames <= high:
        raise ValueError(f"a segment of {tokens} tokens is {frames} frames; need {low}..{high}")
    return frames


def timeline_entry(item, index: int) -> TimelineEntry:
    allowed = REQUIRED_KEYS | OPTIONAL_KEYS
    if not isinstance(item, dict) or not set(item) >= REQUIRED_KEYS or set(item) - allowed:
        raise ValueError(
            f"timeline entry {index}: need keys {sorted(REQUIRED_KEYS)}, "
            f"optional {sorted(OPTIONAL_KEYS)}; got {item!r}"
        )
    text, seconds, tokens = item["text"], item["seconds"], item.get("tokens", [])
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"timeline entry {index}: text must be a non-empty string, got {text!r}")
    number = isinstance(seconds, int | float) and not isinstance(seconds, bool)
    if not number or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"timeline entry {index}: seconds must be positive, got {seconds!r}")
    if not isinstance(tokens, list) or not all(isinstance(t, str) and "/" in t for t in tokens):
        raise ValueError(f"timeline entry {index}: tokens must be a list of word/POS strings")
    return TimelineEntry(text.strip(), float(seconds), tuple(tokens))


def load_timeline(path: Path) -> tuple[TimelineEntry, ...]:
    if not path.is_file():
        raise FileNotFoundError(f"timeline file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or len(data) < 2:
        raise ValueError(f"{path}: the timeline must be a JSON list of at least two entries")
    entries = tuple(timeline_entry(item, index) for index, item in enumerate(data))
    if len({bool(entry.tokens) for entry in entries}) > 1:
        raise ValueError(f"{path}: give word/POS tokens for every entry or for none")
    return entries


def timeline_tokens(entries: Sequence[TimelineEntry], downsample: int) -> tuple[int, ...]:
    counts = []
    for index, entry in enumerate(entries):
        frames = entry.seconds * FPS
        tokens = round(frames / downsample)
        if not math.isclose(tokens * downsample, frames):
            raise ValueError(
                f"timeline entry {index}: {entry.seconds} s is {frames} frames, "
                f"not a whole number of {downsample}-frame tokens"
            )
        segment_frame_count(tokens, downsample)
        counts.append(tokens)
    return tuple(counts)


def switch_tokens(counts: Sequence[int], every: int, *, per_token: bool = False) -> tuple[int, ...]:
    if every < 1 and not per_token:
        raise ValueError(f"a timeline switches text only at re-anchors; anchor_every is {every}")
    every = 1 if per_token else every
    ends = np.cumsum(counts)
    switches = tuple(int(math.ceil(end / every) * every) for end in ends[:-1])
    for index, (switch, end) in enumerate(zip(switches, ends[1:], strict=True)):
        if switch >= end:
            raise ValueError(f"entry {index + 2} ends before its re-anchor at token {switch}")
    return switches


def check_timeline(entries, downsample: int, policies: Sequence[MemoryPolicy]) -> None:
    counts = timeline_tokens(entries, downsample)
    for policy in policies:
        switch_tokens(counts, policy.anchor_every, per_token=not policy.anchor_every)


def text_schedule(conditions: list[torch.Tensor], counts: Sequence[int]) -> Callable:
    ends = np.cumsum(counts)
    return lambda index: conditions[int(np.searchsorted(ends, index, side="right"))]


def fixed_length_sampling(sampling: StudioSamplingConfig) -> SamplingConfig:
    return SamplingConfig(
        temperature=sampling.temperature,
        top_p=sampling.top_p,
        cfg_scale=sampling.cfg_scale,
        stop_at_end=False,
    )


def timeline_generate(pipeline, resources, args, counts, policy, sampling) -> list[np.ndarray]:
    model, total, features = pipeline.token_generator, sum(counts), []
    config, streams = fixed_length_sampling(sampling), args.prompts
    for start in range(0, streams, args.batch_size):
        group = range(start, min(start + args.batch_size, streams))
        conditions = [pipeline.text_encoder([e.text] * len(group)) for e in args.timeline]
        seeds = [zlib.crc32(f"2026:timeline:{stream}".encode()) for stream in group]
        uniforms = seeded_sampling_uniforms(seeds, total, model.cfg.num_codebooks, resources.device)
        anchors = StreamAnchors(
            every=policy.anchor_every,
            context=policy.anchor_context,
            text_at=text_schedule(conditions, counts),
            per_token_text=not policy.anchor_every,
        )
        steps = model.stream_token_indices(
            conditions[0], total, sampling=config, uniforms=uniforms, anchors=anchors
        )
        decoded = pipeline.tokenizer.network.decode(torch.stack(list(steps), dim=1))
        array = decoded.cpu().numpy()
        expected = (len(group), total * pipeline.downsample, DIM)
        if array.shape != expected or not np.isfinite(array).all():
            raise RuntimeError(
                f"{policy.name}: expected finite motion {expected}, got {array.shape}"
            )
        features.extend(np.asarray(resources.denormalize(clip)) for clip in array)
        logger.info("%s: generated %s/%s timeline streams", policy.name, len(features), streams)
    return features


def text_scores(motion: np.ndarray, text: np.ndarray, texts: list[str], index: int) -> dict:
    distances = np.linalg.norm(motion[:, None] - text[None], axis=-1)
    others = [column for column, value in enumerate(texts) if value != texts[index]]
    hits = distances[:, index] < distances[:, others].min(axis=1) if others else None
    return {
        "text_distance": float(distances[:, index].mean()),
        "own_entry_top1": None if hits is None else float(hits.mean()),
    }


def body_health(joints: list[np.ndarray]) -> dict:
    speed = [np.linalg.norm(np.diff(j, axis=0), axis=-1).mean(axis=1) * FPS for j in joints]
    root = [np.linalg.norm(np.diff(j[:, 0, [0, 2]], axis=0), axis=-1) * FPS for j in joints]
    return {
        "joint_speed_m_per_s": float(np.mean([s.mean() for s in speed])),
        "still_share": float(np.mean([(s < STILL_SPEED).mean() for s in speed])),
        "root_speed_m_per_s": float(np.mean([r.mean() for r in root])),
    }


def entry_rows(features, evaluator, entries, frames: Sequence[int], reference, text) -> list:
    rows, starts = [], np.concatenate([[0], np.cumsum(frames)])
    for index, entry in enumerate(entries):
        clips = [clip[starts[index] : starts[index + 1]] for clip in features]
        joints = [recover_skeleton(clip) for clip in clips]
        statistics = [motion_quality_metrics(j) for j in joints]
        motion = evaluator.compute_motion_embeddings(clips)
        row = {"entry": index + 1, "text": entry.text, "seconds_from": starts[index] / FPS}
        row["seconds"] = entry.seconds
        row["fid"] = float(fid(reference(frames[index]), motion, warn_rank_deficient=False))
        row.update({key: float(np.mean([s[key] for s in statistics])) for key in STATISTIC_KEYS})
        row.update(body_health(joints))
        if text is not None:
            row.update(text_scores(motion, text, [e.text for e in entries], index))
        rows.append(row)
        logger.info("entry %s: FID %.3f, jerk %.3f", index + 1, row["fid"], row[STATISTIC_KEYS[2]])
    return rows


def window_contrast(profile: np.ndarray, switches: Sequence[int]) -> dict:
    near = np.zeros(profile.shape[1], dtype=bool)
    for frame in switches:
        near[max(0, frame - HALF_WINDOW) : frame + HALF_WINDOW] = True
    if near.all() or not near.any():
        raise ValueError("transition windows must leave frames inside the segments")
    around, inside = profile[:, near].mean(axis=1), profile[:, ~near].mean(axis=1)
    if inside.mean() <= 0:
        raise ValueError("no motion inside the segments; the transition ratio is undefined")
    return {
        "per_switch": [
            float(profile[:, max(0, f - HALF_WINDOW) : f + HALF_WINDOW].mean()) for f in switches
        ],
        "around_switch": float(around.mean()),
        "inside_segments": float(inside.mean()),
        "ratio": float(around.mean() / inside.mean()),
        "around_minus_inside": paired_change(np.stack([inside, around])),
    }


def transitions(features: list[np.ndarray], switch_frames: Sequence[int]) -> dict:
    joints = [recover_skeleton(clip) for clip in features]
    speed = [np.linalg.norm(np.diff(j, axis=0), axis=-1).mean(axis=1) * FPS for j in joints]
    jerk = [np.linalg.norm(np.diff(j, n=3, axis=0), axis=-1).mean(axis=1) * FPS**3 for j in joints]
    return {
        "window_seconds": 2 * HALF_WINDOW / FPS,
        "switch_seconds": [frame / FPS for frame in switch_frames],
        "joint_speed_m_per_s": window_contrast(np.stack(speed), switch_frames),
        "jerk_m_per_s3": window_contrast(np.stack(jerk), switch_frames),
    }


def entry_text_embeddings(resources, entries) -> np.ndarray | None:
    if not entries[0].tokens:
        return None
    inputs = [resources.build_guo_text_inputs(list(entry.tokens)) for entry in entries]
    return compute_guo_text_embeddings(resources.text_embedder, inputs, resources.device)


def run_timeline(
    policy, args, pipeline, evaluator, sampling: StudioSamplingConfig, reference: Callable
) -> dict:
    counts = timeline_tokens(args.timeline, pipeline.downsample)
    switches = switch_tokens(counts, policy.anchor_every, per_token=not policy.anchor_every)
    started = time.perf_counter()
    features = timeline_generate(pipeline, evaluator.resources, args, counts, policy, sampling)
    seconds = time.perf_counter() - started
    frames = [count * pipeline.downsample for count in counts]
    text = entry_text_embeddings(evaluator.resources, args.timeline)
    return {
        "entries": entry_rows(features, evaluator, args.timeline, frames, reference, text),
        "text_scores": "scored" if text is not None else TEXT_SKIP_NOTE,
        "boundary_tokens": [int(end) for end in np.cumsum(counts)[:-1]],
        "switch_tokens": list(switches),
        "transitions": transitions(features, [t * pipeline.downsample for t in switches]),
        "decode_seconds": seconds,
        "ms_per_token": seconds * 1000 / sum(counts),
    }
