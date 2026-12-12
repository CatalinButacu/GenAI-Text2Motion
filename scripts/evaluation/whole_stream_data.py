from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from types import MappingProxyType

import numpy as np

from text2motion.dataset.long.recordings import FEATURES_FOLDER, timed_frames
from text2motion.dataset.registry.validate import TEST_LIST, VAL_LIST
from text2motion.generation.timeline import Timeline, token_segments
from text2motion.motion.representation import DIM, FPS

SPLIT_LISTS = MappingProxyType({"val": VAL_LIST, "test": TEST_LIST})
BUCKET_EDGES = (0.0, 10.0, 30.0, 60.0)
SELECT_FROM_SECONDS = 10.0
MIN_BUCKET_WINDOWS = 2
MIRROR_PREFIX = "M"


@dataclass(frozen=True)
class HeldOutRecording:
    name: str
    features: np.ndarray
    timeline: Timeline

    @property
    def seconds(self) -> float:
        return len(self.features) / FPS


@dataclass(frozen=True)
class Bucket:
    label: str
    start_seconds: float
    end_seconds: float

    def holds(self, seconds: float) -> bool:
        return self.start_seconds <= seconds < self.end_seconds


def buckets(edges: Sequence[float] = BUCKET_EDGES) -> tuple[Bucket, ...]:
    if len(edges) < 1 or edges[0] != 0 or any(b <= a for a, b in pairwise(edges)):
        raise ValueError(f"bucket edges must start at 0 and rise strictly, got {list(edges)}")
    ends = [*edges[1:], math.inf]
    return tuple(
        Bucket(f"{a:g}-{b:g}s" if math.isfinite(b) else f"{a:g}s+", float(a), float(b))
        for a, b in zip(edges, ends, strict=True)
    )


def check_window_edges(edges: Sequence[float], window_frames: int) -> None:
    for edge in edges:
        frames = edge * FPS
        if not math.isclose(frames % window_frames, 0) or not float(frames).is_integer():
            raise ValueError(
                f"bucket edge {edge} s is {frames} frames, not a multiple of the "
                f"{window_frames}-frame scoring window"
            )


def held_out_names(view: Path, split: str) -> list[str]:
    if split not in SPLIT_LISTS:
        raise ValueError(f"unknown split {split!r}; known: {sorted(SPLIT_LISTS)}")
    path = view / SPLIT_LISTS[split]
    if not path.is_file():
        raise FileNotFoundError(f"split list not found: {path}")
    names = path.read_text(encoding="utf-8").split()
    return sorted(name for name in names if not name.startswith(MIRROR_PREFIX))


def load_recordings(
    view: Path, labels: Path, split: str, min_seconds: float
) -> tuple[HeldOutRecording, ...]:
    if not math.isfinite(min_seconds) or min_seconds <= 0:
        raise ValueError(f"min_seconds must be positive, got {min_seconds}")
    if not labels.is_file():
        raise FileNotFoundError(f"labels file not found: {labels}")
    timed = json.loads(labels.read_text(encoding="utf-8"))
    chosen = []
    for name in held_out_names(view, split):
        features = np.load(view / FEATURES_FOLDER / f"{name}.npy")
        if features.ndim != 2 or features.shape[1] != DIM:
            raise ValueError(f"{name}: expected (frames, {DIM}) features, got {features.shape}")
        if len(features) < min_seconds * FPS:
            continue
        if not timed.get(name):
            raise KeyError(f"held-out recording {name} has no labels in {labels}")
        chosen.append(
            HeldOutRecording(name, features, timed_frames(timed[name], FPS, len(features)))
        )
    if not chosen:
        raise ValueError(f"no {split} recording in {view} reaches {min_seconds} s")
    return tuple(chosen)


def token_runs(
    timeline: Timeline, token_count: int, downsample: int, frame_count: int
) -> tuple[tuple[str, int], ...]:
    segments = token_segments(timeline, token_count, downsample, frame_count)
    runs: list[tuple[str, int]] = []
    for index in segments:
        text = timeline[index][2]
        if runs and runs[-1][0] == text:
            runs[-1] = (text, runs[-1][1] + 1)
        else:
            runs.append((text, 1))
    return tuple(runs)


def window_buckets(
    frame_count: int, window_frames: int, chosen: Sequence[Bucket]
) -> dict[str, list[int]]:
    if window_frames < 1:
        raise ValueError(f"window_frames must be positive, got {window_frames}")
    starts: dict[str, list[int]] = {bucket.label: [] for bucket in chosen}
    for start in range(0, frame_count - window_frames + 1, window_frames):
        for bucket in chosen:
            if bucket.holds(start / FPS):
                starts[bucket.label].append(start)
    return starts


def bucket_windows(
    clips: Sequence[np.ndarray], window_frames: int, chosen: Sequence[Bucket]
) -> dict[str, list[np.ndarray]]:
    windows: dict[str, list[np.ndarray]] = {bucket.label: [] for bucket in chosen}
    for clip in clips:
        for label, starts in window_buckets(len(clip), window_frames, chosen).items():
            windows[label].extend(clip[start : start + window_frames] for start in starts)
    return windows


def check_bucket_counts(counts: Mapping[str, int]) -> None:
    thin = {label: count for label, count in counts.items() if count < MIN_BUCKET_WINDOWS}
    if thin:
        raise ValueError(
            f"buckets {thin} hold fewer than {MIN_BUCKET_WINDOWS} real windows; "
            "lower --min_seconds or change the bucket edges"
        )


def late_mean_fid(rows: Sequence[Mapping], from_seconds: float = SELECT_FROM_SECONDS) -> float:
    late = [row["fid"] for row in rows if row["start_seconds"] >= from_seconds]
    if not late:
        raise ValueError(f"no bucket starts at or after {from_seconds} s")
    return float(np.mean(late))


def select_checkpoint(scores: Mapping[str, float]) -> dict:
    if not scores:
        raise ValueError("selection needs at least one scored checkpoint")
    bad = {name: value for name, value in scores.items() if not math.isfinite(value)}
    if bad:
        raise ValueError(f"non-finite selection scores: {bad}")
    best = min(sorted(scores), key=lambda name: scores[name])
    return {"checkpoint": best, "mean_fid_from_10s": scores[best]}
