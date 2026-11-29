from __future__ import annotations

import numpy as np

from text2motion.evaluation.contracts import GenerationEvaluationSet
from text2motion.evaluation.metrics import (
    ACCELERATION_LIMIT_M_PER_FRAME2,
    FEET,
    TELEPORT_M_PER_FRAME,
    motion_quality_metrics,
)
from text2motion.motion.recovery import recover_skeleton
from text2motion.motion.representation import FPS

ACCELERATION_LIMIT_M_PER_S2 = ACCELERATION_LIMIT_M_PER_FRAME2 * FPS**2
TELEPORT_M_PER_S = TELEPORT_M_PER_FRAME * FPS
COMMON_PREFIX = f"quality_{FPS}fps_"
NATIVE_PREFIX = "quality_native_"


def native_rate_quality(joints: np.ndarray, fps: int) -> dict[str, float]:
    if fps <= 0:
        raise ValueError(f"the frame rate must be positive, got {fps}")
    velocity = np.diff(joints, axis=0) * fps
    acceleration = np.linalg.norm(np.diff(joints, n=2, axis=0), axis=-1) * fps**2
    jerk = np.linalg.norm(np.diff(joints, n=3, axis=0), axis=-1) * fps**3
    root_speed = np.linalg.norm(velocity[:, 0, [0, 2]], axis=-1)
    lowest = joints[:, FEET, 1].min(axis=-1)
    grounded = joints[:, FEET, 1] < np.percentile(lowest, 5) + 0.05
    foot_speed = np.linalg.norm(velocity[:, FEET][..., [0, 2]], axis=-1)
    skate = (foot_speed * grounded[1:]).sum() / max(1, grounded[1:].sum())
    return {
        "mean_acceleration_m_per_s2": float(acceleration.mean()),
        "p99_acceleration_m_per_s2": float(np.percentile(acceleration, 99)),
        "mean_jerk_m_per_s3": float(jerk.mean()),
        "frames_over_acceleration_limit_pct": float(
            (acceleration.max(axis=-1) > ACCELERATION_LIMIT_M_PER_S2).mean() * 100
        ),
        "root_teleports": float((root_speed > TELEPORT_M_PER_S).sum()),
        "foot_skate_m_per_s": float(skate),
    }


def mean_by_key(rows: list[dict[str, float]], prefix: str) -> dict[str, float]:
    return {f"{prefix}{key}": float(np.mean([row[key] for row in rows])) for key in rows[0]}


def clip_quality(features: list[np.ndarray], fps: int, prefix: str = "") -> dict[str, float]:
    if not features:
        raise ValueError("motion quality needs at least one clip")
    joints = [recover_skeleton(feature) for feature in features]
    common = mean_by_key([motion_quality_metrics(clip, fps) for clip in joints], COMMON_PREFIX)
    native = mean_by_key([native_rate_quality(clip, fps) for clip in joints], NATIVE_PREFIX)
    rows = {**common, **native, f"{NATIVE_PREFIX}fps": float(fps)}
    return {f"{prefix}{key}": value for key, value in rows.items()}


def set_quality(split: GenerationEvaluationSet, fps: int) -> dict[str, float]:
    return {
        **clip_quality(split.generated, fps),
        **clip_quality(split.reference, fps, "reference_"),
    }
