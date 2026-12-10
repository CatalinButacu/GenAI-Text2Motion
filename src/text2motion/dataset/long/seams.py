from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from text2motion.motion.representation import FPS

type Skeleton = Callable[[np.ndarray], np.ndarray]


def jerk_profile(joints: np.ndarray) -> np.ndarray:
    if len(joints) < 4:
        raise ValueError(f"jerk needs at least 4 frames, got {len(joints)}")
    third = np.diff(joints, n=3, axis=0) * FPS**3
    return np.linalg.norm(third, axis=-1).mean(axis=-1)


def window_scores(profile: np.ndarray, centre: int, half: int) -> dict[str, float]:
    low, high = max(0, centre - half), min(len(profile), centre + half)
    if high <= low:
        raise ValueError(f"window around frame {centre} is empty")
    part = profile[low:high]
    return {"peak_jerk": float(part.max()), "area_jerk": float(part.sum() / FPS)}


def seam_scores(
    features: np.ndarray, centres: Sequence[int], half: int, skeleton: Skeleton
) -> list[dict[str, float]]:
    profile = jerk_profile(skeleton(features))
    return [window_scores(profile, centre, half) for centre in centres]


def real_window_scores(
    clips: Sequence[np.ndarray], half: int, skeleton: Skeleton, rng: np.random.Generator
) -> list[dict[str, float]]:
    scores = []
    for clip in clips:
        if len(clip) < 2 * half + 4:
            continue
        profile = jerk_profile(skeleton(clip))
        centre = int(rng.integers(half, len(profile) - half))
        scores.append(window_scores(profile, centre, half))
    if not scores:
        raise ValueError(f"no real clip is long enough for a window of {2 * half} frames")
    return scores
