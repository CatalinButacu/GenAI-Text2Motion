from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from text2motion.motion.representation import DIM, SLICES

ROOT_VELOCITY = slice(0, 3)


def interpolate(start: np.ndarray, end: np.ndarray, frames: int) -> np.ndarray:
    if frames < 0:
        raise ValueError(f"bridge frames must be >= 0, got {frames}")
    steps = np.arange(1, frames + 1, dtype=np.float32)[:, None] / (frames + 1)
    return (start[None, :] * (1 - steps) + end[None, :] * steps).astype(np.float32)


def rest_pose(starts: np.ndarray) -> np.ndarray:
    if starts.ndim != 2 or starts.shape[1] != DIM or len(starts) == 0:
        raise ValueError(f"rest pose needs start frames of shape (n, {DIM}), got {starts.shape}")
    rest = np.median(starts, axis=0).astype(np.float32)
    rest[ROOT_VELOCITY] = 0.0
    rest[SLICES["vel"]] = 0.0
    rest[SLICES["foot"]] = 1.0
    return rest


############################################################
#       HardCut
############################################################
@dataclass(frozen=True)
class HardCut:
    name: str = "cut"

    def bridge(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return np.zeros((0, left.shape[-1]), dtype=np.float32)


############################################################
#       BlendBridge
############################################################
@dataclass(frozen=True)
class BlendBridge:
    frames: int = 10
    name: str = "blend"

    def bridge(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return interpolate(left[-1], right[0], self.frames)


############################################################
#       RestBridge
############################################################
@dataclass(frozen=True)
class RestBridge:
    rest: np.ndarray = field(repr=False)
    move_frames: int = 10
    hold_frames: int = 10
    name: str = "rest"

    def bridge(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        if self.rest.shape != (left.shape[-1],):
            raise ValueError(
                f"rest pose shape {self.rest.shape} does not fit {left.shape[-1]} features"
            )
        hold = np.repeat(self.rest[None, :], self.hold_frames, axis=0)
        return np.concatenate(
            [
                interpolate(left[-1], self.rest, self.move_frames),
                hold,
                interpolate(self.rest, right[0], self.move_frames),
            ]
        ).astype(np.float32)
