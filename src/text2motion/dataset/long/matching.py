from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from text2motion.motion.representation import SLICES

POSE = np.r_[SLICES["ric"], SLICES["rot6d"]]


def pose_vector(frame: np.ndarray) -> np.ndarray:
    return frame[..., POSE]


############################################################
#       RandomNext
############################################################
@dataclass(frozen=True)
class RandomNext:
    count: int
    name: str = "random"

    def next_index(self, current: np.ndarray, rng: np.random.Generator) -> int:
        if self.count < 1:
            raise ValueError("random matching needs at least one piece")
        return int(rng.integers(self.count))


############################################################
#       NearestStart
############################################################
@dataclass(frozen=True)
class NearestStart:
    starts: np.ndarray = field(repr=False)
    candidates: int = 8
    name: str = "nearest"

    def next_index(self, current: np.ndarray, rng: np.random.Generator) -> int:
        if len(self.starts) == 0:
            raise ValueError("nearest matching needs at least one start pose")
        gaps = np.linalg.norm(pose_vector(self.starts) - pose_vector(current[-1]), axis=1)
        pool = np.argsort(gaps)[: max(1, self.candidates)]
        return int(rng.choice(pool))
