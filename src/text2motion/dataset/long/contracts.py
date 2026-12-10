from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import numpy as np


class SegmentKind(StrEnum):
    CLIP = "clip"
    SEAM = "seam"
    TRANSITION = "transition"


############################################################
#       MotionPiece
############################################################
@dataclass(frozen=True)
class MotionPiece:
    features: np.ndarray
    caption: str
    source: str


############################################################
#       Segment
############################################################
@dataclass(frozen=True)
class Segment:
    start: int
    end: int
    kind: SegmentKind
    caption: str


############################################################
#       LongSequence
############################################################
@dataclass(frozen=True)
class LongSequence:
    features: np.ndarray
    segments: tuple[Segment, ...]
    strategy: str

    def seam_frames(self) -> tuple[int, ...]:
        kinds = (SegmentKind.SEAM, SegmentKind.TRANSITION)
        return tuple((s.start + s.end) // 2 for s in self.segments if s.kind in kinds)


class Gluer(Protocol):
    name: str

    def bridge(self, left: np.ndarray, right: np.ndarray) -> np.ndarray: ...


class Matcher(Protocol):
    name: str

    def next_index(self, current: np.ndarray, rng: np.random.Generator) -> int: ...


class SequenceBuilder(Protocol):
    name: str

    def build(self, rng: np.random.Generator) -> LongSequence: ...


class FrameWeighting(Protocol):
    name: str

    def weights(self, sequence: LongSequence) -> np.ndarray: ...
