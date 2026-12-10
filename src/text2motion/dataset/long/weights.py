from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from text2motion.dataset.long.contracts import LongSequence, SegmentKind


def marked(sequence: LongSequence, kind: SegmentKind, margin: int, value: float) -> np.ndarray:
    weights = np.ones(len(sequence.features), dtype=np.float32)
    for segment in sequence.segments:
        if segment.kind is kind:
            weights[max(0, segment.start - margin) : segment.end + margin] = value
    return weights


############################################################
#       UniformWeighting
############################################################
@dataclass(frozen=True)
class UniformWeighting:
    name: str = "uniform"

    def weights(self, sequence: LongSequence) -> np.ndarray:
        return np.ones(len(sequence.features), dtype=np.float32)


############################################################
#       SoftSeams
############################################################
@dataclass(frozen=True)
class SoftSeams:
    weight: float = 0.2
    margin: int = 5
    name: str = "soft_seams"

    def weights(self, sequence: LongSequence) -> np.ndarray:
        return marked(sequence, SegmentKind.SEAM, self.margin, self.weight)


############################################################
#       RealTransitions
############################################################
@dataclass(frozen=True)
class RealTransitions:
    weight: float = 2.0
    margin: int = 5
    name: str = "real_transitions"

    def weights(self, sequence: LongSequence) -> np.ndarray:
        return marked(sequence, SegmentKind.TRANSITION, self.margin, self.weight)
