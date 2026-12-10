from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from text2motion.dataset.long.contracts import (
    Gluer,
    LongSequence,
    Matcher,
    MotionPiece,
    Segment,
    SegmentKind,
)


@dataclass(frozen=True)
class LabeledRecording:
    features: np.ndarray
    labels: tuple[tuple[int, int, str], ...]


def clipped(segments: list[Segment], length: int) -> tuple[Segment, ...]:
    kept = [s for s in segments if s.start < length]
    return tuple(Segment(s.start, min(s.end, length), s.kind, s.caption) for s in kept)


############################################################
#       GluedTimeline
############################################################
@dataclass(frozen=True)
class GluedTimeline:
    pieces: tuple[MotionPiece, ...] = field(repr=False)
    gluer: Gluer
    matcher: Matcher
    target_frames: int
    name: str = "glued"

    def build(self, rng: np.random.Generator) -> LongSequence:
        if not self.pieces or self.target_frames < 1:
            raise ValueError("a glued timeline needs pieces and a positive target length")
        piece = self.pieces[int(rng.integers(len(self.pieces)))]
        parts, segments, length = (
            [piece.features],
            [Segment(0, len(piece.features), SegmentKind.CLIP, piece.caption)],
            len(piece.features),
        )
        while length < self.target_frames:
            following = self.pieces[self.matcher.next_index(piece.features, rng)]
            bridge = self.gluer.bridge(piece.features, following.features)
            segments.append(Segment(length, length + len(bridge), SegmentKind.SEAM, ""))
            length += len(bridge)
            segments.append(
                Segment(
                    length, length + len(following.features), SegmentKind.CLIP, following.caption
                )
            )
            parts += [bridge, following.features]
            length += len(following.features)
            piece = following
        features = np.concatenate(parts)[: self.target_frames]
        label = f"{self.name}:{self.gluer.name}:{self.matcher.name}"
        return LongSequence(features, clipped(segments, self.target_frames), label)


############################################################
#       RealTimeline
############################################################
@dataclass(frozen=True)
class RealTimeline:
    recordings: tuple[LabeledRecording, ...] = field(repr=False)
    transition_frames: int = 10
    name: str = "real"

    def build(self, rng: np.random.Generator) -> LongSequence:
        if not self.recordings:
            raise ValueError("a real timeline needs labeled recordings")
        recording = self.recordings[int(rng.integers(len(self.recordings)))]
        segments = [Segment(a, b, SegmentKind.CLIP, text) for a, b, text in recording.labels]
        half = self.transition_frames // 2
        for (_, end, _), (start, _, _) in zip(recording.labels, recording.labels[1:], strict=False):
            boundary = (end + start) // 2
            segments.append(
                Segment(max(0, boundary - half), boundary + half, SegmentKind.TRANSITION, "")
            )
        ordered = tuple(sorted(segments, key=lambda s: (s.start, s.end)))
        return LongSequence(recording.features, ordered, self.name)
