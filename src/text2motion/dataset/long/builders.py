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
        return real_sequence(recording, self.transition_frames, self.name)


def real_sequence(recording: LabeledRecording, transition_frames: int, name: str) -> LongSequence:
    segments = [Segment(a, b, SegmentKind.CLIP, text) for a, b, text in recording.labels]
    half = transition_frames // 2
    for (_, end, _), (start, _, _) in zip(recording.labels, recording.labels[1:], strict=False):
        boundary = (end + start) // 2
        segments.append(
            Segment(max(0, boundary - half), boundary + half, SegmentKind.TRANSITION, "")
        )
    ordered = tuple(sorted(segments, key=lambda s: (s.start, s.end)))
    return LongSequence(recording.features, ordered, name)


def window_starts(
    recordings: tuple[LabeledRecording, ...], window: int, stride: int
) -> tuple[tuple[int, int], ...]:
    if window < 1 or stride < 1:
        raise ValueError(f"window and stride must be positive frame counts, got {window}, {stride}")
    return tuple(
        (index, start)
        for index, recording in enumerate(recordings)
        for start in range(0, len(recording.features) - window + 1, stride)
        if window_labels(recording, start, window)
    )


def window_labels(
    recording: LabeledRecording, start: int, window: int
) -> tuple[tuple[int, int, str], ...]:
    end = start + window
    return tuple(
        (max(first, start) - start, min(last, end) - start, text)
        for first, last, text in recording.labels
        if first < end and last > start
    )


def window_recording(recording: LabeledRecording, start: int, window: int) -> LabeledRecording:
    if start < 0 or start + window > len(recording.features):
        raise ValueError(
            f"window {start}..{start + window} is outside a recording of "
            f"{len(recording.features)} frames"
        )
    features = recording.features[start : start + window]
    return LabeledRecording(features, window_labels(recording, start, window))
