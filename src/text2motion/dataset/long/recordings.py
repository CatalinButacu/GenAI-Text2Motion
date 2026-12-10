from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from text2motion.dataset.long.builders import LabeledRecording
from text2motion.dataset.registry.validate import LEGAL_LIST
from text2motion.dataset.sources.amass.trim import head_trim_frames
from text2motion.dataset.sources.babel.labels import annotation_labels, read_sequences
from text2motion.dataset.sources.base import HML3D_FPS

CLIP_TABLE = "babel_clips.csv"
LENGTHS_FILE = "clip_lengths.json"
FEATURES_FOLDER = "new_joint_vecs"


############################################################
#       ClipSpan
############################################################
@dataclass(frozen=True)
class ClipSpan:
    name: str
    sid: int
    source_path: str
    start: int
    length: int

    @property
    def end(self) -> int:
        return self.start + self.length


############################################################
#       RecordingRun
############################################################
@dataclass(frozen=True)
class RecordingRun:
    sid: int
    source_path: str
    start: int
    pieces: tuple[tuple[str, int, int], ...]

    @property
    def frames(self) -> int:
        return sum(count for _, _, count in self.pieces)

    @property
    def end(self) -> int:
        return self.start + self.frames


def legal_names(view: Path) -> frozenset[str]:
    lines = (view / LEGAL_LIST).read_text(encoding="utf-8").split()
    return frozenset(name for name in lines if not name.startswith("M"))


def clip_spans(table: Path, view: Path) -> dict[int, list[ClipSpan]]:
    legal = legal_names(view)
    lengths = json.loads((view / LENGTHS_FILE).read_text(encoding="utf-8"))
    spans: dict[int, list[ClipSpan]] = defaultdict(list)
    with table.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            name = row["new_name"]
            if name not in legal:
                continue
            if name not in lengths:
                raise KeyError(f"legal clip {name} has no length in {view / LENGTHS_FILE}")
            span = ClipSpan(
                name, int(row["sid"]), row["source_path"], int(row["start_frame"]), lengths[name][0]
            )
            spans[span.sid].append(span)
    return dict(spans)


def closed_run(pieces: list[tuple[ClipSpan, int]], end: int) -> RecordingRun:
    bounds = [first for _, first in pieces[1:]] + [end]
    parts = tuple(
        (span.name, first - span.start, last - first)
        for (span, first), last in zip(pieces, bounds, strict=True)
    )
    head = pieces[0][0]
    return RecordingRun(head.sid, head.source_path, pieces[0][1], parts)


def planned_runs(spans: list[ClipSpan]) -> list[RecordingRun]:
    runs: list[RecordingRun] = []
    pieces: list[tuple[ClipSpan, int]] = []
    end = 0
    for span in sorted(spans, key=lambda s: (s.start, -s.end)):
        if pieces and span.start > end:
            runs.append(closed_run(pieces, end))
            pieces = []
        if not pieces:
            pieces, end = [(span, span.start)], span.end
        elif span.end > end:
            switch = (span.start + end) // 2
            pieces = [piece for piece in pieces if piece[1] < switch] + [(span, switch)]
            end = span.end
    if pieces:
        runs.append(closed_run(pieces, end))
    return runs


def run_features(run: RecordingRun, features: Path) -> np.ndarray:
    parts = []
    for name, offset, count in run.pieces:
        clip = np.load(features / f"{name}.npy")
        if len(clip) < offset + count:
            raise ValueError(f"{name} has {len(clip)} frames, the run needs {offset + count}")
        parts.append(clip[offset : offset + count])
    return np.concatenate(parts)


def run_labels(record: dict[str, Any], run: RecordingRun) -> tuple[tuple[int, int, str], ...]:
    if not record["annotations"]:
        raise ValueError(f"BABEL sequence {run.sid} has no frame annotation")
    trim = head_trim_frames(run.source_path, HML3D_FPS) / HML3D_FPS
    found = set()
    for label in annotation_labels(record, record["annotations"][0]):
        if not label.is_action:
            continue
        start = max(round((label.start - trim) * HML3D_FPS), run.start)
        end = min(round((label.end - trim) * HML3D_FPS), run.end)
        if end > start:
            found.add((start - run.start, end - run.start, label.text))
    return tuple(sorted(found))


############################################################
#       BabelLongSource
############################################################
@dataclass(frozen=True)
class BabelLongSource:
    view: Path
    table: Path
    raw_root: Path
    min_frames: int = 1

    def runs(self) -> list[RecordingRun]:
        spans = clip_spans(self.table, self.view)
        runs = [run for sid in sorted(spans) for run in planned_runs(spans[sid])]
        return [run for run in runs if run.frames >= self.min_frames]

    def recordings(self) -> tuple[LabeledRecording, ...]:
        sequences = read_sequences(self.raw_root)
        chosen = []
        for run in self.runs():
            labels = run_labels(sequences[run.sid], run)
            if labels:
                features = run_features(run, self.view / FEATURES_FOLDER)
                chosen.append(LabeledRecording(features, labels))
        return tuple(chosen)


def timed_frames(labels: list[list], fps: int, frames: int) -> tuple[tuple[int, int, str], ...]:
    found = set()
    for start, end, text in labels:
        first, last = max(round(start * fps), 0), min(round(end * fps), frames)
        if last > first:
            found.add((first, last, str(text)))
    return tuple(sorted(found))


############################################################
#       WholeLongSource
############################################################
@dataclass(frozen=True)
class WholeLongSource:
    view: Path
    labels: Path
    fps: int
    min_frames: int = 1

    def __post_init__(self) -> None:
        if self.fps <= 0 or self.min_frames <= 0:
            raise ValueError(
                f"fps and min_frames must be positive, got {self.fps}, {self.min_frames}"
            )

    def recordings(self) -> tuple[LabeledRecording, ...]:
        timed = json.loads(self.labels.read_text(encoding="utf-8"))
        chosen = []
        for name in sorted(legal_names(self.view)):
            if name not in timed:
                raise KeyError(f"{name} is legal in {self.view} but has no labels in {self.labels}")
            features = np.load(self.view / FEATURES_FOLDER / f"{name}.npy")
            labels = timed_frames(timed[name], self.fps, len(features))
            if len(features) >= self.min_frames and labels:
                chosen.append(LabeledRecording(features, labels))
        return tuple(chosen)
