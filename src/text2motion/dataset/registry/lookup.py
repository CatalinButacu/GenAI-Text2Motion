from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

from text2motion.dataset.registry.assign import TRAIN, RecordingRow
from text2motion.dataset.registry.keys import base_clip

RECORDINGS_FILE = "recordings.csv"
CLIPS_FILE = "clips.csv"
PROTOCOLS = ("official", "strict")
RECORDING_FIELDS = ("recording", "person", "datasets", "official", "strict", "train_legal")


def write_registry(
    folder: Path, rows: Iterable[RecordingRow], clips: Iterable[tuple[str, str, str]]
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / RECORDINGS_FILE).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(RECORDING_FIELDS)
        for row in rows:
            writer.writerow(
                [
                    row.recording,
                    row.person,
                    row.datasets,
                    row.official,
                    row.strict,
                    int(row.train_legal),
                ]
            )
    with (folder / CLIPS_FILE).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("dataset", "clip", "recording"))
        writer.writerows(sorted(clips))


############################################################
#       SplitRegistry
############################################################
class SplitRegistry:
    def __init__(self, folder: Path) -> None:
        with (folder / RECORDINGS_FILE).open(encoding="utf-8", newline="") as handle:
            self.recordings = {row["recording"]: row for row in csv.DictReader(handle)}
        with (folder / CLIPS_FILE).open(encoding="utf-8", newline="") as handle:
            self.clips = {
                (row["dataset"], row["clip"]): row["recording"] for row in csv.DictReader(handle)
            }

    def recording_of(self, dataset: str, clip: str) -> str:
        key = (dataset, base_clip(clip))
        if key not in self.clips:
            raise KeyError(f"{dataset} clip {clip} is not in the split registry")
        return self.clips[key]

    def split(self, dataset: str, clip: str, protocol: str) -> str:
        if protocol not in PROTOCOLS:
            raise ValueError(f"protocol must be one of {PROTOCOLS}, got {protocol!r}")
        return self.recordings[self.recording_of(dataset, clip)][protocol]

    def train_legal(self, dataset: str, clip: str) -> bool:
        row = self.recordings[self.recording_of(dataset, clip)]
        return row["official"] == TRAIN and row["strict"] == TRAIN

    def clips_in(self, dataset: str, split: str, protocol: str) -> list[str]:
        return sorted(
            c for (d, c) in self.clips if d == dataset and self.split(d, c, protocol) == split
        )
