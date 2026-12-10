from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from text2motion.dataset.registry.keys import humman_keys, source_keys


@dataclass(frozen=True)
class ClipRecord:
    dataset: str
    clip: str
    recording: str
    person: str
    source: str
    official: str | None = None


@dataclass(frozen=True)
class SourceInputs:
    hml3d_index: Path = Path("data/HumanML3D_official/index.csv")
    hml3d_splits: Path = Path("data/HumanML3D_120fps")
    motion_only: Path = Path("data/MotionOnly_120fps/provenance.csv")
    humman: Path = Path("data/HuMMan_120fps/provenance.csv")
    babel_index: Path = Path("data/BABEL_120fps/index.csv")
    babel_whole: Path = Path("data/BABELWhole_120fps/whole_recordings.csv")

    def files(self) -> tuple[Path, ...]:
        splits = tuple(self.hml3d_splits / f"{name}.txt" for name in ("train", "val", "test"))
        return (
            self.hml3d_index,
            *splits,
            self.motion_only,
            self.humman,
            self.babel_index,
            self.babel_whole,
        )


def rows_of(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def official_splits(inputs: SourceInputs) -> dict[str, str]:
    split_of = {}
    for split in ("train", "val", "test"):
        for name in (inputs.hml3d_splits / f"{split}.txt").read_text(encoding="utf-8").split():
            split_of[name.removeprefix("M")] = split
    return split_of


def record(
    dataset: str, clip: str, source: str, keys: tuple[str, str], official: str | None = None
) -> ClipRecord:
    return ClipRecord(dataset, clip, keys[0], keys[1], source, official)


def humanml3d_records(inputs: SourceInputs) -> Iterator[ClipRecord]:
    split_of = official_splits(inputs)
    for row in rows_of(inputs.hml3d_index):
        clip = row["new_name"].removesuffix(".npy")
        if clip in split_of:
            yield record(
                "humanml3d",
                clip,
                row["source_path"],
                source_keys(row["source_path"]),
                split_of[clip],
            )


def motion_only_records(inputs: SourceInputs) -> Iterator[ClipRecord]:
    for row in rows_of(inputs.motion_only):
        yield record("motion_only", row["name"], row["pose_file"], source_keys(row["pose_file"]))


def humman_records(inputs: SourceInputs) -> Iterator[ClipRecord]:
    for row in rows_of(inputs.humman):
        yield record("humman", row["name"], row["humman_motion"], humman_keys(row["humman_motion"]))


def babel_records(inputs: SourceInputs) -> Iterator[ClipRecord]:
    for row in rows_of(inputs.babel_index):
        clip = row["new_name"].removesuffix(".npy")
        yield record("babel", clip, row["source_path"], source_keys(row["source_path"]))
    for row in rows_of(inputs.babel_whole):
        yield record(
            "babel_whole", row["new_name"], row["source_path"], source_keys(row["source_path"])
        )


COLLECTORS: Mapping[str, Callable[[SourceInputs], Iterator[ClipRecord]]] = MappingProxyType(
    {
        "humanml3d": humanml3d_records,
        "motion_only": motion_only_records,
        "humman": humman_records,
        "babel": babel_records,
    }
)
VIEW_PREFIXES: Mapping[str, str] = MappingProxyType(
    {
        "HumanML3D_": "humanml3d",
        "MotionOnly_": "motion_only",
        "BABEL_": "babel",
        "BABELWhole_": "babel_whole",
        "HuMMan_": "humman",
    }
)


def view_dataset(view: Path) -> str:
    for prefix, dataset in VIEW_PREFIXES.items():
        if view.name.startswith(prefix):
            return dataset
    raise ValueError(f"{view}: no registry dataset is known for this view; add it to VIEW_PREFIXES")


LABEL_ONLY = frozenset({"babel"})
DISJOINT = (frozenset({"humanml3d", "motion_only"}),)


EXEMPT: Mapping[str, str] = MappingProxyType(
    {
        "amass": "raw AMASS extractor; its recordings enter only through humanml3d and motion_only clips"
    }
)


def collect(inputs: SourceInputs) -> list[ClipRecord]:
    return [item for collector in COLLECTORS.values() for item in collector(inputs)]


def fingerprints(inputs: SourceInputs) -> dict[str, str]:
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs.files()}


@dataclass
class Inventory:
    people: dict[str, str] = field(default_factory=dict)
    datasets: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    official: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))


def inventory(records: list[ClipRecord]) -> Inventory:
    found = Inventory()
    for item in records:
        if found.people.setdefault(item.recording, item.person) != item.person:
            raise ValueError(
                f"{item.recording} belongs to {found.people[item.recording]} and {item.person}"
            )
        found.datasets[item.recording].add(item.dataset)
        if item.official is not None:
            found.official[item.recording].append(item.official)
    return found
