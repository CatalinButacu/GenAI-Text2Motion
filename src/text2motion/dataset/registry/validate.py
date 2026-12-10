from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

from text2motion.dataset.registry.assign import PRECEDENCE, TRAIN, hashed_split
from text2motion.dataset.registry.collect import (
    DISJOINT,
    LABEL_ONLY,
    ClipRecord,
    SourceInputs,
    fingerprints,
)
from text2motion.dataset.registry.keys import base_clip
from text2motion.dataset.registry.lookup import SplitRegistry
from text2motion.dataset.splits.train_access import split_clip_ids

SUMMARY = "summary.json"
LEGAL_LIST, VAL_LIST, TEST_LIST = "train_legal.txt", "val_strict.txt", "test_strict.txt"
FALLBACK_DATASET = "humanml3d"


def alignment_problems(
    sources: Iterable[str], collectors: Iterable[str], exempt: Mapping[str, str]
) -> list[str]:
    covered = set(collectors) | set(exempt)
    missing = sorted(set(sources) - covered)
    unknown = sorted(covered - set(sources))
    problems = [f"source {name} has no registry collector and no exemption" for name in missing]
    problems += [f"registry covers {name}, which is not a registered source" for name in unknown]
    return problems + [
        f"exemption for {n} gives no reason" for n, reason in exempt.items() if not reason.strip()
    ]


def recording_problems(registry: SplitRegistry) -> list[str]:
    problems, strict_of = [], defaultdict(set)
    for name, row in registry.recordings.items():
        for protocol in ("official", "strict"):
            if row[protocol] not in PRECEDENCE:
                problems.append(f"{name}: {protocol} split {row[protocol]!r} is not a split")
        if row["strict"] != hashed_split(row["person"]):
            problems.append(f"{name}: strict split does not match the hash of {row['person']}")
        legal = row["official"] == TRAIN and row["strict"] == TRAIN
        if row["train_legal"] != str(int(legal)):
            problems.append(f"{name}: train_legal {row['train_legal']} disagrees with its splits")
        strict_of[row["person"]].add(row["strict"])
    problems += [
        f"person {p} sits in several strict splits {sorted(s)}"
        for p, s in strict_of.items()
        if len(s) > 1
    ]
    return problems + [
        f"clip {d}/{c} points to unknown recording {r}"
        for (d, c), r in registry.clips.items()
        if r not in registry.recordings
    ]


def coverage_problems(registry: SplitRegistry, records: Iterable[ClipRecord]) -> list[str]:
    problems = []
    for item in records:
        found = registry.clips.get((item.dataset, item.clip))
        if found is None:
            problems.append(
                f"{item.dataset}/{item.clip} from the source index is not in the registry"
            )
        elif found != item.recording:
            problems.append(
                f"{item.dataset}/{item.clip}: registry says {found}, source says {item.recording}"
            )
    return problems


def benchmark_problems(registry: SplitRegistry, official_clips: Mapping[str, str]) -> list[str]:
    problems = []
    for clip, split in official_clips.items():
        if split == TRAIN:
            continue
        row = registry.recordings[registry.recording_of("humanml3d", clip)]
        if PRECEDENCE.index(row["official"]) > PRECEDENCE.index(split):
            problems.append(
                f"humanml3d/{clip} is {split} but its recording is official {row['official']}"
            )
        if row["train_legal"] != "0":
            problems.append(f"humanml3d/{clip} is {split} but its recording is legal for training")
    return problems


def owner(registry: SplitRegistry, dataset: str, clip: str) -> str | None:
    for candidate in (dataset, FALLBACK_DATASET):
        if (candidate, base_clip(clip)) in registry.clips:
            return candidate
    return None


def read_list(view: Path, name: str) -> list[str]:
    path = view / name
    if not path.exists():
        raise FileNotFoundError(f"{path}: run write_registry_lists.py")
    return path.read_text(encoding="utf-8").split()


def view_problems(view: Path, registry: SplitRegistry, dataset: str) -> list[str]:
    legal, val, test = (read_list(view, n) for n in (LEGAL_LIST, VAL_LIST, TEST_LIST))
    train = set(read_list(view, "train.txt"))
    problems = [
        f"{view.name}: {LEGAL_LIST} holds {c}, which is not in train.txt"
        for c in legal
        if c not in train
    ]
    for first, second, label in (
        (legal, val, "legal/val"),
        (legal, test, "legal/test"),
        (val, test, "val/test"),
    ):
        problems += [
            f"{view.name}: {c} is in both {label} lists" for c in sorted(set(first) & set(second))
        ]
    for clip in sorted(set(legal) | set(val) | set(test)):
        found = owner(registry, dataset, clip)
        if found is None:
            problems.append(f"{view.name}: {clip} is not in the registry")
        elif clip in legal and not registry.train_legal(found, clip):
            problems.append(f"{view.name}: {clip} is listed legal but its recording is held out")
    return problems + loader_problems(view, registry, dataset)


def loader_problems(view: Path, registry: SplitRegistry, dataset: str) -> list[str]:
    problems = []
    for clip in split_clip_ids(view, "train", LEGAL_LIST):
        found = owner(registry, dataset, clip)
        if found is None or not registry.train_legal(found, clip):
            problems.append(f"{view.name}: the training loader returns {clip}, which is not legal")
    return problems


def freshness_problems(folder: Path, inputs: SourceInputs) -> list[str]:
    stored = json.loads((folder / SUMMARY).read_text(encoding="utf-8")).get("inputs")
    if not stored:
        return [f"{folder}: summary has no input fingerprints; rebuild the registry"]
    current = fingerprints(inputs)
    return [
        f"{path} changed since the registry was built"
        for path, digest in current.items()
        if stored.get(path) != digest
    ]


def collision_problems(records: Iterable[ClipRecord]) -> list[str]:
    sources = defaultdict(set)
    for item in records:
        sources[(item.dataset, item.recording)].add(item.source.replace("\\", "/").lstrip("./"))
    return [
        f"{d}: recording {r} comes from {len(s)} different files {sorted(s)[:3]}"
        for (d, r), s in sources.items()
        if len(s) > 1
    ]


def join_problems(registry: SplitRegistry) -> list[str]:
    problems = []
    for name, row in registry.recordings.items():
        present = set(row["datasets"].split("+"))
        if present and present <= LABEL_ONLY:
            problems.append(
                f"{name}: only label datasets {sorted(present)} hold it, so its key joins no motion source"
            )
        problems += [
            f"{name}: held by {sorted(pair)}, which must stay disjoint"
            for pair in DISJOINT
            if pair <= present
        ]
    return problems
