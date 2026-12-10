from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

TRAIN, VAL, TEST = "train", "val", "test"
SPLIT_SHARES = ((TRAIN, 0.80), (VAL, 0.05), (TEST, 0.15))
PRECEDENCE = (TEST, VAL, TRAIN)
HASH_SEED = "2026"


def hashed_split(key: str, seed: str = HASH_SEED) -> str:
    digest = hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
    position = int(digest[:12], 16) / 16**12
    edge = 0.0
    for split, share in SPLIT_SHARES:
        edge += share
        if position < edge:
            return split
    return SPLIT_SHARES[-1][0]


def strongest(splits: Iterable[str]) -> str:
    present = set(splits)
    unknown = present - set(PRECEDENCE)
    if unknown:
        raise ValueError(f"unknown splits {sorted(unknown)}")
    return next(split for split in PRECEDENCE if split in present)


############################################################
#       RecordingRow
############################################################
@dataclass(frozen=True)
class RecordingRow:
    recording: str
    person: str
    datasets: str
    official: str
    strict: str

    @property
    def train_legal(self) -> bool:
        return self.official == TRAIN and self.strict == TRAIN


def recording_rows(
    people: Mapping[str, str],
    datasets: Mapping[str, set[str]],
    official_clips: Mapping[str, list[str]],
) -> list[RecordingRow]:
    rows = []
    for recording in sorted(people):
        official = strongest(official_clips.get(recording, [TRAIN]))
        person = people[recording]
        rows.append(
            RecordingRow(
                recording,
                person,
                "+".join(sorted(datasets[recording])),
                official,
                hashed_split(person),
            )
        )
    return rows
