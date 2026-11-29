from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from text2motion.dataset.sources.amass.clock import USABLE_STATUS
from text2motion.dataset.sources.amass.reader import amass_capture_key

SUBJECT_EVIDENCE = "subject"
DATASET_EVIDENCE = "dataset"
LABEL_EVIDENCE = "label"


############################################################
#       ClockTables
############################################################
@dataclass(frozen=True)
class ClockTables:
    subjects: Mapping[str, int]
    datasets: Mapping[str, int]


def single_rates(rates: dict[str, set[int]]) -> Mapping[str, int]:
    return MappingProxyType(
        {key: next(iter(found)) for key, found in rates.items() if len(found) == 1}
    )


def capture_folders(path: str) -> tuple[str, str]:
    dataset, subject = amass_capture_key(path).split("/")[:2]
    return dataset, f"{dataset}/{subject}"


def read_clock_tables(clock_csv: Path) -> ClockTables:
    subjects: dict[str, set[int]] = defaultdict(set)
    datasets: dict[str, set[int]] = defaultdict(set)
    with open(clock_csv, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["status"] not in USABLE_STATUS:
                continue
            dataset, folder = capture_folders(row["source_path"])
            subjects[folder].add(int(row["stored_fps"]))
            datasets[dataset].add(int(row["stored_fps"]))
    return ClockTables(single_rates(subjects), single_rates(datasets))


def stored_rate_of(path: str, tables: ClockTables, label_fps: int) -> tuple[int, str]:
    dataset, folder = capture_folders(path)
    if folder in tables.subjects:
        return tables.subjects[folder], SUBJECT_EVIDENCE
    if dataset in tables.datasets:
        return tables.datasets[dataset], DATASET_EVIDENCE
    return label_fps, LABEL_EVIDENCE
