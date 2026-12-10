# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/dataset/build_split_registry.py --out data/splits/registry_v3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from text2motion.dataset.contracts import SOURCE_NAMES
from text2motion.dataset.registry.assign import recording_rows
from text2motion.dataset.registry.collect import (
    COLLECTORS,
    EXEMPT,
    SourceInputs,
    collect,
    fingerprints,
    inventory,
)
from text2motion.dataset.registry.lookup import write_registry
from text2motion.dataset.registry.validate import alignment_problems


def summary(records, rows) -> dict:
    by_recording = {row.recording: row for row in rows}
    legal = Counter(r.dataset for r in records if by_recording[r.recording].train_legal)
    total = Counter(r.dataset for r in records)
    return {
        "recordings": len(rows),
        "people": len({row.person for row in rows}),
        "recordings_by_split": {
            p: dict(Counter(getattr(row, p) for row in rows)) for p in ("official", "strict")
        },
        "train_legal_clips": {d: f"{legal[d]} of {total[d]}" for d in sorted(total)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="one split per recording, shared by every stage")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"{args.out}: registries are versioned; choose a new folder")
    problems = alignment_problems(SOURCE_NAMES, COLLECTORS, EXEMPT)
    if problems:
        raise SystemExit("registry does not cover every source:\n" + "\n".join(problems))
    inputs = SourceInputs()
    records = collect(inputs)
    found = inventory(records)
    rows = recording_rows(found.people, found.datasets, found.official)
    write_registry(args.out, rows, [(r.dataset, r.clip, r.recording) for r in records])
    report = {**summary(records, rows), "inputs": fingerprints(inputs)}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "inputs"}, indent=2))


if __name__ == "__main__":
    main()
