# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/dataset/validate_split_registry.py --registry data/splits/registry_v3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from text2motion.dataset.contracts import SOURCE_NAMES
from text2motion.dataset.registry.collect import (
    COLLECTORS,
    EXEMPT,
    SourceInputs,
    collect,
    official_splits,
    view_dataset,
)
from text2motion.dataset.registry.lookup import SplitRegistry
from text2motion.dataset.registry.validate import (
    alignment_problems,
    benchmark_problems,
    collision_problems,
    coverage_problems,
    freshness_problems,
    join_problems,
    recording_problems,
    view_problems,
)

VIEWS = Path("data/views")


def all_problems(folder: Path, views: Path) -> dict[str, list[str]]:
    inputs = SourceInputs()
    registry = SplitRegistry(folder)
    records = collect(inputs)
    report = {
        "alignment": alignment_problems(SOURCE_NAMES, COLLECTORS, EXEMPT),
        "freshness": freshness_problems(folder, inputs),
        "recordings": recording_problems(registry),
        "coverage": coverage_problems(registry, records),
        "benchmark": benchmark_problems(registry, official_splits(inputs)),
        "collisions": collision_problems(records),
        "joins": join_problems(registry),
    }
    for view in sorted(path for path in views.iterdir() if path.is_dir()):
        report[f"view {view.name}"] = view_problems(view, registry, view_dataset(view))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="check every rule of the split registry on every dataset and view"
    )
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--views", type=Path, default=VIEWS)
    args = parser.parse_args()
    report = all_problems(args.registry, args.views)
    for check, problems in report.items():
        print(f"{check}: {len(problems)} problem(s)")
        for problem in problems[:10]:
            print(f"  {problem}")
    return 1 if any(report.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
