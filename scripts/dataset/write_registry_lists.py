# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/dataset/write_registry_lists.py --registry data/splits/registry_v3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from text2motion.dataset.registry.collect import view_dataset
from text2motion.dataset.registry.lookup import SplitRegistry

VIEWS = Path("data/views")
LIST_FILES = ("train.txt", "val.txt", "test.txt")
FALLBACK = "humanml3d"


def view_clips(view: Path) -> list[str]:
    names: list[str] = []
    for list_file in LIST_FILES:
        path = view / list_file
        if path.exists():
            names += path.read_text(encoding="utf-8").split()
    if not names:
        raise FileNotFoundError(f"{view}: no split lists to read")
    return sorted(set(names))


def owner(registry: SplitRegistry, dataset: str, clip: str) -> str:
    for candidate in (dataset, FALLBACK):
        try:
            registry.recording_of(candidate, clip)
        except KeyError:
            continue
        return candidate
    raise KeyError(f"{dataset} clip {clip} is not in the split registry")


def write_lists(view: Path, registry: SplitRegistry) -> dict[str, int]:
    dataset = view_dataset(view)
    owned = [(clip, owner(registry, dataset, clip)) for clip in view_clips(view)]
    lists = {
        "train_legal.txt": [c for c, d in owned if registry.train_legal(d, c)],
        "val_strict.txt": [c for c, d in owned if registry.split(d, c, "strict") == "val"],
        "test_strict.txt": [c for c, d in owned if registry.split(d, c, "strict") == "test"],
    }
    for name, clips in lists.items():
        (view / name).write_text("".join(f"{clip}\n" for clip in clips), encoding="utf-8")
    return {name: len(clips) for name, clips in lists.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="write registry split lists into every data view")
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--views", type=Path, default=VIEWS)
    args = parser.parse_args()
    registry = SplitRegistry(args.registry)
    report = {
        view.name: write_lists(view, registry)
        for view in sorted(args.views.iterdir())
        if view.is_dir()
    }
    (args.registry / "view_lists.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
