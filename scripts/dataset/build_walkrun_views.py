# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/dataset/build_walkrun_views.py --fps 20 30 60 120
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

VIEWS = Path("data/views")
TEXTS = Path("data/HumanML3D_120fps/texts")
SOURCE = "HumanML3D_120fps_to_{fps}fps_stride"
TARGET = "HumanML3D_walkrun_{fps}fps_stride"
COPIED = ("Mean.npy", "Std.npy", "features_manifest.json", "stats_provenance.json")
ACTION = re.compile(r"\b(walk|walks|walking|walked|run|runs|running|jog|jogs|jogging)\b")
FEATURES = "new_joint_vecs"


def captions(clip: str) -> list[str]:
    path = TEXTS / f"{clip.removeprefix('M')}.txt"
    if not path.is_file():
        return []
    return [
        line.split("#")[0].lower()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def walk_or_run(clip: str) -> bool:
    found = captions(clip)
    return bool(found) and all(ACTION.search(caption) for caption in found)


def listed(view: Path, name: str) -> list[str]:
    path = view / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing; write the registry lists first")
    return path.read_text(encoding="utf-8").split()


def subset_lists(source: Path) -> dict[str, list[str]]:
    lists = {
        name: [c for c in listed(source, name) if walk_or_run(c)]
        for name in ("train_legal.txt", "val.txt")
    }
    lists["train.txt"] = lists["train_legal.txt"]
    lists["train_allowed.txt"] = lists["train_legal.txt"]
    lists["test.txt"] = []
    if not lists["train_legal.txt"] or not lists["val.txt"]:
        raise ValueError(f"{source}: the walk and run subset is empty")
    return lists


def link_features(source: Path, target: Path, clips: list[str]) -> None:
    (target / FEATURES).mkdir(parents=True)
    for clip in clips:
        os.link(source / FEATURES / f"{clip}.npy", target / FEATURES / f"{clip}.npy")


def build(fps: int) -> dict[str, int]:
    source, target = VIEWS / SOURCE.format(fps=fps), VIEWS / TARGET.format(fps=fps)
    if target.exists():
        raise FileExistsError(f"{target} exists; subset views are not overwritten")
    lists = subset_lists(source)
    link_features(source, target, sorted(set(lists["train.txt"]) | set(lists["val.txt"])))
    for name in COPIED:
        shutil.copy2(source / name, target / name)
    for name, clips in lists.items():
        (target / name).write_text("".join(f"{c}\n" for c in clips), encoding="utf-8")
    return {name: len(clips) for name, clips in lists.items()}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="walk and run subset views that share the full view's features and scaler"
    )
    parser.add_argument("--fps", type=int, nargs="+", required=True)
    args = parser.parse_args()
    unknown = [fps for fps in args.fps if not (VIEWS / SOURCE.format(fps=fps)).is_dir()]
    if unknown:
        raise FileNotFoundError(f"no full HumanML3D view for fps {unknown}")
    print(json.dumps({fps: build(fps) for fps in args.fps}, indent=2))


if __name__ == "__main__":
    main()
