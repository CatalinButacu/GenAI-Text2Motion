# .\.venv\Scripts\python.exe scripts/dataset/check_data.py --folder data/HumanML3D_60fps --fps 60 [--master data/HumanML3D_120fps]
import argparse
import json
import pathlib
import sys

import numpy as np

from text2motion.dataset.contracts import FEATURES_MANIFEST
from text2motion.dataset.views import frame_stride, master_fps
from text2motion.motion.representation import DIM
from text2motion.motion.storage import FEATURES_DIR, MEAN_FILE, SPLIT_FILES, STD_FILE

REPO = pathlib.Path(__file__).resolve().parents[2]
MIN_SECONDS = 2.0
MAX_SECONDS = 10.0
SAMPLED_CLIPS = 200


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check a data folder; exit 1 on any problem.")
    parser.add_argument("--folder", type=pathlib.Path, required=True)
    parser.add_argument("--fps", type=int, required=True)
    parser.add_argument(
        "--texts", type=pathlib.Path, default=REPO / "data" / "HumanML3D_60fps" / "texts"
    )
    parser.add_argument("--master", type=pathlib.Path, default=None, help="check a view against it")
    return parser.parse_args()


def rate_problems(folder: pathlib.Path, fps: int) -> list[str]:
    manifest = folder / FEATURES_MANIFEST
    if not manifest.is_file():
        return [f"{folder} has no {FEATURES_MANIFEST}"]
    built = int(json.loads(manifest.read_text(encoding="utf-8"))["recipe"]["fps"])
    return [] if built == fps else [f"{folder} was built at {built} fps, expected {fps}"]


def coverage_problems(folder: pathlib.Path, texts: pathlib.Path) -> list[str]:
    problems = []
    present = {split: name for split, name in SPLIT_FILES.items() if (folder / name).is_file()}
    if not present:
        return [f"{folder} has no split list"]
    for split, file_name in present.items():
        names = (folder / file_name).read_text(encoding="utf-8").split()
        missing = [n for n in names if not (folder / FEATURES_DIR / f"{n}.npy").is_file()]
        uncaptioned = [n for n in names if not (texts / f"{n}.txt").is_file()]
        if missing:
            problems.append(f"{split.value}: {len(missing)} clips have no features: {missing[:3]}")
        if uncaptioned:
            problems.append(
                f"{split.value}: {len(uncaptioned)} clips have no caption: {uncaptioned[:3]}"
            )
    return problems


def statistics_problems(folder: pathlib.Path) -> list[str]:
    mean, std = np.load(folder / MEAN_FILE), np.load(folder / STD_FILE)
    problems = [
        f"{name} is {array.shape}, not ({DIM},)"
        for name, array in (("Mean", mean), ("Std", std))
        if array.shape != (DIM,)
    ]
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()):
        problems.append("Mean or Std has a non-finite or non-positive value")
    return problems


def feature_problems(folder: pathlib.Path, fps: int) -> tuple[list[str], dict[str, int]]:
    problems, lengths = [], {"shorter_than_2_s": 0, "longer_than_10_s": 0}
    for path in sorted((folder / FEATURES_DIR).glob("*.npy")):
        features = np.load(path)
        if features.ndim != 2 or features.shape[1] != DIM or not np.isfinite(features).all():
            problems.append(f"{path.name} is not a finite (frames, {DIM}) array")
        seconds = features.shape[0] / fps
        lengths["shorter_than_2_s"] += seconds < MIN_SECONDS
        lengths["longer_than_10_s"] += seconds > MAX_SECONDS
    return problems, lengths


def view_problems(folder: pathlib.Path, master: pathlib.Path, fps: int) -> list[str]:
    stride = frame_stride(master_fps(master), fps)
    if stride is None:
        return []
    clips = sorted((master / "joints").glob("*.npy"))
    sampled = clips[:: max(1, len(clips) // SAMPLED_CLIPS)]
    different = [
        clip.name
        for clip in sampled
        if not np.array_equal(np.load(folder / "joints" / clip.name), np.load(clip)[::stride])
    ]
    if not different:
        return []
    return [f"{len(different)} sampled view clips differ from the master: {different[:3]}"]


def folder_problems(folder: pathlib.Path, texts: pathlib.Path, fps: int) -> list[str]:
    problems = (
        rate_problems(folder, fps) + coverage_problems(folder, texts) + statistics_problems(folder)
    )
    return problems + feature_problems(folder, fps)[0]


def main() -> None:
    arguments = parse_arguments()
    problems = folder_problems(arguments.folder, arguments.texts, arguments.fps)
    if arguments.master is not None:
        problems += view_problems(arguments.folder, arguments.master, arguments.fps)
    _, lengths = feature_problems(arguments.folder, arguments.fps)
    print(
        json.dumps(
            {
                "folder": arguments.folder.as_posix(),
                "fps": arguments.fps,
                "lengths": lengths,
                "problems": problems,
            },
            indent=2,
        )
    )
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
