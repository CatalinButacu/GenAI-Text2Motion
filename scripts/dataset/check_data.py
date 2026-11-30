# .\.venv\Scripts\python.exe scripts/dataset/check_data.py --folder data/views/HumanML3D_120fps_to_60fps_stride --fps 60 [--master data/HumanML3D_120fps]
import argparse
import json
import pathlib
import sys

import numpy as np

from text2motion.dataset.contracts import FEATURES_MANIFEST
from text2motion.dataset.sources.base import INDEX_MANIFEST
from text2motion.dataset.views import frame_stride, master_fps
from text2motion.motion.representation import DIM, JOINTS
from text2motion.motion.storage import FEATURES_DIR, MEAN_FILE, SPLIT_FILES, STD_FILE

REPO = pathlib.Path(__file__).resolve().parents[2]
MIN_SECONDS = 2.0
MAX_SECONDS = 10.0
SAMPLED_CLIPS = 200
JOINTS_DIR = "joints"
VIEW_TOLERANCE_METRES = 1e-6


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check a data folder; exit 1 on any problem.")
    parser.add_argument("--folder", type=pathlib.Path, required=True)
    parser.add_argument("--fps", type=int, required=True)
    parser.add_argument(
        "--texts", type=pathlib.Path, default=REPO / "data" / "HumanML3D_120fps" / "texts"
    )
    parser.add_argument("--master", type=pathlib.Path, default=None, help="check a view against it")
    parser.add_argument(
        "--joints-only", action="store_true", help="a master with joints and no features"
    )
    parser.add_argument(
        "--no-stats", action="store_true", help="a held-out folder without Mean and Std"
    )
    parser.add_argument(
        "--no-captions",
        action="store_true",
        help="a motion-only folder (tokenizer and pretraining)",
    )
    return parser.parse_args()


def rate_problems(
    folder: pathlib.Path, fps: int, manifest_name: str = FEATURES_MANIFEST
) -> list[str]:
    manifest = folder / manifest_name
    if not manifest.is_file():
        return [f"{folder} has no {manifest_name}"]
    built = int(json.loads(manifest.read_text(encoding="utf-8"))["recipe"]["fps"])
    return [] if built == fps else [f"{folder} was built at {built} fps, expected {fps}"]


def coverage_problems(
    folder: pathlib.Path, texts: pathlib.Path | None, data_dir: str = FEATURES_DIR
) -> list[str]:
    problems = []
    present = {split: name for split, name in SPLIT_FILES.items() if (folder / name).is_file()}
    if not present:
        return [f"{folder} has no split list"]
    for split, file_name in present.items():
        names = (folder / file_name).read_text(encoding="utf-8").split()
        missing = [n for n in names if not (folder / data_dir / f"{n}.npy").is_file()]
        uncaptioned = (
            [] if texts is None else [n for n in names if not (texts / f"{n}.txt").is_file()]
        )
        if missing:
            problems.append(
                f"{split.value}: {len(missing)} clips have no {'joints' if data_dir == JOINTS_DIR else 'features'}: {missing[:3]}"
            )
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


def feature_problems(
    folder: pathlib.Path, fps: int, data_dir: str = FEATURES_DIR
) -> tuple[list[str], dict[str, int]]:
    problems, lengths = [], {"shorter_than_2_s": 0, "longer_than_10_s": 0}
    frame_shape = (JOINTS, 3) if data_dir == JOINTS_DIR else (DIM,)
    for path in sorted((folder / data_dir).glob("*.npy")):
        features = np.load(path)
        if features.shape[1:] != frame_shape or not np.isfinite(features).all():
            problems.append(f"{path.name} is not a finite (frames, {frame_shape}) array")
        seconds = features.shape[0] / fps
        lengths["shorter_than_2_s"] += seconds < MIN_SECONDS
        lengths["longer_than_10_s"] += seconds > MAX_SECONDS
    return problems, lengths


def same_joints(view: np.ndarray, expected: np.ndarray) -> bool:
    return view.shape == expected.shape and np.allclose(view, expected, atol=VIEW_TOLERANCE_METRES)


def view_problems(folder: pathlib.Path, master: pathlib.Path, fps: int) -> list[str]:
    stride = frame_stride(master_fps(master), fps)
    if stride is None:
        return []
    clips = sorted((master / "joints").glob("*.npy"))
    sampled = clips[:: max(1, len(clips) // SAMPLED_CLIPS)]
    different = [
        clip.name
        for clip in sampled
        if not same_joints(np.load(folder / JOINTS_DIR / clip.name), np.load(clip)[::stride])
    ]
    if not different:
        return []
    return [f"{len(different)} sampled view clips differ from the master: {different[:3]}"]


def folder_problems(
    folder: pathlib.Path,
    texts: pathlib.Path | None,
    fps: int,
    joints_only: bool = False,
    no_stats: bool = False,
) -> list[str]:
    if joints_only:
        problems = rate_problems(folder, fps, INDEX_MANIFEST) + coverage_problems(
            folder, texts, JOINTS_DIR
        )
        return problems + feature_problems(folder, fps, JOINTS_DIR)[0]
    statistics = [] if no_stats else statistics_problems(folder)
    problems = rate_problems(folder, fps) + coverage_problems(folder, texts) + statistics
    return problems + feature_problems(folder, fps)[0]


def main() -> None:
    arguments = parse_arguments()
    problems = folder_problems(
        arguments.folder,
        None if arguments.no_captions else arguments.texts,
        arguments.fps,
        arguments.joints_only,
        arguments.no_stats,
    )
    if arguments.master is not None:
        problems += view_problems(arguments.folder, arguments.master, arguments.fps)
    data_dir = JOINTS_DIR if arguments.joints_only else FEATURES_DIR
    _, lengths = feature_problems(arguments.folder, arguments.fps, data_dir)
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
