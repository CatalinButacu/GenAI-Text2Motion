# .\.venv\Scripts\python.exe scripts/dataset/build_rate_view.py --fps 20 [--method stride|lowpass] [--master data/HumanML3D_60fps]
import argparse
import json
import pathlib
import shutil

import numpy as np

from text2motion.dataset.contracts import FEATURES_MANIFEST
from text2motion.dataset.core.operations import sha256_file
from text2motion.dataset.core.rate import cubic_resample, lowpass
from text2motion.dataset.sources.humanml3d.build import (
    encode_joint_clips_to_hml3d263,
    fit_hml3d_statistics,
    open_layout,
)
from text2motion.dataset.splits.train_access import ALLOWED_TRAIN_FILE
from text2motion.motion.contracts import PreparationRequest
from text2motion.motion.representation import FACING_SMOOTHING_SECONDS
from text2motion.motion.storage import SPLIT_FILES

REPO = pathlib.Path(__file__).resolve().parents[2]
METHODS = ("stride", "lowpass")
LOWPASS_SHARE_OF_NYQUIST = 0.8
VIEW_MANIFEST = "view_manifest.json"
COPIED_FILES = (*SPLIT_FILES.values(), ALLOWED_TRAIN_FILE, "dropped_index_rows.csv")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build joints and 263 features at a target frame rate from the master data."
    )
    parser.add_argument("--fps", type=int, required=True)
    parser.add_argument("--method", choices=METHODS, default="stride")
    parser.add_argument("--master", type=pathlib.Path, default=REPO / "data" / "HumanML3D_60fps")
    parser.add_argument("--views", type=pathlib.Path, default=REPO / "data" / "views")
    return parser.parse_args()


def view_joints(joints: np.ndarray, master_fps: int, fps: int, method: str) -> np.ndarray:
    if fps > master_fps:
        raise ValueError(f"{fps} fps is above the master rate of {master_fps} fps")
    source = joints
    if method == "lowpass" and fps < master_fps:
        cutoff = LOWPASS_SHARE_OF_NYQUIST * fps / 2
        source = lowpass(joints, master_fps, cutoff).astype(np.float32)
    if master_fps % fps == 0:
        return source[:: master_fps // fps]
    return cubic_resample(source, master_fps, fps)


def master_fps(master: pathlib.Path) -> int:
    manifest = json.loads((master / FEATURES_MANIFEST).read_text(encoding="utf-8"))
    return int(manifest["recipe"]["fps"])


def view_recipe(master: pathlib.Path, fps: int, method: str) -> dict[str, object]:
    return {
        "master": master.as_posix(),
        "master_features_sha256": sha256_file(master / FEATURES_MANIFEST),
        "fps": fps,
        "method": method,
        "facing_smoothing_seconds": FACING_SMOOTHING_SECONDS,
    }


def existing_view(out: pathlib.Path, recipe: dict[str, object]) -> bool:
    manifest = out / VIEW_MANIFEST
    if not manifest.is_file():
        return False
    built = json.loads(manifest.read_text(encoding="utf-8"))
    if built != recipe:
        raise ValueError(f"{out} was built from another recipe: {built}; delete it to rebuild")
    return True


def write_view_joints(master: pathlib.Path, out: pathlib.Path, fps: int, method: str) -> int:
    source_fps = master_fps(master)
    (out / "joints").mkdir(parents=True, exist_ok=True)
    clips = sorted((master / "joints").glob("*.npy"))
    for clip in clips:
        joints = view_joints(np.load(clip), source_fps, fps, method)
        np.save(out / "joints" / clip.name, joints)
    for name in COPIED_FILES:
        shutil.copyfile(master / name, out / name)
    return len(clips)


def main() -> None:
    arguments = parse_arguments()
    master = arguments.master.resolve()
    recipe = view_recipe(master, arguments.fps, arguments.method)
    out = arguments.views / f"{master.name}_to_{arguments.fps}fps_{arguments.method}"
    if existing_view(out, recipe):
        print(f"{out} is up to date", flush=True)
        return
    count = write_view_joints(master, out, arguments.fps, arguments.method)
    request = PreparationRequest(out_dir=out, fps=arguments.fps)
    encode_joint_clips_to_hml3d263(request, open_layout(request))
    fit_hml3d_statistics(request)
    (out / VIEW_MANIFEST).write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    print(f"{out}: {count} clips at {arguments.fps} fps ({arguments.method})", flush=True)


if __name__ == "__main__":
    main()
