from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import numpy as np

from text2motion.dataset.contracts import FEATURES_MANIFEST, VIEW_METHODS
from text2motion.dataset.core.operations import sha256_file
from text2motion.dataset.core.rate import lowpass
from text2motion.dataset.sources.base import INDEX_MANIFEST
from text2motion.dataset.sources.humanml3d.build import (
    encode_joint_clips_to_hml3d263,
    fit_hml3d_statistics,
    prepared_layout,
)
from text2motion.dataset.splits.train_access import ALLOWED_TRAIN_FILE
from text2motion.motion.contracts import PreparationRequest
from text2motion.motion.recovery import cubic_resample
from text2motion.motion.representation import FACING_SMOOTHING_SECONDS
from text2motion.motion.storage import SPLIT_FILES

logger = logging.getLogger(__name__)

LOWPASS_SHARE_OF_NYQUIST = 0.8
VIEW_MANIFEST = "view_manifest.json"
COPIED_FILES = (*SPLIT_FILES.values(), ALLOWED_TRAIN_FILE, "dropped_index_rows.csv")


def frame_stride(master_fps: int, fps: int) -> int | None:
    if fps > master_fps:
        raise ValueError(f"{fps} fps is above the master rate of {master_fps} fps")
    return master_fps // fps if master_fps % fps == 0 else None


def view_joints(joints: np.ndarray, master_fps: int, fps: int, method: str) -> np.ndarray:
    if method not in VIEW_METHODS:
        raise ValueError(f"view method {method!r} is not one of {VIEW_METHODS}")
    stride = frame_stride(master_fps, fps)
    source = joints
    if method == "lowpass" and fps < master_fps:
        cutoff = LOWPASS_SHARE_OF_NYQUIST * fps / 2
        source = lowpass(joints, master_fps, cutoff).astype(np.float32)
    if stride is not None:
        return source[::stride]
    return cubic_resample(source, master_fps, fps)


def master_fps(master: Path) -> int:
    manifest = json.loads((master / INDEX_MANIFEST).read_text(encoding="utf-8"))
    return int(manifest["recipe"]["fps"])


def view_recipe(master: Path, fps: int, method: str) -> dict[str, object]:
    return {
        "master": master.as_posix(),
        "master_index_sha256": sha256_file(master / INDEX_MANIFEST),
        "fps": fps,
        "method": method,
        "facing_smoothing_seconds": FACING_SMOOTHING_SECONDS,
    }


def view_folder(views: Path, master: Path, fps: int, method: str) -> Path:
    return views / f"{master.name}_to_{fps}fps_{method}"


def existing_view(out: Path, recipe: dict[str, object]) -> bool:
    manifest = out / VIEW_MANIFEST
    if not manifest.is_file():
        return False
    built = json.loads(manifest.read_text(encoding="utf-8"))
    if built != recipe:
        raise ValueError(f"{out} was built from another recipe: {built}; delete it to rebuild")
    return True


def write_view_joints(master: Path, out: Path, fps: int, method: str) -> int:
    source_fps = master_fps(master)
    (out / "joints").mkdir(parents=True, exist_ok=True)
    clips = sorted((master / "joints").glob("*.npy"))
    for clip in clips:
        np.save(out / "joints" / clip.name, view_joints(np.load(clip), source_fps, fps, method))
    for name in COPIED_FILES:
        shutil.copyfile(master / name, out / name)
    return len(clips)


def build_rate_view(master: Path, fps: int, method: str, out: Path) -> None:
    count = write_view_joints(master, out, fps, method)
    request = PreparationRequest(out_dir=out, fps=fps)
    encode_joint_clips_to_hml3d263(request, prepared_layout(request))
    fit_hml3d_statistics(request)
    logger.info(f"{out}: {count} clips at {fps} fps ({method})")


def ensure_rate_view(master: Path, fps: int, method: str, views: Path) -> Path:
    if master_fps(master) == fps and (master / FEATURES_MANIFEST).is_file():
        return master
    out = view_folder(views, master, fps, method)
    recipe = view_recipe(master.resolve(), fps, method)
    if not existing_view(out, recipe):
        build_rate_view(master, fps, method, out)
        (out / VIEW_MANIFEST).write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    return out
