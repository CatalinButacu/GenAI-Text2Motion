from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import torch

from text2motion.dataset.core.rate import cubic_resample
from text2motion.dataset.core.windows import cut_mirrored_window
from text2motion.motion.representation import JOINTS

HUMMAN_FPS = 30
MOTION_FOLDER = "data/smpl_on_ground/"
ANNOTATION_FOLDER = "data/annotations/"
WHOLE_TEXT = "all"
MIN_SECONDS = 2.0
BODY_JOINT_PARAMETERS = 63
KEPT_TAKE = "a"


def is_kept_take(name: str) -> bool:
    return PurePosixPath(name).stem.split("_")[1].startswith(KEPT_TAKE)


def per_frame(array: np.ndarray) -> np.ndarray:
    return array.reshape(array.shape[0], -1)


def humman_motions(
    archive: Path,
) -> Iterator[tuple[str, dict[str, np.ndarray], list[dict[str, Any]]]]:
    with zipfile.ZipFile(archive) as bundle:
        names = sorted(
            name
            for name in bundle.namelist()
            if name.startswith(MOTION_FOLDER) and name.endswith(".npz") and is_kept_take(name)
        )
        for name in names:
            stem = PurePosixPath(name).stem
            with np.load(io.BytesIO(bundle.read(name))) as data:
                params = {
                    key: per_frame(np.asarray(data[key], dtype=np.float32)) for key in data.files
                }
            annotations = json.loads(bundle.read(f"{ANNOTATION_FOLDER}{stem}.json"))
            yield stem, params, annotations


def body_joints(model: Any, params: dict[str, np.ndarray]) -> np.ndarray:
    frames = params["transl"].shape[0]
    zeros = {name: torch.zeros(frames, size) for name, size in model_extras().items()}
    output = model(
        betas=torch.zeros(frames, model.num_betas),
        global_orient=torch.from_numpy(params["global_orient"]),
        body_pose=torch.from_numpy(params["body_pose"][:, :BODY_JOINT_PARAMETERS]),
        transl=torch.from_numpy(params["transl"]),
        **zeros,
    )
    joints = output.joints[:, :JOINTS].detach()
    y_up = torch.stack((joints[..., 0], joints[..., 2], joints[..., 1]), dim=-1).numpy()
    if not np.isfinite(y_up).all():
        raise ValueError("non-finite HuMMan joints")
    return y_up


def model_extras() -> dict[str, int]:
    return {
        "jaw_pose": 3,
        "leye_pose": 3,
        "reye_pose": 3,
        "left_hand_pose": 45,
        "right_hand_pose": 45,
        "expression": 10,
    }


def master_clip(joints: np.ndarray, fps: int) -> np.ndarray | None:
    if (joints.shape[0] - 1) / HUMMAN_FPS < MIN_SECONDS:
        return None
    resampled = cubic_resample(joints, HUMMAN_FPS, fps).astype(np.float32)
    return cut_mirrored_window(resampled, 0, resampled.shape[0], 0)


def caption_texts(annotations: list[dict[str, Any]]) -> list[tuple[str, float, float]]:
    ordered = sorted(annotations, key=lambda segment: segment["start_frame"])
    texts = [" ".join(str(segment[WHOLE_TEXT]).split()) for segment in ordered]
    captions = [(" ".join(texts), 0.0, 0.0)]
    for segment, text in zip(ordered, texts, strict=True):
        start, end = segment["start_frame"] / HUMMAN_FPS, segment["end_frame"] / HUMMAN_FPS
        if end - start >= MIN_SECONDS:
            captions.append((text, start, end))
    return captions
