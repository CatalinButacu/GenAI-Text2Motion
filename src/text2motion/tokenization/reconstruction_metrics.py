from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from text2motion.dataset.training.captioned import check_no_missing_files
from text2motion.motion.contracts import EvalProtocol, Split
from text2motion.motion.normalization import MotionScaler
from text2motion.motion.recovery import recover_from_ric
from text2motion.motion.representation import JOINTS
from text2motion.motion.storage import FEATURES_DIR, base_clip_ids
from text2motion.tokenization.network.base import TokenizerNetwork

type ReconstructionFidScorer = Callable[[list[np.ndarray], list[np.ndarray]], float]

EVALUATION_BATCH_CLIPS = 64


def select_reconstruction_evaluation_clip_ids(
    root: Path,
    split: Split | str,
    max_clips: int | None = None,
    shuffle_seed: int | None = None,
    protocol: EvalProtocol = EvalProtocol.OFFICIAL,
) -> list[str]:
    ids = base_clip_ids(root, split, protocol)
    if shuffle_seed is not None:
        np.random.default_rng(shuffle_seed).shuffle(ids)
    return ids[:max_clips]


############################################################
#       ReconstructionSetup
############################################################
@dataclass(frozen=True)
class ReconstructionSetup:
    root: Path
    scaler: MotionScaler
    max_frames: int
    split: Split | str
    joint_count: int = JOINTS
    device: str = "cpu"
    max_clips: int | None = None
    shuffle_seed: int | None = None
    reconstruction_fid_scorer: ReconstructionFidScorer | None = None
    eval_protocol: EvalProtocol = EvalProtocol.OFFICIAL


@torch.no_grad()
def evaluate_tokenizer_reconstruction(
    module: TokenizerNetwork,
    setup: ReconstructionSetup,
    downsample: int | None = None,
) -> dict[str, float]:
    if downsample is not None and downsample != module.downsample:
        raise ValueError(
            f"downsample {downsample} differs from the network downsample {module.downsample}"
        )
    was_training = module.training
    module.eval()
    try:
        return reconstruction_metrics(module, setup)
    finally:
        module.train(was_training)


def reconstruction_feature_paths(setup: ReconstructionSetup) -> list[Path]:
    ids = select_reconstruction_evaluation_clip_ids(
        setup.root,
        setup.split,
        max_clips=setup.max_clips,
        shuffle_seed=setup.shuffle_seed,
        protocol=setup.eval_protocol,
    )
    feature_paths = [setup.root / FEATURES_DIR / f"{clip_id}.npy" for clip_id in ids]
    check_no_missing_files("feature", [str(path) for path in feature_paths if not path.is_file()])
    return feature_paths


def group_clips_by_length(
    feature_paths: list[Path],
    downsample: int,
    max_frames: int,
) -> dict[int, list[np.ndarray]]:
    clips_by_length: dict[int, list[np.ndarray]] = {}
    non_finite: list[str] = []
    for path in feature_paths:
        features = np.load(path).astype(np.float32)
        if not np.isfinite(features).all():
            non_finite.append(path.stem)
            continue
        length = (min(features.shape[0], max_frames) // downsample) * downsample
        if length < 2 * downsample:
            continue
        clips_by_length.setdefault(length, []).append(features[:length])
    if non_finite:
        raise ValueError(f"{len(non_finite)} clips hold NaN or Inf values: {non_finite[:20]}")
    return clips_by_length


def require_usable_clips(
    clips_by_length: dict[int, list[np.ndarray]],
    setup: ReconstructionSetup,
    downsample: int,
    clip_count: int,
) -> None:
    if not clips_by_length:
        raise ValueError(
            f"no clip of split {setup.split} has {2 * downsample} usable frames "
            f"(clips listed: {clip_count}, max_frames: {setup.max_frames}); the metrics would be NaN"
        )


def split_into_batches(clips_by_length: dict[int, list[np.ndarray]]) -> list[list[np.ndarray]]:
    return [
        clips[start : start + EVALUATION_BATCH_CLIPS]
        for clips in clips_by_length.values()
        for start in range(0, len(clips), EVALUATION_BATCH_CLIPS)
    ]


def reconstruct_batch(
    module: TokenizerNetwork,
    setup: ReconstructionSetup,
    batch: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    reference = np.stack(batch)
    normalized = torch.from_numpy(setup.scaler.normalize(reference)).to(setup.device)
    reconstruction_normalized = module(normalized)[0].cpu().numpy()
    if reconstruction_normalized.shape != normalized.shape:
        raise ValueError(
            f"the reconstruction has shape {reconstruction_normalized.shape}, the input "
            f"{tuple(normalized.shape)}"
        )
    if not np.isfinite(reconstruction_normalized).all():
        raise ValueError("the reconstruction holds NaN or Inf values")
    reconstruction = np.asarray(setup.scaler.denormalize(reconstruction_normalized), np.float32)
    return reference, reconstruction


def feature_distance_per_clip(reference: np.ndarray, reconstruction: np.ndarray) -> list[float]:
    feature_error = np.sqrt(((reference - reconstruction) ** 2).sum(-1)).mean(-1)
    return feature_error.tolist()


def normalized_error_per_clip(
    reference: np.ndarray, reconstruction: np.ndarray, scaler: MotionScaler
) -> list[float]:
    offsets = scaler.normalize(reference) - scaler.normalize(reconstruction)
    return (offsets**2).mean(axis=(-2, -1)).tolist()


def joint_error_per_clip(
    reference: np.ndarray,
    reconstruction: np.ndarray,
    joint_count: int,
) -> list[float]:
    reference_joints = recover_from_ric(torch.from_numpy(reference), joint_count)
    reconstructed_joints = recover_from_ric(torch.from_numpy(reconstruction), joint_count)
    joint_offsets = (reference_joints - reconstructed_joints).numpy()
    return np.sqrt((joint_offsets**2).sum(-1)).mean((-2, -1)).tolist()


def add_reconstruction_fid(
    metrics: dict[str, float],
    setup: ReconstructionSetup,
    reference_features: list[np.ndarray],
    reconstructed_features: list[np.ndarray],
) -> None:
    if setup.reconstruction_fid_scorer is not None:
        metrics["recon_fid"] = setup.reconstruction_fid_scorer(
            reference_features, reconstructed_features
        )
        if not np.isfinite(metrics["recon_fid"]):
            raise ValueError(f"the reconstruction FID is not finite: {metrics['recon_fid']}")


def reconstruction_metrics(
    module: TokenizerNetwork,
    setup: ReconstructionSetup,
) -> dict[str, float]:
    feature_paths = reconstruction_feature_paths(setup)
    clips_by_length = group_clips_by_length(feature_paths, module.downsample, setup.max_frames)
    require_usable_clips(clips_by_length, setup, module.downsample, len(feature_paths))

    reference_features: list[np.ndarray] = []
    reconstructed_features: list[np.ndarray] = []
    joint_errors: list[float] = []
    feature_distances: list[float] = []
    normalized_errors: list[float] = []
    for batch in split_into_batches(clips_by_length):
        reference, reconstruction = reconstruct_batch(module, setup, batch)
        reference_features.extend(reference)
        reconstructed_features.extend(reconstruction)
        feature_distances.extend(feature_distance_per_clip(reference, reconstruction))
        normalized_errors.extend(normalized_error_per_clip(reference, reconstruction, setup.scaler))
        joint_errors.extend(joint_error_per_clip(reference, reconstruction, setup.joint_count))

    metrics = {
        "clips": len(reference_features),
        "mpjpe_mm": float(np.mean(joint_errors) * 1000.0),
        "feature_l2": float(np.mean(feature_distances)),
        "feature_mse_norm": float(np.mean(normalized_errors)),
    }
    add_reconstruction_fid(metrics, setup, reference_features, reconstructed_features)
    return metrics
