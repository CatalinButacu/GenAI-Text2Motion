# .\.venv\Scripts\python.exe scripts/research/tokenizer_native_scores.py --parts tokenizer/causal_heading_d12 --ckpt runs/checkpoints/tokenizer/a31_B.pt --out runs/outputs/a31_train/native_B.json [--config runs/configs/grid_x.yaml] [--heldout data/HumanML3D_120fps_heldout --heldout-fps 120]
import argparse
import json
import pathlib

import numpy as np
import torch

from text2motion.app.config.parts import write_merged_config
from text2motion.app.runtime.context import ApplicationBootstrap, required_path
from text2motion.motion.encoding import detect_foot_contacts
from text2motion.motion.normalization import MotionScaler
from text2motion.motion.recovery import cubic_resample, recover_skeleton, resample_features
from text2motion.motion.representation import DIM, FPS

REPO = pathlib.Path(__file__).resolve().parents[2]
REFERENCE_FPS = 60
BOOTSTRAP_RESAMPLES = 1000
CONTACT_THRESHOLD = 0.002
LEFT_FEET = (7, 10)
RIGHT_FEET = (8, 11)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconstruction error of one tokenizer against the true 60 fps validation clips."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--parts", nargs="+")
    source.add_argument("--config", type=pathlib.Path)
    parser.add_argument("--ckpt", type=pathlib.Path, required=True)
    parser.add_argument(
        "--heldout", type=pathlib.Path, default=REPO / "data" / "HumanML3D_60fps_heldout"
    )
    parser.add_argument("--heldout-fps", type=int, default=60)
    parser.add_argument("--split", default="val")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    return parser.parse_args()


def bootstrap_mean(values: np.ndarray) -> tuple[float, float, float]:
    rng = np.random.default_rng(2026)
    draws = rng.choice(values, (BOOTSTRAP_RESAMPLES, values.size), replace=True).mean(axis=1)
    return float(values.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def whole_tokens(features: np.ndarray, downsample: int) -> np.ndarray:
    return features[: (features.shape[0] // downsample) * downsample]


def contacts(joints: np.ndarray) -> np.ndarray:
    threshold = CONTACT_THRESHOLD * (FPS / REFERENCE_FPS) ** 2
    left, right = detect_foot_contacts(joints, LEFT_FEET, RIGHT_FEET, threshold)
    return np.concatenate([left, right], axis=1).astype(bool)


def clip_errors(reference: np.ndarray, rebuilt: np.ndarray) -> dict[str, float]:
    frames = min(len(reference), len(rebuilt))
    ref, out = reference[:frames].astype(np.float64), rebuilt[:frames].astype(np.float64)
    velocity = np.diff(out - ref, axis=0) * REFERENCE_FPS
    accel_ref = np.diff(ref, n=2, axis=0) * REFERENCE_FPS**2
    accel_gap = np.diff(out, n=2, axis=0) * REFERENCE_FPS**2 - accel_ref
    return {
        "mpjpe_mm": float(np.linalg.norm(out - ref, axis=-1).mean() * 1000),
        "velocity_rms_m_s": float(np.sqrt((np.linalg.norm(velocity, axis=-1) ** 2).mean())),
        "relative_acceleration_error": float(
            np.linalg.norm(accel_gap) / max(np.linalg.norm(accel_ref), 1e-9)
        ),
        "contact_disagreement": float((contacts(ref) != contacts(out)).mean()),
    }


def rebuild(
    module,
    scaler: MotionScaler,
    source: tuple[np.ndarray, int],
    fps: int,
    downsample: int,
    device: str,
):
    features = whole_tokens(resample_features(source[0], source[1], fps), downsample)
    normalized = torch.from_numpy(scaler.normalize(features)[None]).float().to(device)
    with torch.no_grad():
        rebuilt = scaler.denormalize(module(normalized)[0][0].cpu().numpy())
    joints = recover_skeleton(np.asarray(rebuilt, np.float32))
    return joints if fps == REFERENCE_FPS else cubic_resample(joints, fps, REFERENCE_FPS)


def reference_joints(features: np.ndarray, heldout_fps: int) -> np.ndarray:
    return recover_skeleton(resample_features(features, heldout_fps, REFERENCE_FPS))


def config_path(arguments: argparse.Namespace) -> pathlib.Path:
    return (
        arguments.config if arguments.config is not None else write_merged_config(arguments.parts)
    )


def main() -> None:
    arguments = parse_arguments()
    app = ApplicationBootstrap.from_config(config_path(arguments), device=arguments.device)
    module = app.models.load_tokenizer(arguments.ckpt).network.eval()
    scaler = MotionScaler.load(
        required_path(app.config.paths.hml3d_out_dir, "hml3d_out_dir"), dim=DIM
    )
    fps, downsample = app.config.data.fps, app.config.tokenizer.downsample
    names = [
        n
        for n in (arguments.heldout / f"{arguments.split}.txt").read_text().split()
        if not n.startswith("M")
    ][: arguments.max_clips]
    rows = {}
    for name in names:
        features = np.load(arguments.heldout / "new_joint_vecs" / f"{name}.npy")
        source = (features, arguments.heldout_fps)
        rows[name] = clip_errors(
            reference_joints(features, arguments.heldout_fps),
            rebuild(module, scaler, source, fps, downsample, app.device),
        )
    keys = next(iter(rows.values())).keys()
    summary = {key: bootstrap_mean(np.array([row[key] for row in rows.values()])) for key in keys}
    result = {
        "parts": arguments.parts,
        "config": None if arguments.config is None else str(arguments.config),
        "heldout_fps": arguments.heldout_fps,
        "ckpt": str(arguments.ckpt),
        "fps": fps,
        "downsample": downsample,
        "tokens_per_second": fps / downsample,
        "clips": len(rows),
        "summary": summary,
        "clips_detail": rows,
    }
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "clips_detail"}, indent=1))


if __name__ == "__main__":
    main()
