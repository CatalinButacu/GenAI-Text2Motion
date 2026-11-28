# .\.venv\Scripts\python.exe scripts/research/downsample_error.py [--data data/HumanML3D_60fps] [--fps 60]
import argparse
import csv
import json
import pathlib

import numpy as np

from text2motion.dataset.core.rate import cubic_resample

REPO = pathlib.Path(__file__).resolve().parents[2]
RATES = (10, 12, 15, 20, 30)
TOLERANCES_CM = (1.0, 2.0)
MIN_SECONDS = 2.0
PEAK_PERCENTILE = 99


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Error of each clip when kept at a lower frame rate and interpolated back."
    )
    parser.add_argument("--data", type=pathlib.Path, default=REPO / "data" / "HumanML3D_60fps")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument(
        "--out", type=pathlib.Path, default=REPO / "runs" / "outputs" / "motion_frequency"
    )
    return parser.parse_args()


def rate_errors(joints: np.ndarray, fps: int, rate: int) -> dict[str, float]:
    if fps % rate:
        raise ValueError(
            f"{rate} fps does not divide {fps} fps; frame skipping needs a whole stride"
        )
    kept = joints[:: fps // rate]
    restored = cubic_resample(kept, rate, fps)
    frames = min(restored.shape[0], joints.shape[0])
    reference = joints[:frames].astype(np.float64)
    position = np.linalg.norm(restored[:frames] - reference, axis=-1) * 100
    velocity = np.diff(restored[:frames], axis=0) * fps - np.diff(reference, axis=0) * fps
    return {
        "mean_position_cm": float(position.mean()),
        "p99_position_cm": float(np.percentile(position, PEAK_PERCENTILE)),
        "rms_velocity_m_s": float(np.sqrt((np.linalg.norm(velocity, axis=-1) ** 2).mean())),
    }


def required_rate(p99_by_rate: dict[int, float], tolerance_cm: float) -> int | None:
    passing = [rate for rate in sorted(p99_by_rate) if p99_by_rate[rate] <= tolerance_cm]
    return passing[0] if passing else None


def amass_built_train_clips(data: pathlib.Path) -> list[str]:
    manifest = json.loads((data / "index_manifest.json").read_text(encoding="utf-8"))
    filled = {str(name).removesuffix(".npy") for name in manifest["missing_names"]}
    names = (data / "train.txt").read_text(encoding="utf-8").split()
    return [name for name in names if not name.startswith("M") and name not in filled]


def clip_row(data: pathlib.Path, name: str, fps: int) -> dict[str, object] | None:
    joints = np.load(data / "joints" / f"{name}.npy")
    if joints.shape[0] < MIN_SECONDS * fps:
        return None
    row: dict[str, object] = {"name": name, "frames": joints.shape[0]}
    p99_by_rate = {}
    for rate in RATES:
        errors = rate_errors(joints, fps, rate)
        p99_by_rate[rate] = errors["p99_position_cm"]
        row.update({f"{key}_{rate}fps": round(value, 4) for key, value in errors.items()})
    for tolerance in TOLERANCES_CM:
        row[f"required_fps_{tolerance:g}cm"] = (
            required_rate(p99_by_rate, tolerance) or f">{RATES[-1]}"
        )
    return row


def summary(rows: list[dict[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {"clips": len(rows)}
    for rate in RATES:
        p99 = np.array([row[f"p99_position_cm_{rate}fps"] for row in rows], dtype=float)
        velocity = np.array([row[f"rms_velocity_m_s_{rate}fps"] for row in rows], dtype=float)
        result[f"{rate}fps"] = {
            "p99_position_cm_median": round(float(np.median(p99)), 3),
            "p99_position_cm_p90": round(float(np.percentile(p99, 90)), 3),
            "share_over_1cm": round(float((p99 > 1.0).mean()), 4),
            "share_over_2cm": round(float((p99 > 2.0).mean()), 4),
            "rms_velocity_m_s_median": round(float(np.median(velocity)), 4),
        }
    return result


def main() -> None:
    arguments = parse_arguments()
    names = amass_built_train_clips(arguments.data)
    rows = [row for name in names if (row := clip_row(arguments.data, name, arguments.fps))]
    arguments.out.mkdir(parents=True, exist_ok=True)
    with (arguments.out / f"downsample_error_{arguments.fps}fps.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result = summary(rows)
    (arguments.out / f"downsample_summary_{arguments.fps}fps.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
