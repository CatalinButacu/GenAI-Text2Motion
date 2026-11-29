# .\.venv\Scripts\python.exe scripts/research/downsample_error.py [--data data/views/HumanML3D_120fps_to_60fps_stride] [--fps 60]
import argparse
import csv
import json
import pathlib

import numpy as np

from text2motion.dataset.core.rate import cubic_resample
from text2motion.motion.encoding import detect_foot_contacts

REPO = pathlib.Path(__file__).resolve().parents[2]
HML3D_FPS = 20
HML3D_CONTACT_THRESHOLD = 0.002
LEFT_FEET = (7, 10)
RIGHT_FEET = (8, 11)
RATES = (10, 12, 15, 20, 30)
TOLERANCES_CM = (1.0, 2.0)
MIN_SECONDS = 2.0
PEAK_PERCENTILE = 99


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Error of each clip when kept at a lower frame rate and interpolated back."
    )
    parser.add_argument(
        "--data",
        type=pathlib.Path,
        default=REPO / "data" / "views" / "HumanML3D_120fps_to_60fps_stride",
    )
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--rates", type=int, nargs="+", default=list(RATES))
    parser.add_argument(
        "--joint-list",
        type=pathlib.Path,
        default=None,
        help="text file with one joint .npy path per line, in place of the train clips of --data",
    )
    parser.add_argument(
        "--out", type=pathlib.Path, default=REPO / "runs" / "outputs" / "motion_frequency"
    )
    return parser.parse_args()


def restored_pair(joints: np.ndarray, fps: int, rate: int) -> tuple[np.ndarray, np.ndarray]:
    if fps % rate:
        raise ValueError(
            f"{rate} fps does not divide {fps} fps; frame skipping needs a whole stride"
        )
    restored = cubic_resample(joints[:: fps // rate], rate, fps).astype(np.float64)
    frames = min(restored.shape[0], joints.shape[0])
    return joints[:frames].astype(np.float64), restored[:frames]


def foot_contacts(joints: np.ndarray, fps: int) -> np.ndarray:
    threshold = HML3D_CONTACT_THRESHOLD * (HML3D_FPS / fps) ** 2
    left, right = detect_foot_contacts(joints, LEFT_FEET, RIGHT_FEET, threshold)
    return np.concatenate([left, right], axis=1).astype(bool)


def onset_shifts_ms(reference: np.ndarray, restored: np.ndarray, fps: int) -> list[float]:
    shifts = []
    for column in range(reference.shape[1]):
        starts = np.flatnonzero(np.diff(reference[:, column].astype(int)) == 1) + 1
        found = np.flatnonzero(np.diff(restored[:, column].astype(int)) == 1) + 1
        if found.size:
            shifts += [float(np.abs(found - start).min() * 1000 / fps) for start in starts]
    return shifts


def acceleration(joints: np.ndarray, fps: int) -> np.ndarray:
    return np.diff(joints, n=2, axis=0) * fps**2


def rate_errors(joints: np.ndarray, fps: int, rate: int) -> dict[str, float]:
    reference, restored = restored_pair(joints, fps, rate)
    position = np.linalg.norm(restored - reference, axis=-1) * 100
    velocity = np.diff(restored - reference, axis=0) * fps
    accel_error = np.linalg.norm(
        acceleration(restored, fps) - acceleration(reference, fps), axis=-1
    )
    accel_scale = np.sqrt((np.linalg.norm(acceleration(reference, fps), axis=-1) ** 2).mean())
    contacts, restored_contacts = foot_contacts(reference, fps), foot_contacts(restored, fps)
    shifts = onset_shifts_ms(contacts, restored_contacts, fps)
    return {
        "mean_position_cm": float(position.mean()),
        "p99_position_cm": float(np.percentile(position, PEAK_PERCENTILE)),
        "rms_velocity_m_s": float(np.sqrt((np.linalg.norm(velocity, axis=-1) ** 2).mean())),
        "rms_acceleration_m_s2": float(np.sqrt((accel_error**2).mean())),
        "relative_acceleration_error": float(
            np.sqrt((accel_error**2).mean()) / max(accel_scale, 1e-9)
        ),
        "contact_disagreement": float((contacts != restored_contacts).mean()),
        "contact_onset_shift_ms": float(np.mean(shifts)) if shifts else 0.0,
    }


def required_rate(p99_by_rate: dict[int, float], tolerance_cm: float) -> int | None:
    passing = [rate for rate in sorted(p99_by_rate) if p99_by_rate[rate] <= tolerance_cm]
    return passing[0] if passing else None


def amass_built_train_clips(data: pathlib.Path) -> list[str]:
    manifest = json.loads((data / "index_manifest.json").read_text(encoding="utf-8"))
    filled = {str(name).removesuffix(".npy") for name in manifest["missing_names"]}
    names = (data / "train.txt").read_text(encoding="utf-8").split()
    return [name for name in names if not name.startswith("M") and name not in filled]


def clip_row(path: pathlib.Path, name: str, fps: int, rates: list[int]) -> dict[str, object] | None:
    joints = np.load(path)
    if joints.shape[0] < MIN_SECONDS * fps:
        return None
    row: dict[str, object] = {"name": name, "frames": joints.shape[0]}
    p99_by_rate = {}
    for rate in rates:
        errors = rate_errors(joints, fps, rate)
        p99_by_rate[rate] = errors["p99_position_cm"]
        row.update({f"{key}_{rate}fps": round(value, 4) for key, value in errors.items()})
    for tolerance in TOLERANCES_CM:
        row[f"required_fps_{tolerance:g}cm"] = (
            required_rate(p99_by_rate, tolerance) or f">{max(rates)}"
        )
    return row


def metric_quantiles(rows: list[dict[str, object]], rate: int) -> dict[str, float]:
    result = {}
    for key in ("relative_acceleration_error", "contact_disagreement", "contact_onset_shift_ms"):
        values = np.array([row[f"{key}_{rate}fps"] for row in rows], dtype=float)
        result[f"{key}_median"] = round(float(np.median(values)), 4)
        result[f"{key}_p90"] = round(float(np.percentile(values, 90)), 4)
    return result


def summary(rows: list[dict[str, object]], rates: list[int]) -> dict[str, object]:
    result: dict[str, object] = {"clips": len(rows)}
    for rate in rates:
        p99 = np.array([row[f"p99_position_cm_{rate}fps"] for row in rows], dtype=float)
        velocity = np.array([row[f"rms_velocity_m_s_{rate}fps"] for row in rows], dtype=float)
        result[f"{rate}fps"] = {
            "p99_position_cm_median": round(float(np.median(p99)), 3),
            "p99_position_cm_p90": round(float(np.percentile(p99, 90)), 3),
            "share_over_1cm": round(float((p99 > 1.0).mean()), 4),
            "share_over_2cm": round(float((p99 > 2.0).mean()), 4),
            "rms_velocity_m_s_median": round(float(np.median(velocity)), 4),
            **metric_quantiles(rows, rate),
        }
    return result


def clip_paths(arguments: argparse.Namespace) -> list[tuple[str, pathlib.Path]]:
    if arguments.joint_list is None:
        names = amass_built_train_clips(arguments.data)
        return [(name, arguments.data / "joints" / f"{name}.npy") for name in names]
    lines = arguments.joint_list.read_text(encoding="utf-8").splitlines()
    return [(pathlib.Path(line).stem, pathlib.Path(line)) for line in lines if line.strip()]


def main() -> None:
    arguments = parse_arguments()
    rates = sorted(arguments.rates)
    rows = [
        row
        for name, path in clip_paths(arguments)
        if (row := clip_row(path, name, arguments.fps, rates))
    ]
    arguments.out.mkdir(parents=True, exist_ok=True)
    with (arguments.out / f"downsample_error_{arguments.fps}fps.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result = summary(rows, rates)
    (arguments.out / f"downsample_summary_{arguments.fps}fps.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
