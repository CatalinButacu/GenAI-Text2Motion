# .\.venv\Scripts\python.exe scripts/research/motion_frequency.py [--data data/views/HumanML3D_120fps_to_60fps_stride] [--fps 60]
import argparse
import csv
import json
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
ENERGY_LEVELS = (0.95, 0.99)
PEAK_PERCENTILE = 99
MIN_SECONDS = 2.0
TWENTY_FPS_NYQUIST = 10.0
FIELDS: tuple[str, ...] = (
    "name",
    "frames",
    "seconds",
    "f95_hz",
    "f99_hz",
    "peak_ratio_hz",
    "peak_speed_m_s",
    "peak_acceleration_m_s2",
    "verbs",
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Frequency content of every AMASS-built train clip, one row per clip."
    )
    parser.add_argument(
        "--data",
        type=pathlib.Path,
        default=REPO / "data" / "views" / "HumanML3D_120fps_to_60fps_stride",
    )
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument(
        "--out", type=pathlib.Path, default=REPO / "runs" / "outputs" / "motion_frequency"
    )
    return parser.parse_args()


def joint_velocity(joints: np.ndarray, fps: int) -> np.ndarray:
    return np.diff(joints.astype(np.float64), axis=0) * fps


def energy_frequencies(velocity: np.ndarray, fps: int) -> tuple[float, float]:
    centred = velocity - velocity.mean(axis=0, keepdims=True)
    window = np.hanning(centred.shape[0])[:, None, None]
    power = (np.abs(np.fft.rfft(centred * window, axis=0)) ** 2).sum(axis=(1, 2))
    frequencies = np.fft.rfftfreq(centred.shape[0], 1.0 / fps)
    share = np.cumsum(power[1:]) / power[1:].sum()
    levels = [float(frequencies[1:][np.searchsorted(share, level)]) for level in ENERGY_LEVELS]
    return levels[0], levels[1]


def peak_values(joints: np.ndarray, fps: int) -> tuple[np.ndarray, np.ndarray]:
    velocity = joint_velocity(joints, fps)
    speed = np.linalg.norm(velocity, axis=-1)
    acceleration = np.linalg.norm(np.diff(velocity, axis=0) * fps, axis=-1)
    return (
        np.percentile(speed, PEAK_PERCENTILE, axis=0),
        np.percentile(acceleration, PEAK_PERCENTILE, axis=0),
    )


def peak_ratio_frequency(joints: np.ndarray, fps: int) -> float:
    speed, acceleration = peak_values(joints, fps)
    moving = speed > 1e-3
    if not moving.any():
        raise ValueError("the clip has no moving joint")
    return float((acceleration[moving] / speed[moving]).max() / (2 * np.pi))


def caption_verbs(text: str) -> list[str]:
    verbs = set()
    for line in text.splitlines():
        fields = line.split("#")
        if len(fields) < 2:
            continue
        verbs.update(token.split("/")[0] for token in fields[1].split() if token.endswith("/VERB"))
    return sorted(verbs)


def amass_built_train_clips(data: pathlib.Path) -> list[str]:
    manifest = json.loads((data / "index_manifest.json").read_text(encoding="utf-8"))
    filled = {str(name).removesuffix(".npy") for name in manifest["missing_names"]}
    names = (data / "train.txt").read_text(encoding="utf-8").split()
    return [name for name in names if not name.startswith("M") and name not in filled]


def clip_row(data: pathlib.Path, name: str, fps: int) -> dict[str, object] | None:
    joints = np.load(data / "joints" / f"{name}.npy")
    if joints.shape[0] < MIN_SECONDS * fps:
        return None
    speed, acceleration = peak_values(joints, fps)
    f95, f99 = energy_frequencies(joint_velocity(joints, fps), fps)
    text = (data / "texts" / f"{name}.txt").read_text(encoding="utf-8")
    return {
        "name": name,
        "frames": joints.shape[0],
        "seconds": round(joints.shape[0] / fps, 3),
        "f95_hz": round(f95, 3),
        "f99_hz": round(f99, 3),
        "peak_ratio_hz": round(peak_ratio_frequency(joints, fps), 3),
        "peak_speed_m_s": round(float(speed.max()), 4),
        "peak_acceleration_m_s2": round(float(acceleration.max()), 3),
        "verbs": " ".join(caption_verbs(text)),
    }


def summary(rows: list[dict[str, object]], skipped: int) -> dict[str, object]:
    f95 = np.array([row["f95_hz"] for row in rows], dtype=float)
    f99 = np.array([row["f99_hz"] for row in rows], dtype=float)
    quantiles = (50, 90, 99)
    return {
        "clips": len(rows),
        "skipped_shorter_than_s": {"seconds": MIN_SECONDS, "count": skipped},
        "f95_hz_percentiles": {q: round(float(np.percentile(f95, q)), 3) for q in quantiles},
        "f99_hz_percentiles": {q: round(float(np.percentile(f99, q)), 3) for q in quantiles},
        "share_f95_above_10_hz": round(float((f95 > TWENTY_FPS_NYQUIST).mean()), 4),
        "share_f99_above_10_hz": round(float((f99 > TWENTY_FPS_NYQUIST).mean()), 4),
    }


def main() -> None:
    arguments = parse_arguments()
    names = amass_built_train_clips(arguments.data)
    rows = [row for name in names if (row := clip_row(arguments.data, name, arguments.fps))]
    arguments.out.mkdir(parents=True, exist_ok=True)
    table = arguments.out / f"clips_{arguments.fps}fps.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result = summary(rows, len(names) - len(rows))
    (arguments.out / f"summary_{arguments.fps}fps.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
