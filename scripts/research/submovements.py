# .\.venv\Scripts\python.exe scripts/research/submovements.py [--data data/views/HumanML3D_120fps_to_60fps_stride] [--fps 60] [--cutoffs 6 8 10 12]
import argparse
import csv
import itertools
import json
import pathlib
from types import MappingProxyType
from typing import Any

import numpy as np
from motion_frequency import amass_built_train_clips
from scipy.signal import butter, find_peaks, sosfiltfilt

REPO = pathlib.Path(__file__).resolve().parents[2]
END_EFFECTORS = MappingProxyType(
    {"root": 0, "left_foot": 10, "right_foot": 11, "left_wrist": 20, "right_wrist": 21}
)
CUTOFFS_HZ = (6.0, 8.0, 10.0, 12.0)
FILTER_ORDER = 4
MOVING_SPEED = 0.1
PROMINENCE = 0.05
MIN_SECONDS = 2.0
BIOLOGY_RANGE_S = (0.25, 0.5)
FRAME_RATES = (20, 30, 40, 60, 120)
QUANTILES = (10, 25, 50, 75, 90)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Durations of submovements (speed pulses between speed minima) in train clips."
    )
    parser.add_argument(
        "--data",
        type=pathlib.Path,
        default=REPO / "data" / "views" / "HumanML3D_120fps_to_60fps_stride",
    )
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--cutoffs", type=float, nargs="+", default=list(CUTOFFS_HZ))
    parser.add_argument(
        "--out", type=pathlib.Path, default=REPO / "runs" / "outputs" / "submovements"
    )
    return parser.parse_args()


def smoothed_speed(positions: np.ndarray, fps: int, cutoff: float) -> np.ndarray:
    if cutoff >= fps / 2:
        raise ValueError(f"cutoff {cutoff} Hz is not below the Nyquist limit of {fps} fps")

    sections = butter(FILTER_ORDER, cutoff / (fps / 2), output="sos")
    smooth = sosfiltfilt(sections, positions.astype(np.float64), axis=0)
    return np.linalg.norm(np.diff(smooth, axis=0), axis=-1) * fps


def submovement_durations(speed: np.ndarray, fps: int) -> np.ndarray:
    peaks, _ = find_peaks(speed, height=MOVING_SPEED, prominence=PROMINENCE)

    if peaks.size < 3:
        return np.zeros(0)

    bounds = [left + int(np.argmin(speed[left:right])) for left, right in itertools.pairwise(peaks)]
    return np.diff(np.asarray(bounds, dtype=np.float64)) / fps


def moving_seconds(speed: np.ndarray, fps: int) -> float:
    return float((speed > MOVING_SPEED).sum()) / fps


def clip_durations(
    joints: np.ndarray, fps: int, cutoff: float
) -> dict[str, tuple[np.ndarray, float]]:
    result = {}

    for name, joint in END_EFFECTORS.items():
        speed = smoothed_speed(joints[:, joint], fps, cutoff)
        result[name] = (submovement_durations(speed, fps), moving_seconds(speed, fps))

    return result


def joint_summary(durations: np.ndarray, moving: float) -> dict[str, object]:
    if durations.size == 0:
        raise ValueError("no submovement was found; check the speed thresholds")

    low, high = BIOLOGY_RANGE_S
    median = float(np.median(durations))
    return {
        "submovements": int(durations.size),
        "seconds_percentiles": {q: round(float(np.percentile(durations, q)), 3) for q in QUANTILES},
        "share_in_0_25_to_0_5_s": round(
            float(((durations >= low) & (durations <= high)).mean()), 4
        ),
        "per_moving_second": round(durations.size / moving, 3),
        "median_frames_at": {fps: round(median * fps, 1) for fps in FRAME_RATES},
    }


def collect(data: pathlib.Path, names: list[str], fps: int, cutoff: float) -> dict[str, Any]:
    durations: dict[str, list[np.ndarray]] = {name: [] for name in END_EFFECTORS}
    moving = dict.fromkeys(END_EFFECTORS, 0.0)
    clips = 0

    for name in names:
        joints = np.load(data / "joints" / f"{name}.npy")

        if joints.shape[0] < MIN_SECONDS * fps:
            continue

        clips += 1

        for joint, (values, seconds) in clip_durations(joints, fps, cutoff).items():
            durations[joint].append(values)
            moving[joint] += seconds

    joints = {
        name: joint_summary(np.concatenate(durations[name]), moving[name]) for name in END_EFFECTORS
    }
    return {"cutoff_hz": cutoff, "clips": clips, "joints": joints}


def table_rows(results: list[dict[str, Any]]) -> list[dict[str, object]]:
    rows = []

    for result in results:
        for joint, values in result["joints"].items():
            percentiles = values["seconds_percentiles"]
            rows.append(
                {
                    "cutoff_hz": result["cutoff_hz"],
                    "joint": joint,
                    "submovements": values["submovements"],
                    "p25_s": percentiles[25],
                    "median_s": percentiles[50],
                    "p75_s": percentiles[75],
                    "share_0_25_to_0_5_s": values["share_in_0_25_to_0_5_s"],
                    "per_moving_second": values["per_moving_second"],
                }
            )

    return rows


def main() -> None:
    arguments = parse_arguments()
    names = amass_built_train_clips(arguments.data)
    results = [
        collect(arguments.data, names, arguments.fps, cutoff) for cutoff in arguments.cutoffs
    ]
    arguments.out.mkdir(parents=True, exist_ok=True)
    rows = table_rows(results)

    with (arguments.out / f"submovements_{arguments.fps}fps.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    text = json.dumps(results, indent=2)
    (arguments.out / f"summary_{arguments.fps}fps.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
