# .\.venv\Scripts\python.exe scripts/research/frame_rate_formula.py [--fps 60]
import argparse
import csv
import json
import pathlib
from collections.abc import Callable
from types import MappingProxyType

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
SINE_SPLINE_SCALE = 5 / 384
FIT_RATES = (10, 20)
CM_PER_M = 100


def speed_rule(acceleration: float, speed: float, rate: float) -> float:
    return speed / rate


def ratio_rule(acceleration: float, speed: float, rate: float) -> float:
    return acceleration / rate**2


def spline_rule(acceleration: float, speed: float, rate: float) -> float:
    omega = acceleration / speed
    return acceleration * omega**2 / rate**4


RULES: MappingProxyType[str, Callable[[float, float, float], float]] = MappingProxyType(
    {"speed v/r": speed_rule, "ratio a/r^2": ratio_rule, "spline a*w^2/r^4": spline_rule}
)


def spline_rule_fps(acceleration: float, speed: float, tolerance: float, scale: float) -> float:
    return (scale * acceleration**3 / (speed**2 * tolerance)) ** 0.25


def fit_scale(shape: np.ndarray, measured: np.ndarray) -> float:
    return float(np.exp(np.median(np.log(measured) - np.log(shape))))


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit and compare frame-rate rules per clip.")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument(
        "--out", type=pathlib.Path, default=REPO / "runs" / "outputs" / "motion_frequency"
    )
    return parser.parse_args()


def joined_rows(out: pathlib.Path, fps: int) -> list[dict[str, str]]:
    with (out / f"clips_{fps}fps.csv").open(encoding="utf-8") as handle:
        peaks = {row["name"]: row for row in csv.DictReader(handle)}
    with (out / f"downsample_error_{fps}fps.csv").open(encoding="utf-8") as handle:
        errors = list(csv.DictReader(handle))
    return [{**peaks[row["name"]], **row} for row in errors if row["name"] in peaks]


def spearman(first: np.ndarray, second: np.ndarray) -> float:
    ranks = [np.argsort(np.argsort(values)) for values in (first, second)]
    return float(np.corrcoef(ranks[0], ranks[1])[0, 1])


def rule_report(rows: list[dict[str, str]], rule: Callable, rate: int) -> dict[str, float]:
    acceleration = np.array([float(row["peak_acceleration_m_s2"]) for row in rows])
    speed = np.array([float(row["peak_speed_m_s"]) for row in rows])
    measured = np.array([float(row[f"p99_position_cm_{rate}fps"]) for row in rows]) / CM_PER_M
    shape = np.array([rule(a, v, rate) for a, v in zip(acceleration, speed, strict=True)])
    scale = fit_scale(shape, measured)
    log_error = np.abs(np.log(scale * shape) - np.log(measured))
    return {
        "scale": scale,
        "spearman": round(spearman(shape, measured), 3),
        "median_factor_off": round(float(np.exp(np.median(log_error))), 3),
        "share_within_factor_2": round(float((log_error < np.log(2)).mean()), 3),
    }


def main() -> None:
    arguments = parse_arguments()
    rows = joined_rows(arguments.out, arguments.fps)
    result: dict[str, object] = {"clips": len(rows)}
    for name, rule in RULES.items():
        result[name] = {f"{rate}fps": rule_report(rows, rule, rate) for rate in FIT_RATES}
    (arguments.out / f"formula_fit_{arguments.fps}fps.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
