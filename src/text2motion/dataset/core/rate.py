from __future__ import annotations

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

LOWPASS_ORDER = 4
REQUIRED_FPS_SCALE = 0.0133
PEAK_PERCENTILE = 99


def lowpass(joints: np.ndarray, fps: float, cutoff_hz: float) -> np.ndarray:
    sos = np.asarray(butter(LOWPASS_ORDER, cutoff_hz, fs=fps, output="sos"))
    return sosfiltfilt(sos, joints.astype(np.float64), axis=0)


def downsample(joints: np.ndarray, source_fps: int, target_fps: int) -> np.ndarray:
    if source_fps == target_fps:
        return joints
    if source_fps % target_fps == 0:
        return joints[:: source_fps // target_fps]
    return resample_poly(joints, target_fps, source_fps, axis=0, padtype="line")


def peak_acceleration(joints: np.ndarray, fps: int) -> float:
    acceleration = np.diff(joints.astype(np.float64), n=2, axis=0) * fps**2
    magnitude = np.linalg.norm(acceleration, axis=-1)
    return float(np.percentile(magnitude, PEAK_PERCENTILE, axis=0).max())


def required_fps(peak_acceleration_m_s2: float, tolerance_m: float) -> float:
    if tolerance_m <= 0:
        raise ValueError(f"the position tolerance must be positive, got {tolerance_m} m")
    return float(np.sqrt(REQUIRED_FPS_SCALE * peak_acceleration_m_s2 / tolerance_m))
