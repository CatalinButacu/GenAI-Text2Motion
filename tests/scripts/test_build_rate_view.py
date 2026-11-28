import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "dataset" / "build_rate_view.py"
MASTER_FPS = 60


def view(monkeypatch):
    spec = importlib.util.spec_from_file_location("build_rate_view", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def sine_joints(frequency: float, seconds: float = 4.0) -> np.ndarray:
    times = np.arange(int(seconds * MASTER_FPS)) / MASTER_FPS
    joints = np.zeros((times.size, 22, 3), np.float32)
    joints[:, 20, 0] = 0.1 * np.sin(2 * np.pi * frequency * times)
    return joints


def test_a_divisor_rate_keeps_every_nth_master_frame_exactly(monkeypatch):
    module = view(monkeypatch)
    joints = sine_joints(2.0)

    np.testing.assert_array_equal(module.view_joints(joints, MASTER_FPS, 20, "stride"), joints[::3])


def test_lowpass_removes_motion_above_the_new_nyquist_frequency(monkeypatch):
    module = view(monkeypatch)
    fast = sine_joints(14.0)

    aliased = module.view_joints(fast, MASTER_FPS, 20, "stride")
    filtered = module.view_joints(fast, MASTER_FPS, 20, "lowpass")

    assert np.abs(aliased[:, 20, 0]).max() > 0.05
    assert np.abs(filtered[10:-10, 20, 0]).max() < 0.01


def test_a_rate_that_does_not_divide_the_master_is_resampled(monkeypatch):
    module = view(monkeypatch)
    joints = sine_joints(1.0)

    resampled = module.view_joints(joints, MASTER_FPS, 50, "stride")

    assert resampled.shape[0] == (joints.shape[0] - 1) * 50 // MASTER_FPS + 1


def test_a_rate_above_the_master_rate_fails(monkeypatch):
    module = view(monkeypatch)

    with pytest.raises(ValueError, match="above the master"):
        module.view_joints(sine_joints(1.0), MASTER_FPS, 120, "stride")
