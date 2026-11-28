import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "research" / "downsample_error.py"
FPS = 60


def analysis(monkeypatch):
    spec = importlib.util.spec_from_file_location("downsample_error", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def sine_clip(frequency: float, seconds: float = 6.0) -> np.ndarray:
    times = np.arange(int(seconds * FPS)) / FPS
    clip = np.zeros((times.size, 22, 3), np.float32)
    clip[:, 20, 0] = 0.1 * np.sin(2 * np.pi * frequency * times)
    return clip


def test_a_slow_sine_comes_back_from_30_fps_almost_exactly(monkeypatch):
    module = analysis(monkeypatch)

    errors = module.rate_errors(sine_clip(4.0), FPS, 30)

    assert errors["p99_position_cm"] < 0.1


def test_a_sine_sampled_below_its_nyquist_rate_comes_back_badly(monkeypatch):
    module = analysis(monkeypatch)

    errors = module.rate_errors(sine_clip(4.0), FPS, 6)

    assert errors["p99_position_cm"] > 5.0


def test_the_required_rate_is_the_lowest_rate_within_the_tolerance(monkeypatch):
    module = analysis(monkeypatch)
    by_rate = {10: 3.0, 12: 1.5, 15: 0.8, 20: 0.4, 30: 0.1}

    assert module.required_rate(by_rate, 1.0) == 15
    assert module.required_rate(by_rate, 0.05) is None


def test_acceleration_error_grows_when_fewer_frames_are_kept(monkeypatch):
    module = analysis(monkeypatch)

    dense = module.rate_errors(sine_clip(4.0), FPS, 30)
    sparse = module.rate_errors(sine_clip(4.0), FPS, 10)

    assert dense["relative_acceleration_error"] < 0.1
    assert sparse["relative_acceleration_error"] > dense["relative_acceleration_error"]


def test_contact_onsets_are_matched_to_the_nearest_restored_onset(monkeypatch):
    module = analysis(monkeypatch)
    reference = np.zeros((10, 1), bool)
    reference[2:5, 0] = True
    reference[7:, 0] = True
    restored = np.zeros((10, 1), bool)
    restored[3:5, 0] = True
    restored[7:, 0] = True

    assert module.onset_shifts_ms(reference, restored, 50) == [20.0, 0.0]


def test_a_rate_that_does_not_divide_the_source_rate_fails(monkeypatch):
    module = analysis(monkeypatch)

    with pytest.raises(ValueError, match="divide"):
        module.rate_errors(sine_clip(4.0), FPS, 25)
