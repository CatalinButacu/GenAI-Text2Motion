import numpy as np
import pytest

from text2motion.dataset.core.rate import REQUIRED_FPS_SCALE, peak_acceleration, required_fps

FPS = 60


def test_the_peak_acceleration_of_a_sine_is_its_amplitude_times_omega_squared():
    times = np.arange(6 * FPS) / FPS
    joints = np.zeros((times.size, 22, 3))
    joints[:, 20, 0] = 0.1 * np.sin(2 * np.pi * 2.0 * times)

    assert peak_acceleration(joints, FPS) == pytest.approx(0.1 * (2 * np.pi * 2.0) ** 2, rel=0.02)


def test_the_required_rate_follows_the_fitted_square_root_rule():
    assert required_fps(30.0, 0.01) == pytest.approx(np.sqrt(REQUIRED_FPS_SCALE * 30.0 / 0.01))
    assert required_fps(120.0, 0.01) == pytest.approx(2 * required_fps(30.0, 0.01))


def test_a_tolerance_must_be_positive():
    with pytest.raises(ValueError, match="tolerance"):
        required_fps(30.0, 0.0)
