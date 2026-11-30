import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "research" / "submovements.py"
FPS = 60


def analysis(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("submovements", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def minimum_jerk_steps(duration: float, count: int, distance: float = 0.3) -> np.ndarray:
    frames = round(duration * FPS)
    phase = np.arange(frames) / frames
    step = distance * (10 * phase**3 - 15 * phase**4 + 6 * phase**5)
    path = np.concatenate([step + index * distance for index in range(count)])
    return np.stack([path, np.zeros_like(path), np.zeros_like(path)], axis=-1)


@pytest.mark.parametrize("duration", [0.3, 0.4, 0.6])
def test_back_to_back_submovements_give_their_duration(monkeypatch, duration):
    module = analysis(monkeypatch)
    speed = module.smoothed_speed(minimum_jerk_steps(duration, 8), FPS, 10.0)
    durations = module.submovement_durations(speed, FPS)
    assert durations.size == 6
    assert np.median(durations) == pytest.approx(duration, abs=1.5 / FPS)


def test_still_joint_has_no_submovement(monkeypatch):
    module = analysis(monkeypatch)
    speed = module.smoothed_speed(np.zeros((240, 3)), FPS, 10.0)
    assert module.submovement_durations(speed, FPS).size == 0


def test_cutoff_at_or_above_nyquist_fails(monkeypatch):
    module = analysis(monkeypatch)
    with pytest.raises(ValueError, match="Nyquist"):
        module.smoothed_speed(np.zeros((240, 3)), FPS, 30.0)


def test_empty_summary_fails_loud(monkeypatch):
    module = analysis(monkeypatch)
    with pytest.raises(ValueError, match="no submovement"):
        module.joint_summary(np.zeros(0), 1.0)
