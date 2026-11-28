import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "research" / "frame_rate_formula.py"


def formula(monkeypatch):
    spec = importlib.util.spec_from_file_location("frame_rate_formula", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_the_fitted_scale_recovers_a_known_constant(monkeypatch):
    module = formula(monkeypatch)
    shape = np.array([1.0, 2.0, 5.0, 10.0])

    assert module.fit_scale(shape, 0.3 * shape) == pytest.approx(0.3)


def test_the_spline_rule_gives_the_needed_rate_for_a_tolerance(monkeypatch):
    module = formula(monkeypatch)
    acceleration, speed, tolerance = 40.0, 2.0, 0.01
    rate = module.spline_rule_fps(acceleration, speed, tolerance, scale=5 / 384)
    omega = acceleration / speed

    assert (5 / 384) * acceleration * omega**2 / rate**4 == pytest.approx(tolerance)


def test_every_rule_predicts_a_larger_error_at_a_lower_rate(monkeypatch):
    module = formula(monkeypatch)
    for rule in module.RULES.values():
        assert rule(30.0, 1.5, 10) > rule(30.0, 1.5, 20)
