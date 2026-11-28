import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "research" / "motion_frequency.py"
FPS = 60


def analysis(monkeypatch):
    spec = importlib.util.spec_from_file_location("motion_frequency", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def sine_clip(frequency: float, seconds: float = 8.0) -> np.ndarray:
    times = np.arange(int(seconds * FPS)) / FPS
    clip = np.zeros((times.size, 22, 3), np.float32)
    clip[:, 20, 0] = 0.3 * np.sin(2 * np.pi * frequency * times)
    return clip


@pytest.mark.parametrize("frequency", [1.5, 4.0, 9.0])
def test_the_energy_frequency_of_a_sine_is_its_frequency(monkeypatch, frequency):
    module = analysis(monkeypatch)

    f95, f99 = module.energy_frequencies(module.joint_velocity(sine_clip(frequency), FPS), FPS)

    assert f95 == pytest.approx(frequency, abs=0.3)
    assert f99 == pytest.approx(frequency, abs=0.5)


@pytest.mark.parametrize("frequency", [1.5, 4.0, 9.0])
def test_the_peak_ratio_estimate_of_a_sine_is_its_frequency(monkeypatch, frequency):
    module = analysis(monkeypatch)

    estimate = module.peak_ratio_frequency(sine_clip(frequency), FPS)

    assert estimate == pytest.approx(frequency, rel=0.05)


def test_verbs_are_read_from_the_tagged_captions(monkeypatch):
    module = analysis(monkeypatch)
    text = (
        "a man kicks with his left leg.#a/DET man/NOUN kick/VERB with/ADP his/DET leg/NOUN#0#0\n"
        "a person walks then jumps.#a/DET person/NOUN walk/VERB then/ADV jump/VERB#0#0\n"
    )

    assert module.caption_verbs(text) == ["jump", "kick", "walk"]
