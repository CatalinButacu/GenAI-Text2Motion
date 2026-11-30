import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from text2motion.motion.recovery import recover_skeleton
from text2motion.motion.representation import encode_joints, feature_params, target_offsets

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "research" / "tokenizer_native_scores.py"


def scores(monkeypatch):
    spec = importlib.util.spec_from_file_location("tokenizer_native_scores", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_the_interval_of_a_constant_is_the_constant(monkeypatch):
    module = scores(monkeypatch)

    mean, low, high = module.bootstrap_mean(np.full(50, 2.5))

    assert (mean, low, high) == (2.5, 2.5, 2.5)


def test_the_interval_contains_the_mean(monkeypatch):
    module = scores(monkeypatch)
    values = np.random.default_rng(2026).normal(1.0, 0.2, 400)

    mean, low, high = module.bootstrap_mean(values)

    assert low < mean < high
    assert high - low == pytest.approx(2 * 1.96 * 0.2 / 20, rel=0.25)


def test_frames_are_cut_to_whole_tokens(monkeypatch):
    module = scores(monkeypatch)

    assert module.whole_tokens(np.zeros((50, 263)), 12).shape[0] == 48
    assert module.whole_tokens(np.zeros((50, 263)), 4).shape[0] == 48


def test_a_60_fps_heldout_keeps_the_old_reference(monkeypatch, synthetic_joints):
    module = scores(monkeypatch)
    params = feature_params(target_offsets(synthetic_joints), 60)
    features = encode_joints(synthetic_joints, params)[0]

    reference = module.reference_joints(features, 60)

    np.testing.assert_array_equal(reference, recover_skeleton(features))


def test_a_120_fps_heldout_gives_a_60_fps_reference(monkeypatch, synthetic_joints):
    module = scores(monkeypatch)
    params = feature_params(target_offsets(synthetic_joints), 120)
    features = encode_joints(synthetic_joints, params)[0]

    reference = module.reference_joints(features, 120)

    kept_joints = len(range(0, features.shape[0], 2))
    assert reference.shape[0] == kept_joints - 1
