import json

import numpy as np
import pytest

from text2motion.dataset.sources.humanml3d.build import open_layout, prepared_layout
from text2motion.dataset.views import (
    VIEW_MANIFEST,
    ensure_rate_view,
    existing_view,
    frame_stride,
    view_folder,
    view_joints,
)
from text2motion.motion.contracts import PreparationRequest

MASTER_FPS = 120


def sine_joints(frequency: float, seconds: float = 4.0, fps: int = MASTER_FPS) -> np.ndarray:
    times = np.arange(int(seconds * fps)) / fps
    joints = np.zeros((times.size, 22, 3), np.float32)
    joints[:, 20, 0] = 0.1 * np.sin(2 * np.pi * frequency * times)
    return joints


def test_the_stride_is_the_number_of_master_frames_per_kept_frame():
    assert frame_stride(120, 60) == 2
    assert frame_stride(120, 20) == 6
    assert frame_stride(120, 120) == 1
    assert frame_stride(120, 50) is None
    with pytest.raises(ValueError, match="above the master"):
        frame_stride(120, 240)


def test_a_divisor_rate_keeps_every_nth_master_frame_exactly():
    joints = sine_joints(2.0)

    np.testing.assert_array_equal(view_joints(joints, MASTER_FPS, 20, "stride"), joints[::6])


def test_lowpass_removes_motion_above_the_new_nyquist_frequency():
    fast = sine_joints(14.0)

    aliased = view_joints(fast, MASTER_FPS, 20, "stride")
    filtered = view_joints(fast, MASTER_FPS, 20, "lowpass")

    assert np.abs(aliased[:, 20, 0]).max() > 0.05
    assert np.abs(filtered[10:-10, 20, 0]).max() < 0.01


def test_a_rate_that_does_not_divide_the_master_is_resampled():
    joints = sine_joints(1.0)

    resampled = view_joints(joints, MASTER_FPS, 50, "stride")

    assert resampled.shape[0] == (joints.shape[0] - 1) * 50 // MASTER_FPS + 1


def test_an_unknown_method_fails():
    with pytest.raises(ValueError, match="method"):
        view_joints(sine_joints(1.0), MASTER_FPS, 20, "nearest")


def test_the_view_folder_names_the_master_rate_and_method(tmp_path):
    folder = view_folder(tmp_path / "views", tmp_path / "HumanML3D_120fps", 20, "stride")

    assert folder.name == "HumanML3D_120fps_to_20fps_stride"


def test_a_view_from_another_recipe_fails(tmp_path):
    (tmp_path / VIEW_MANIFEST).write_text(json.dumps({"fps": 20}), encoding="utf-8")

    with pytest.raises(ValueError, match="another recipe"):
        existing_view(tmp_path, {"fps": 60})
    assert existing_view(tmp_path, {"fps": 20}) is True


def test_a_master_with_features_at_the_requested_rate_is_used_directly(tmp_path):
    master = tmp_path / "HumanML3D_60fps"
    master.mkdir()
    for name in ("index_manifest.json", "features_manifest.json"):
        (master / name).write_text(json.dumps({"recipe": {"fps": 60}}), encoding="utf-8")

    assert ensure_rate_view(master, 60, "stride", tmp_path / "views") == master


def test_a_view_at_30_fps_opens_its_folder_without_the_index_rate_check(tmp_path):
    request = PreparationRequest(out_dir=tmp_path / "view30", fps=30)

    with pytest.raises(ValueError, match="index frames"):
        open_layout(request)
    assert prepared_layout(request).joints.is_dir()
