import numpy as np
import pytest

from text2motion.evaluation.metrics import motion_quality_metrics, sharpness_statistics
from text2motion.evaluation.transition.statistics import transition_statistics
from text2motion.motion import representation


def walking_joints(frames: int, fps: int) -> np.ndarray:
    times = np.arange(frames) / fps
    joints = np.tile(representation.RAW_OFFSETS.astype(np.float64)[None] * 0.3, (frames, 1, 1))
    for chain in representation.KINEMATIC_CHAINS:
        for index in range(1, len(chain)):
            joints[:, chain[index]] += joints[:, chain[index - 1]]
    joints[..., 1] -= joints[..., 1].min() - 0.01
    joints[:, (7, 8, 10, 11), 1] += 0.03 * np.abs(np.sin(2 * np.pi * times))[:, None]
    joints[:, :, 0] += 0.8 * times[:, None]
    joints[:, 20, 2] += 0.2 * np.sin(2 * np.pi * 1.5 * times)
    return joints


def test_quality_metrics_at_60_fps_equal_those_of_every_third_frame():
    dense = walking_joints(300, 60)

    assert motion_quality_metrics(dense, fps=60) == motion_quality_metrics(dense[::3])


def test_sharpness_at_60_fps_equals_that_of_every_third_frame():
    dense = walking_joints(300, 60)

    assert sharpness_statistics(dense, fps=60) == sharpness_statistics(dense[::3])


def test_transition_statistics_convert_the_boundary_and_window_to_20_fps():
    dense = walking_joints(300, 60)

    at_60 = transition_statistics(dense, 150, 90, fps=60)

    assert at_60 == transition_statistics(dense[::3], 50, 30)


def test_a_frame_rate_that_is_not_a_multiple_of_20_fails():
    with pytest.raises(ValueError, match="multiple of 20"):
        motion_quality_metrics(walking_joints(100, 50), fps=50)
