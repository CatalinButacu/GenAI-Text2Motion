import numpy as np
from scipy.interpolate import CubicSpline

from text2motion.motion import representation
from text2motion.motion.recovery import recover_skeleton, resample_features

ROOT_HEIGHT = 3


def encoded_at(joints: np.ndarray, fps: int) -> np.ndarray:
    params = representation.feature_params(representation.target_offsets(joints), fps)
    return representation.encode_joints(joints, params)[0]


def upsampled(joints: np.ndarray, factor: int) -> np.ndarray:
    times = np.arange(joints.shape[0])
    dense = np.arange((joints.shape[0] - 1) * factor + 1) / factor
    return CubicSpline(times, joints, axis=0)(dense)


def test_the_facing_smoothing_lasts_one_second_at_every_frame_rate(synthetic_joints):
    offsets = representation.target_offsets(synthetic_joints)

    widths = [representation.feature_params(offsets, fps).facing_sigma_frames for fps in (20, 60)]

    assert widths == [20, 60]


def test_the_same_rate_returns_the_features_unchanged(synthetic_joints):
    features = encoded_at(synthetic_joints, 20)

    assert resample_features(features, 20, 20) is features


def test_30_fps_features_resampled_to_20_fps_follow_the_motion(synthetic_joints):
    dense = upsampled(synthetic_joints, 3)[::2]

    resampled = recover_skeleton(resample_features(encoded_at(dense, 30), 30, 20))
    direct = recover_skeleton(encoded_at(synthetic_joints, 20))

    frames = min(len(resampled), len(direct))
    assert frames >= len(direct) - 2
    error = np.abs(resampled[:frames] - direct[:frames])
    assert float(error.mean()) < 0.005
    assert float(error.max()) < 0.02


def test_60_fps_features_resampled_to_20_fps_match_a_direct_20_fps_encoding(synthetic_joints):
    dense = encoded_at(upsampled(synthetic_joints, 3), 60)
    kept_frames = (len(dense) - 1) // 3 + 1
    direct = encoded_at(synthetic_joints[:kept_frames], 20)

    resampled = resample_features(dense, 60, 20)

    assert resampled.shape == direct.shape
    np.testing.assert_allclose(resampled, direct, atol=1e-4)
