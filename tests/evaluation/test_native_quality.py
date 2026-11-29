import numpy as np
import pytest
from tests.evaluation.test_metric_frame_rate import walking_joints

from text2motion.evaluation.contracts import GenerationEvaluationReport, GenerationEvaluationSet
from text2motion.evaluation.metrics import motion_quality_metrics
from text2motion.evaluation.quality import rates
from text2motion.evaluation.quality.rates import clip_quality, native_rate_quality, set_quality


def test_at_20_fps_the_native_set_is_the_common_set_in_units_per_second():
    joints = walking_joints(200, 20)

    common, native = motion_quality_metrics(joints), native_rate_quality(joints, 20)

    assert native["mean_acceleration_m_per_s2"] == pytest.approx(
        common["mean_acceleration_cm_per_frame2"] * 400 / 100
    )
    assert native["mean_jerk_m_per_s3"] == pytest.approx(
        common["mean_jerk_cm_per_frame3"] * 8000 / 100
    )
    for key in ("frames_over_acceleration_limit_pct", "root_teleports", "foot_skate_m_per_s"):
        assert native[key] == pytest.approx(common[key])


def test_smooth_motion_has_the_same_acceleration_at_60_and_20_fps():
    native = native_rate_quality(walking_joints(600, 60), 60)
    common = native_rate_quality(walking_joints(200, 20), 20)

    assert native["mean_acceleration_m_per_s2"] == pytest.approx(
        common["mean_acceleration_m_per_s2"], rel=0.05
    )


def test_jitter_shows_in_the_native_set_and_not_in_the_common_set():
    joints = walking_joints(600, 60)
    jittered = joints + np.random.default_rng(0).normal(scale=0.002, size=joints.shape)

    native_gain = (
        native_rate_quality(jittered, 60)["mean_jerk_m_per_s3"]
        / native_rate_quality(joints, 60)["mean_jerk_m_per_s3"]
    )
    common_gain = (
        motion_quality_metrics(jittered, 60)["mean_jerk_cm_per_frame3"]
        / motion_quality_metrics(joints, 60)["mean_jerk_cm_per_frame3"]
    )

    assert native_gain > common_gain


def test_a_set_reports_both_rates_for_generated_and_real_clips(monkeypatch):
    monkeypatch.setattr(rates, "recover_skeleton", lambda features: features)
    clip = walking_joints(300, 60)
    split = GenerationEvaluationSet(["a"], [clip], [clip], [[["a"]]], ["a"], 1, {})

    quality = set_quality(split, 60)

    assert quality["quality_native_fps"] == 60.0
    assert quality["reference_quality_native_fps"] == 60.0
    assert (
        quality["quality_20fps_foot_skate_m_per_s"]
        == quality["reference_quality_20fps_foot_skate_m_per_s"]
    )
    assert len(quality) == 2 * (6 + 6 + 1)


def test_no_clips_fail():
    with pytest.raises(ValueError, match="at least one clip"):
        clip_quality([], 60)


def test_the_report_dictionary_includes_the_quality_scores():
    report = GenerationEvaluationReport(
        1,
        1,
        0.1,
        (0.5, 0.6, 0.7),
        9.0,
        2.0,
        3.0,
        0.0,
        (0.0, 0.0, 0.0),
        0.0,
        0.0,
        quality={"quality_native_fps": 60.0},
    )

    assert report.as_dict()["quality_native_fps"] == 60.0
    assert "quality" not in report.as_dict()
