import pytest

from text2motion.dataset.sources.babel.index import (
    archive_member,
    babel_clips,
    index_frames,
    pose_source_path,
)
from text2motion.dataset.sources.babel.labels import BabelLabel, action_pairs, action_segments
from text2motion.dataset.sources.babel.poses import matches_babel, stored_rate
from text2motion.dataset.sources.base import swap_sides
from text2motion.dataset.splits.plan import SplitPlan

WALK = ("walk",)
TRANSITION = ("transition",)


def label(start: float, end: float, text: str, categories=WALK) -> BabelLabel:
    return BabelLabel(
        1, "BMLrub/BioMotionLab_NTroje/rub001/0001_walk_poses.npz", start, end, text, categories
    )


def test_segments_keep_actions_of_2_to_10_seconds_and_drop_transitions_and_t_poses():
    labels = [
        label(0.0, 3.0, "walk"),
        label(3.0, 4.0, "turn"),
        label(4.0, 16.0, "run"),
        label(0.0, 5.0, "transition", TRANSITION),
        label(0.0, 5.0, "t pose", ("t pose",)),
    ]

    assert [segment.text for segment in action_segments(labels)] == ["walk"]


def test_a_pair_joins_two_consecutive_actions_through_a_transition():
    labels = [
        label(0.0, 2.0, "walk"),
        label(2.0, 2.6, "transition", TRANSITION),
        label(2.6, 5.0, "sit down"),
    ]

    pairs = action_pairs(labels)

    assert [(pair.text, pair.start, pair.end) for pair in pairs] == [
        ("walk, then sit down", 0.0, 5.0)
    ]


def test_actions_at_the_same_time_or_with_a_gap_or_the_same_text_make_no_pair():
    simultaneous = [label(0.0, 4.0, "walk"), label(0.5, 3.0, "wave")]
    gap = [label(0.0, 2.0, "walk"), label(3.0, 5.0, "sit down")]
    same = [label(0.0, 2.0, "walk"), label(2.0, 4.0, "walk")]

    assert action_pairs(simultaneous) == action_pairs(gap) == action_pairs(same) == []


def test_index_frames_are_20_fps_frames_after_the_head_trim():
    hdm05 = "./pose_data/HDM05/dg/HDM_dg_01_stageii.npy"

    assert index_frames("./pose_data/BMLrub/rub001/a_stageii.npy", 1.0, 4.0) == (20, 80)
    assert index_frames(hdm05, 4.0, 7.0) == (20, 80)
    assert index_frames(hdm05, 1.0, 4.0) is None


def test_a_known_recording_keeps_its_humanml3d_path_and_a_new_one_names_the_archive_file():
    feat_p = "BMLrub/BioMotionLab_NTroje/rub001/0001_walk_poses.npz"
    known = {
        "bmlrub/rub001/0001_walk": "./pose_data/BioMotionLab_NTroje/rub001/0001_walk_poses.npy"
    }

    assert pose_source_path(feat_p, known) == known["bmlrub/rub001/0001_walk"]
    assert archive_member("MPIHDM05/dg/HDM_dg_01_poses.npz") == "HDM05/dg/HDM_dg_01_stageii.npz"
    assert pose_source_path(feat_p, {}) == "./pose_data/BMLrub/rub001/0001_walk_stageii.npy"


def test_a_sequence_whose_recording_is_in_val_or_test_gives_no_clip():
    plan = SplitPlan(
        split_of={"000001": "test", "000002": "train"},
        source_of={
            "000001": "./pose_data/BioMotionLab_NTroje/rub001/0001_walk_poses.npy",
            "000002": "./pose_data/BioMotionLab_NTroje/rub002/0002_run_poses.npy",
        },
    )
    annotation = {
        "labels": [{"raw_label": "Walk", "act_cat": ["walk"], "start_t": 0.0, "end_t": 3.0}]
    }
    sequences = {
        1: {
            "babel_sid": 1,
            "feat_p": "BMLrub/BioMotionLab_NTroje/rub001/0001_walk_poses.npz",
            "annotations": [annotation],
        },
        2: {
            "babel_sid": 2,
            "feat_p": "BMLrub/BioMotionLab_NTroje/rub002/0002_run_poses.npz",
            "annotations": [annotation],
        },
    }

    clips, counts = babel_clips(sequences, plan)

    assert counts["sequences_held_out"] == 1
    assert [(clip.sid, texts) for clip, texts in clips] == [(2, ["walk"])]


def test_mirrored_captions_swap_left_and_right():
    assert swap_sides("turn left, then raise right hand") == "turn right, then raise left hand"


@pytest.mark.parametrize(
    ("label_clock_frames", "rate"), [(1200, 120), (1440, 100), (2400, 60), (1800, None)]
)
def test_the_stored_rate_is_read_from_the_babel_duration(label_clock_frames, rate):
    assert stored_rate(label_clock_frames, 10.0) == rate


def test_a_pose_matches_babel_within_three_percent():
    assert matches_babel(10.2, 10.0)
    assert not matches_babel(10.5, 10.0)
    assert not matches_babel(None, 10.0)
