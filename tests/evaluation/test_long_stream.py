from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scripts.evaluation import long_stream


def test_memory_policies_hold_full_context_window_and_reset_within_the_window():
    full, window, reset = long_stream.memory_policies(35)
    assert (full.anchor_every, full.anchor_context) == (0, 0)
    assert (window.name, window.anchor_every, window.anchor_context) == ("window_35", 1, 35)
    assert reset.name == "reset_19_keep_16"
    assert reset.anchor_every + reset.anchor_context == 35


def test_memory_policies_reject_a_window_not_above_the_shared_context():
    with pytest.raises(ValueError, match="exceed"):
        long_stream.memory_policies(16)


def test_segment_frame_count_follows_the_downsample_and_the_evaluator_range():
    assert long_stream.segment_frame_count(50, 2) == 100
    with pytest.raises(ValueError, match="40..196"):
        long_stream.segment_frame_count(50, 4)
    with pytest.raises(ValueError, match="40..196"):
        long_stream.segment_frame_count(10, 2)


def arguments(tmp_path: Path, **changes) -> Namespace:
    values = {"prompts": 64, "segments": 12, "batch_size": 8, "out_path": tmp_path / "out.json"}
    return Namespace(**{**values, **changes})


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"prompts": 40}, "multiple"),
        ({"segments": 1}, "two segments"),
        ({"batch_size": 0}, "positive"),
    ],
)
def test_check_args_rejects_bad_values(tmp_path: Path, changes: dict, message: str):
    with pytest.raises(ValueError, match=message):
        long_stream.check_args(arguments(tmp_path, **changes))


def test_check_args_refuses_to_overwrite_a_report(tmp_path: Path):
    (tmp_path / "out.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        long_stream.check_args(arguments(tmp_path))


def test_segment_fids_score_each_segment_against_the_same_reference():
    rng = np.random.default_rng(0)
    real = rng.normal(size=(64, 4))
    features = [np.concatenate([np.zeros((10, 4)), np.full((10, 4), 5.0)]) for _ in range(64)]
    evaluator = SimpleNamespace(
        compute_motion_embeddings=lambda clips: (
            np.stack([clip.mean(0) for clip in clips]) + rng.normal(size=(len(clips), 4))
        )
    )
    first, second = long_stream.segment_fids(features, evaluator, real, 2, 10)
    assert first < second
