import json
from pathlib import Path

import numpy as np
import pytest
import torch

from text2motion.dataset.contracts import MotionDataConfig
from text2motion.dataset.long.builders import (
    LabeledRecording,
    window_labels,
    window_recording,
    window_starts,
)
from text2motion.dataset.long.registry import WEIGHTINGS, make
from text2motion.dataset.training.batching import (
    TimedMotionBatch,
    TimedMotionClip,
    collate_timed_clips,
)
from text2motion.dataset.training.captioned import LongWindowDataset, timeline_caption
from text2motion.dataset.training.module import MotionDataModule
from text2motion.motion.contracts import MotionClip
from text2motion.motion.normalization import MotionScaler
from text2motion.motion.representation import DIM

LABELS = ((0, 30, "walk"), (40, 70, "walk"), (70, 100, "sit"))


def recording(frames: int = 100, labels=LABELS) -> LabeledRecording:
    features = np.arange(frames, dtype=np.float32)[:, None].repeat(DIM, axis=1)
    return LabeledRecording(features, labels)


def scaler() -> MotionScaler:
    return MotionScaler(np.zeros(DIM, np.float32), np.ones(DIM, np.float32))


def dataset(weighting: str = "uniform", **options) -> LongWindowDataset:
    recordings = (recording(), recording(30))
    return LongWindowDataset(recordings, 50, 25, scaler(), make(WEIGHTINGS, weighting), **options)


def test_windows_cover_each_long_enough_recording_at_the_stride():
    assert window_starts((recording(), recording(30)), 50, 25) == ((0, 0), (0, 25), (0, 50))


def test_a_window_without_labels_is_skipped():
    assert window_starts((recording(100, ((0, 10, "walk"),)),), 50, 50) == ((0, 0),)


def test_window_labels_are_clipped_and_shifted_into_the_window():
    assert window_labels(recording(), 25, 50) == ((0, 5, "walk"), (15, 45, "walk"), (45, 50, "sit"))


def test_bad_window_settings_fail_loud():
    with pytest.raises(ValueError, match="positive"):
        window_starts((recording(),), 0, 10)
    with pytest.raises(ValueError, match="outside"):
        window_recording(recording(), 60, 50)


def test_the_caption_joins_the_timeline_texts_in_order_without_repeats():
    assert timeline_caption(((40, 70, "walk"), (0, 30, "walk"), (70, 100, "sit"))) == (
        "walk, then sit"
    )


def test_an_item_holds_the_window_features_timeline_and_weights():
    item = dataset("real_transitions")[1]
    assert item.clip.frame_count == 50 and item.clip.features[0, 0] == 25
    assert item.clip.caption == "walk, then sit"
    assert item.timeline == ((0, 5, "walk"), (15, 45, "walk"), (45, 50, "sit"))
    assert item.frame_weights.max() == 2.0 and item.frame_weights.min() == 1.0


def test_the_dataset_fails_loud_on_bad_input():
    with pytest.raises(IndexError, match="out of range"):
        dataset()[3]
    with pytest.raises(ValueError, match="no labeled window"):
        LongWindowDataset((recording(30),), 50, 25, scaler(), make(WEIGHTINGS, "uniform"))
    with pytest.raises(ValueError, match="transition_frames"):
        dataset(transition_frames=-1)
    with pytest.raises(ValueError, match="epoch"):
        dataset().set_epoch(-1)


def test_collate_pads_features_and_weights_and_keeps_timelines():
    short = TimedMotionClip(
        MotionClip(torch.ones(3, DIM), 3, "walk"), ((0, 3, "walk"),), torch.full((3,), 2.0)
    )
    batch = collate_timed_clips([dataset()[0], short])
    assert isinstance(batch, TimedMotionBatch) and len(batch) == 2
    assert batch.lengths.tolist() == [50, 3] and batch.frame_weights.shape == (2, 50)
    assert batch.frame_weights[1, 3:].sum() == 0 and batch.timelines[1] == ((0, 3, "walk"),)


def test_collate_refuses_weights_that_do_not_match_the_frames():
    item = TimedMotionClip(MotionClip(torch.ones(3, DIM), 3, "walk"), (), torch.ones(4))
    with pytest.raises(ValueError, match="frame weights"):
        collate_timed_clips([item])


def test_long_windows_are_off_by_default():
    data = MotionDataConfig()
    assert data.long_window_seconds == 0 and data.long_window_frames == 0


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"long_window_seconds": -1.0}, "window >= 0 and stride > 0"),
        ({"long_window_seconds": 40.0, "long_stride_seconds": 0.0}, "window >= 0 and stride > 0"),
        ({"long_window_seconds": 0.01}, "under one frame"),
        ({"long_window_seconds": 40.0, "long_weighting": "loud"}, "long_weighting"),
    ],
)
def test_bad_long_window_options_fail_loud(options, message):
    with pytest.raises(ValueError, match=message):
        MotionDataConfig(**options)


def long_view(root: Path) -> MotionDataConfig:
    (root / "new_joint_vecs").mkdir(parents=True)
    np.save(root / "new_joint_vecs" / "W1.npy", np.zeros((100, DIM), np.float32))
    (root / "train_legal.txt").write_text("W1\nMW1\n", encoding="utf-8")
    labels = root / "labels.json"
    labels.write_text(json.dumps({"W1": [[0.0, 2.0, "walk"], [2.5, 5.0, "sit"]]}))
    manifest = {"recipe": {"fps": 20}, "written": 1, "complete": True}
    (root / "features_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    np.save(root / "Mean.npy", np.zeros(DIM, np.float32))
    np.save(root / "Std.npy", np.ones(DIM, np.float32))
    return MotionDataConfig(
        long_window_seconds=2.5, long_stride_seconds=2.5, long_view=root, long_labels=labels
    )


def test_the_train_loader_serves_long_windows_when_switched_on(tmp_path):
    data = long_view(tmp_path)
    module = MotionDataModule(tmp_path, data, seed=2026)
    batch = next(iter(module.captioned_batch_loader("train", 2)))
    assert isinstance(batch, TimedMotionBatch) and batch.features.shape == (2, 50, DIM)
    assert sorted(batch.captions) == ["sit", "walk"]


def test_long_windows_refuse_extra_sources(tmp_path):
    data = long_view(tmp_path)
    module = MotionDataModule(tmp_path, data, seed=2026, extra_train=((tmp_path, tmp_path),))
    with pytest.raises(ValueError, match="cannot be combined"):
        module.long_window_batch_loader(2, True, 0)


def test_the_config_weightings_match_the_strategy_registry():
    from text2motion.dataset.contracts import LONG_WEIGHTINGS
    from text2motion.dataset.long.registry import WEIGHTINGS

    assert sorted(LONG_WEIGHTINGS) == sorted(WEIGHTINGS)
