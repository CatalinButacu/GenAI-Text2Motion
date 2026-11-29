import numpy as np
import pytest

from text2motion.dataset.contracts import MotionDataConfig
from text2motion.dataset.fixture import build_fixture_dataset
from text2motion.dataset.training.captioned import CaptionedMotionDataset, CombinedCaptionedDataset
from text2motion.dataset.training.module import MotionDataModule
from text2motion.motion.contracts import Split
from text2motion.motion.storage import MEAN_FILE


def two_sources(tmp_path):
    primary, extra = tmp_path / "primary", tmp_path / "extra"
    build_fixture_dataset(primary)
    build_fixture_dataset(extra)
    np.save(extra / MEAN_FILE, np.load(extra / MEAN_FILE) + 100.0)
    module = MotionDataModule(
        primary,
        MotionDataConfig(mirror_augment=False),
        seed=0,
        extra_train=((extra, extra / "texts"),),
    )
    return module, primary, extra


def test_training_reads_both_sources_and_validation_only_the_first(tmp_path):
    module, primary, _ = two_sources(tmp_path)
    alone = CaptionedMotionDataset(
        primary, MotionDataConfig(mirror_augment=False), Split.TRAIN, seed=0
    )

    train = module.captioned_dataset(Split.TRAIN)
    validation = module.captioned_dataset(Split.VALIDATION)

    assert isinstance(train, CombinedCaptionedDataset)
    assert len(train) == 2 * len(alone)
    assert isinstance(validation, CaptionedMotionDataset)


def test_the_second_source_is_normalised_with_the_first_source_statistics(tmp_path):
    module, primary, _ = two_sources(tmp_path)

    train = module.captioned_dataset(Split.TRAIN)

    assert isinstance(train, CombinedCaptionedDataset)
    assert train.parts[1].scaler is train.parts[0].scaler
    np.testing.assert_array_equal(train.scaler.mean, np.load(primary / MEAN_FILE))


def test_clip_weighting_with_two_sources_fails(tmp_path):
    _, primary, extra = two_sources(tmp_path)
    first = CaptionedMotionDataset(
        primary, MotionDataConfig(mirror_augment=False), Split.TRAIN, seed=0
    )
    second = CaptionedMotionDataset(
        extra, MotionDataConfig(mirror_augment=False), Split.TRAIN, seed=0
    )
    first._clip_weights = np.ones(len(first))

    with pytest.raises(ValueError, match="several training sources"):
        CombinedCaptionedDataset(first, second)
