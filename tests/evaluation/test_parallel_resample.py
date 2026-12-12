from pathlib import Path

import numpy as np
import pytest

from text2motion.evaluation import embeddings
from text2motion.motion.recovery import resample_features

VIEW_30 = Path("data/views/HumanML3D_120fps_to_30fps_stride/new_joint_vecs")


class RecordingPool:
    used = 0

    def __init__(self, workers: int) -> None:
        RecordingPool.used += 1

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def map(self, function, *iterables, chunksize: int):
        return map(function, *iterables)


def test_a_non_positive_frame_rate_is_refused():
    with pytest.raises(ValueError, match="source_fps"):
        embeddings.resampled_for_matcher([], 0)


def test_only_non_stride_rates_with_enough_clips_use_the_pool(monkeypatch):
    monkeypatch.setattr(embeddings, "ProcessPoolExecutor", RecordingPool)
    monkeypatch.setattr(embeddings, "resample_features", lambda item, source, target: item)
    clips = [np.zeros((4, 2), np.float32)] * embeddings.PARALLEL_MIN_CLIPS
    RecordingPool.used = 0
    embeddings.resampled_for_matcher(clips, 60)
    embeddings.resampled_for_matcher(clips[:3], 30)
    assert RecordingPool.used == 0
    assert len(embeddings.resampled_for_matcher(clips, 30)) == len(clips)
    assert RecordingPool.used == 1


@pytest.mark.slow
def test_parallel_resampling_matches_serial_resampling_on_real_clips():
    clips = [np.load(path) for path in sorted(VIEW_30.glob("0*.npy"))[:80]]
    parallel = embeddings.resampled_for_matcher(clips, 30)
    serial = [resample_features(clip, 30, 20) for clip in clips]
    assert all(np.array_equal(a, b) for a, b in zip(parallel, serial, strict=True))
