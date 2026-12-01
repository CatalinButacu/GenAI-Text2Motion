import numpy as np
import pytest

from text2motion.evaluation.metrics import fid
from text2motion.evaluation.quality.reconstruction import CachedReferenceFid


class CountingEmbedder:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def __call__(self, motions: list[np.ndarray]) -> np.ndarray:
        self.calls.append(len(motions))
        return np.stack([motion.mean(0) for motion in motions])


def clips(seed: int, count: int = 12) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(20, 4)).astype(np.float32) for _ in range(count)]


def direct_fid(reference: list[np.ndarray], reconstruction: list[np.ndarray]) -> float:
    embed = CountingEmbedder()
    return fid(embed(reference), embed(reconstruction))


def test_the_cached_score_equals_the_direct_score_for_each_reconstruction():
    scorer = CachedReferenceFid(CountingEmbedder())
    reference = clips(1)
    for seed in (2, 3, 4):
        assert scorer(reference, clips(seed)) == direct_fid(reference, clips(seed))


def test_an_equal_reference_is_embedded_once_and_each_reconstruction_every_time():
    embed = CountingEmbedder()
    scorer = CachedReferenceFid(embed)
    for seed in (2, 3):
        scorer(clips(1), clips(seed, 13))
    assert embed.calls == [12, 13, 13]


@pytest.mark.parametrize("change", ["value", "order", "length", "dtype"])
def test_a_changed_reference_is_embedded_again(change):
    embed = CountingEmbedder()
    scorer = CachedReferenceFid(embed)
    scorer(clips(1), clips(2))
    changed = clips(1)
    if change == "value":
        changed[5][3, 2] += 1.0
    if change == "order":
        changed.reverse()
    if change == "length":
        changed[0] = changed[0][:10]
    if change == "dtype":
        changed[0] = changed[0].astype(np.float64)
    assert scorer(changed, clips(2)) == direct_fid(changed, clips(2))
    assert len(embed.calls) == 4
