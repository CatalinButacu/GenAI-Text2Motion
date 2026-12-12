from typing import cast

import numpy as np

from text2motion.evaluation.evaluator import HumanMl3dGenerationEvaluator
from text2motion.evaluation.nn_matcher import GuoEvaluationResources


class CountingEvaluator(HumanMl3dGenerationEvaluator):
    def __init__(self) -> None:
        super().__init__(cast(GuoEvaluationResources, None))
        self.embedded = 0

    def compute_motion_embeddings(self, feats: list[np.ndarray]) -> np.ndarray:
        self.embedded += len(feats)
        return np.stack([np.concatenate([clip.mean(0), clip.std(0)])[:6] for clip in feats])


def clips(seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((20 + index, 3)).astype(np.float32) for index in range(12)]


def test_the_reference_set_is_embedded_once_and_scores_do_not_change():
    evaluator, plain = CountingEvaluator(), CountingEvaluator()
    reference, recon = clips(1), clips(2)
    first = evaluator.calculate_reconstruction_fid(reference, recon)
    second = evaluator.calculate_reconstruction_fid([clip.copy() for clip in reference], recon)
    assert first == second
    assert evaluator.embedded == 3 * len(reference)
    expected = plain.compute_motion_embeddings(reference), plain.compute_motion_embeddings(recon)
    from text2motion.evaluation.metrics import fid

    assert first == fid(*expected)


def test_a_different_reference_set_is_embedded_again():
    evaluator = CountingEvaluator()
    evaluator.calculate_reconstruction_fid(clips(1), clips(2))
    evaluator.calculate_reconstruction_fid(clips(3), clips(2))
    assert evaluator.embedded == 4 * 12
