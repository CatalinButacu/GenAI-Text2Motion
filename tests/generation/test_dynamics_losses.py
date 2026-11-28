from typing import cast

import pytest
import torch

from text2motion.generation.contracts import LossWeights
from text2motion.generation.dynamics import dynamics_terms
from text2motion.motion.representation import DIM, SLICES
from text2motion.tokenization.network.base import TokenizerNetwork


def standing_motion(frames: int = 12) -> torch.Tensor:
    features = torch.zeros(1, frames, DIM)
    features[..., 3] = 0.9
    features[..., SLICES["foot"]] = 1.0
    return features


def test_default_weights_keep_the_existing_recipe():
    weights = LossWeights()
    assert not weights.dynamics_enabled
    assert "foot_skate" not in weights.active_terms()
    assert "accel" not in weights.active_terms()
    enabled = LossWeights(foot_skate=0.5, accel=0.2)
    assert enabled.needs_positions
    assert {"foot_skate", "accel"} <= set(enabled.active_terms())


def test_a_body_sliding_over_planted_feet_is_penalized_and_a_still_one_is_not():
    mean, std = torch.zeros(DIM), torch.ones(DIM)
    gt = standing_motion()
    still = dynamics_terms(gt.clone(), gt, None, mean, std)
    assert still["foot_skate"].item() == pytest.approx(0.0, abs=1e-6)
    sliding = gt.clone()
    sliding[..., 1] = 0.05
    slid = dynamics_terms(sliding, gt, None, mean, std)
    assert slid["foot_skate"].item() == pytest.approx(0.05, rel=1e-3)


def test_a_one_frame_jitter_raises_the_acceleration_term():
    mean, std = torch.zeros(DIM), torch.ones(DIM)
    gt = standing_motion()
    assert dynamics_terms(gt.clone(), gt, None, mean, std)["accel"].item() == pytest.approx(
        0.0, abs=1e-7
    )
    jittery = gt.clone()
    jittery[0, 6, 3] += 0.1
    expected = (0.1 + 0.2 + 0.1) / (10 * 22 * 3)
    assert dynamics_terms(jittery, gt, None, mean, std)["accel"].item() == pytest.approx(
        expected, rel=1e-3
    )


def test_the_same_physical_motion_gives_the_same_losses_at_60_fps():
    mean, std = torch.zeros(DIM), torch.ones(DIM)
    gt = standing_motion()
    sliding_20, sliding_60 = gt.clone(), gt.clone()
    sliding_20[..., 1] = 0.05
    sliding_60[..., 1] = 0.05 / 3
    jittery = gt.clone()
    jittery[0, 6, 3] += 0.1

    skate_20 = dynamics_terms(sliding_20, gt, None, mean, std)["foot_skate"]
    skate_60 = dynamics_terms(sliding_60, gt, None, mean, std, fps=60)["foot_skate"]
    accel_20 = dynamics_terms(jittery, gt, None, mean, std)["accel"]
    accel_60 = dynamics_terms(jittery, gt, None, mean, std, fps=60)["accel"]

    assert skate_60.item() == pytest.approx(skate_20.item(), rel=1e-3)
    assert accel_60.item() == pytest.approx(9 * accel_20.item(), rel=1e-3)


def test_padding_frames_do_not_count():
    mean, std = torch.zeros(DIM), torch.ones(DIM)
    gt = standing_motion()
    recon = gt.clone()
    recon[0, 9:, 1] = 0.5
    terms = dynamics_terms(recon, gt, torch.tensor([8]), mean, std)
    assert terms["foot_skate"].item() == pytest.approx(0.0, abs=1e-6)


def test_dynamics_losses_refuse_to_run_without_normalization_stats():
    from text2motion.generation.losses import LossBatch, LossSetup, generator_loss

    with pytest.raises(ValueError, match="mean and std"):
        generator_loss(
            LossBatch(
                logits=torch.zeros(1, 2, 1, 4),
                target_tokens=torch.zeros(1, 2, 1, dtype=torch.long),
                gt_motion=torch.zeros(1, 8, DIM),
            ),
            LossSetup(
                tokenizer=cast(TokenizerNetwork, _FakeTokenizer()),
                weights=LossWeights(foot_skate=1.0),
                downsample=4,
            ),
        )


class _FakeTokenizer:
    def __init__(self) -> None:
        unit = type(
            "Unit",
            (),
            {"codebook_size": 4, "indices_to_codes": lambda self, idx: torch.zeros(len(idx), 2)},
        )()
        self.quantizer = type(
            "Quantizer",
            (),
            {"quantizers": [unit], "combine_code_vectors": lambda self, codes: codes[0]},
        )()
        self.post_q = lambda codes: codes
        self.decoder = lambda codes: torch.zeros(codes.size(0), codes.size(1) * 4, DIM)

    def quantizer_stack(self):
        return self.quantizer


def test_dynamics_weights_load_from_flat_train_keys_and_nested_blocks_are_refused(tmp_path):
    from text2motion.app.config.loading import load_config

    good = tmp_path / "good.yaml"
    good.write_text("train:\n  w_foot_skate: 10.0\n  w_accel: 18.0\n", encoding="utf-8")
    weights = load_config(good).train.loss_weights
    assert weights.foot_skate == 10.0 and weights.accel == 18.0
    assert weights.root == LossWeights().root
    nested = tmp_path / "nested.yaml"
    nested.write_text("train:\n  loss_weights:\n    foot_skate: 10.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="flat train keys"):
        load_config(nested)
