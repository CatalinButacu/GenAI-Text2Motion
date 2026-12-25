import importlib.util
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
import torch

from text2motion.generation.contracts import LossWeights
from text2motion.generation.dynamics import (
    CONTACT_LIMITS,
    DRAWN_CODES,
    bone_gaps,
    crossing_term,
    drawn_codes,
)
from text2motion.generation.losses import LossBatch, LossSetup, optional_crossing_terms
from text2motion.motion.representation import DIM, SLICES
from text2motion.tokenization.network.base import TokenizerNetwork

MEAN, STD = torch.zeros(DIM), torch.ones(DIM)
SHIN_GAP = 0.02


def body(shin_gap: float, frames: int = 6) -> torch.Tensor:
    joints = torch.zeros(1, frames, 22, 3)
    index = torch.arange(22.0)
    joints[..., 0], joints[..., 1], joints[..., 2] = index, index**3, index**2
    joints[:, :, [4, 5, 7, 8], 1:] = 0.0
    joints[:, :, [4, 7], 0] = 40.0
    joints[:, :, [5, 8], 0] = 40.0 + shin_gap
    joints[:, :, [7, 8], 1] = -0.5
    motion = torch.zeros(1, frames, DIM)
    motion[..., SLICES["ric"]] = joints[:, :, 1:].flatten(-2)
    return motion


def test_the_default_recipe_has_no_crossing_loss():
    assert "crossing" not in LossWeights().active_terms()
    assert not LossWeights().needs_positions
    assert LossWeights(crossing=1.0).needs_positions
    assert "crossing" in LossWeights(crossing=1.0).active_terms()


def test_only_contact_closer_than_the_real_motion_costs():
    apart, close = body(1.0), body(SHIN_GAP)
    assert crossing_term(apart, apart, None, MEAN, STD).item() == 0
    assert crossing_term(close, close, None, MEAN, STD).item() == 0
    assert crossing_term(apart, close, None, MEAN, STD).item() == 0
    limit = CONTACT_LIMITS[-1][2]
    expected = (limit - SHIN_GAP) / limit
    found = crossing_term(close, apart, None, MEAN, STD).item()
    assert found == pytest.approx(expected, rel=1e-3)


def test_the_gradient_pushes_the_shins_apart():
    close = body(SHIN_GAP).requires_grad_()
    crossing_term(close, body(1.0), None, MEAN, STD).backward()
    assert close.grad is not None
    moved = (close - 1e-3 * close.grad.sign()).detach()
    before = bone_gaps(
        close.detach()[..., SLICES["ric"]].view(1, 6, 21, 3)[:, :, [0] + list(range(21))]
    )
    after = bone_gaps(moved[..., SLICES["ric"]].view(1, 6, 21, 3)[:, :, [0] + list(range(21))])
    assert bool((after[..., -1] > before[..., -1]).all())


def test_padding_frames_do_not_count():
    motion = body(1.0)
    motion[:, 4:] = body(SHIN_GAP)[:, 4:]
    assert crossing_term(motion, body(1.0), torch.tensor([4]), MEAN, STD).item() == 0


def test_drawn_codes_are_real_codes_and_carry_a_gradient():
    torch.manual_seed(0)
    tables = [torch.randn(5, 3) for _ in range(4)]
    logits = torch.randn(2, 7, 4, 6, requires_grad=True)
    null = torch.randn(2, 7, 4, 6, requires_grad=True)
    codes = drawn_codes(logits, null, tables)
    for level in range(DRAWN_CODES):
        gap = torch.cdist(codes[level].flatten(0, 1), tables[level]).amin(-1)
        assert gap.max().item() < 1e-3
    torch.stack(codes).square().sum().backward()
    assert logits.grad is not None and null.grad is None
    assert bool((logits.grad[..., :5].abs().sum((0, 1, 3)) > 0).all())
    assert logits.grad[..., 5].abs().sum().item() == 0


def test_the_loss_uses_the_same_limits_as_the_score():
    path = Path(__file__).parents[2] / "scripts/evaluation/body_and_prompt_check.py"
    spec = importlib.util.spec_from_file_location("body_and_prompt_check", path)
    assert spec is not None and spec.loader is not None
    score = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score)
    scored = {
        (first, second, limit)
        for left, right, limit in score.CONTACTS.values()
        for first, second in (left, right)
    }
    assert scored == set(CONTACT_LIMITS)
    assert score.SAMPLES_PER_BONE == 12


def test_the_crossing_loss_refuses_to_run_without_normalization_stats():
    setup = LossSetup(cast(TokenizerNetwork, None), LossWeights(crossing=1.0), downsample=2)
    logits = torch.zeros(1, 2, 4, 6)
    batch = LossBatch(logits, torch.zeros(1, 2, 4), torch.zeros(1, 4, DIM), null_logits=logits)
    with pytest.raises(ValueError, match="mean and std"):
        optional_crossing_terms(batch, setup)
    assert optional_crossing_terms(replace(batch, null_logits=None), setup) == {}
