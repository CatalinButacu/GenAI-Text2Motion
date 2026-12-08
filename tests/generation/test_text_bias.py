from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from text2motion.generation.contracts import Backbone, GeneratorConfig, PositionEncoding
from text2motion.generation.model.generator import MotionTokenGenerator

ROTARY_CONFIG = GeneratorConfig(
    backbone=Backbone.TRANSFORMER,
    d_model=64,
    n_layers=8,
    d_text=32,
    num_codebooks=2,
    codebook_size=16,
    max_seq_len=16,
    n_heads=4,
    position=PositionEncoding.ROTARY,
)


def text_free_gradient_norm(cfg: GeneratorConfig) -> float:
    torch.manual_seed(2026)
    gen = MotionTokenGenerator(cfg)
    tokens = torch.randint(0, cfg.codebook_size, (4, 12, cfg.num_codebooks))
    logits = gen(tokens, torch.zeros(4, cfg.d_text))
    loss = F.cross_entropy(logits.flatten(0, -2), tokens.flatten())
    loss.backward()
    squares = [p.grad.double().pow(2).sum() for p in gen.parameters() if p.grad is not None]
    return float(torch.stack(squares).sum().sqrt())


def test_text_bias_stays_zero_by_default():
    gen = MotionTokenGenerator(ROTARY_CONFIG)
    assert torch.count_nonzero(gen.text_proj.bias) == 0


def test_text_bias_std_draws_a_nonzero_bias():
    gen = MotionTokenGenerator(replace(ROTARY_CONFIG, text_bias_std=0.02))
    assert 0.005 < float(gen.text_proj.bias.detach().std()) < 0.05


def test_negative_text_bias_std_raises():
    with pytest.raises(ValueError, match="text_bias_std"):
        MotionTokenGenerator(replace(ROTARY_CONFIG, text_bias_std=-0.1))


def test_text_bias_bounds_the_gradient_of_a_text_free_batch():
    exploding = text_free_gradient_norm(ROTARY_CONFIG)
    bounded = text_free_gradient_norm(replace(ROTARY_CONFIG, text_bias_std=0.02))
    assert exploding > 1e6
    assert bounded < 100
