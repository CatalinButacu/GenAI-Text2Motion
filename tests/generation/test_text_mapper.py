from dataclasses import replace

import pytest
import torch
from torch import nn

from text2motion.app.stages.train_generator import overfit_criteria
from text2motion.generation.contracts import (
    DEFAULT_OVERFIT_CRITERIA,
    WIRING_OVERFIT_CRITERIA,
    Backbone,
    GeneratorConfig,
    GeneratorFreeze,
    PositionEncoding,
)
from text2motion.generation.model.generator import MotionTokenGenerator, load_motion_prior
from text2motion.generation.model.layers import TextMapper
from text2motion.generation.training.optimizer import freeze_generator_blocks

ONE_TOKEN = GeneratorConfig(
    backbone=Backbone.MAMBA,
    d_model=32,
    n_layers=2,
    d_text=16,
    num_codebooks=2,
    codebook_size=8,
    max_seq_len=16,
    n_heads=4,
    d_state=4,
    dt_rank=4,
    use_kernel=False,
    text_bias_std=0.02,
)
MAPPED = replace(ONE_TOKEN, text_mapper_hidden=24, text_mapper_tokens=3)


def built(cfg: GeneratorConfig) -> MotionTokenGenerator:
    torch.manual_seed(2026)
    return MotionTokenGenerator(cfg).eval()


def test_the_default_text_path_stays_one_linear_layer():
    gen = built(ONE_TOKEN)
    assert isinstance(gen.text_proj, nn.Linear)
    assert {"text_proj.weight", "text_proj.bias"} <= set(gen.state_dict())


def test_the_mapper_writes_several_prefix_tokens_and_keeps_targets_aligned():
    gen = built(MAPPED)
    tokens = torch.randint(0, 8, (2, 5, 2))
    assert gen.project_text_prefix(torch.randn(2, 16)).shape == (2, 3, 32)
    assert gen(tokens, torch.randn(2, 16)).shape == (2, 5, 2, 8)


@pytest.mark.parametrize("backbone", [Backbone.MAMBA, Backbone.TRANSFORMER])
def test_streaming_with_a_mapped_prefix_matches_the_parallel_pass(backbone: Backbone):
    cfg = replace(MAPPED, backbone=backbone, position=PositionEncoding.ROTARY)
    gen = built(cfg)
    tokens = torch.randint(0, 8, (2, 6, 2))
    text = torch.randn(2, 16)
    prefix = gen.project_text_prefix(text)
    state = gen.backbone.init_state(2, tokens.device)
    h, state = gen.backbone.step(prefix[:, 0], state)
    for position in range(1, prefix.size(1)):
        h, state = gen.backbone.step(prefix[:, position], state)
    outs = [gen.predict_token_logits(h)]
    for t in range(tokens.size(1) - 1):
        h, state = gen.backbone.step(gen.embed_motion_tokens(tokens[:, t]), state)
        outs.append(gen.predict_token_logits(h))
    torch.testing.assert_close(torch.stack(outs, dim=1), gen(tokens, text), atol=1e-4, rtol=1e-4)


def test_a_prior_loads_into_the_mapper_model_and_starts_from_its_prefix():
    prior = built(ONE_TOKEN)
    mapped = built(MAPPED)
    load_motion_prior(mapped, prior.state_dict())
    torch.testing.assert_close(mapped.backbone.state_dict(), prior.backbone.state_dict())
    torch.testing.assert_close(mapped.heads.state_dict(), prior.heads.state_dict())
    start = mapped.project_text_prefix(torch.zeros(1, 16))
    assert isinstance(prior.text_proj, nn.Linear)
    expected = prior.text_proj.bias.detach().repeat(3, 1).unsqueeze(0)
    torch.testing.assert_close(start, expected, atol=1e-3, rtol=0)


def test_a_prior_that_does_not_fit_the_motion_model_fails_loud():
    state = built(ONE_TOKEN).state_dict()
    state.pop("heads.0.weight")
    with pytest.raises(ValueError, match="does not fit"):
        load_motion_prior(built(MAPPED), state)


@pytest.mark.parametrize("backbone", tuple(Backbone))
def test_a_mapped_prior_preserves_logits_at_the_frozen_handoff(backbone):
    cfg = replace(MAPPED, backbone=backbone)
    prior, mapped = built(cfg), built(cfg)
    with torch.no_grad():
        for parameter in mapped.parameters():
            parameter.zero_()
    load_motion_prior(mapped, prior.state_dict())
    freeze_generator_blocks(mapped, GeneratorFreeze.MOTION)
    tokens = torch.randint(0, 8, (2, 5, 2))
    null_text = torch.zeros(2, 16)
    torch.testing.assert_close(mapped(tokens, null_text), prior(tokens, null_text))


def test_the_motion_freeze_leaves_only_the_text_mapper_trainable():
    gen = built(MAPPED)
    freeze_generator_blocks(gen, GeneratorFreeze.MOTION)
    trainable = {name for name, p in gen.named_parameters() if p.requires_grad}
    assert trainable and all(name.startswith("text_proj.") for name in trainable)
    assert isinstance(gen.text_proj, TextMapper)


def test_per_step_text_refuses_a_multi_token_mapper():
    with pytest.raises(ValueError, match="multi-token"):
        MotionTokenGenerator(replace(MAPPED, per_step_text=True))


def test_a_motion_freeze_uses_the_wiring_gate():
    assert overfit_criteria(None, GeneratorFreeze.MOTION) is WIRING_OVERFIT_CRITERIA
    assert overfit_criteria(None, GeneratorFreeze.NONE) is DEFAULT_OVERFIT_CRITERIA
    assert WIRING_OVERFIT_CRITERIA.accepts(0.1, 3.0, 0.893)
    assert not WIRING_OVERFIT_CRITERIA.accepts(0.1, 3.0, 0.96)
