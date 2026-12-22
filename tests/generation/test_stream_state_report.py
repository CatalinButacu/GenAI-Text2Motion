import itertools

import pytest
import torch

from text2motion.evaluation.benchmark import streaming_state_size_bytes
from text2motion.generation.contracts import (
    Backbone,
    GeneratorConfig,
    SamplingConfig,
    StreamAnchors,
)
from text2motion.generation.model.generator import MotionTokenGenerator
from text2motion.generation.model.sampling import seeded_sampling_uniforms

STEPS = 10
FLOAT32 = 4
FULL_HISTORY = StreamAnchors()
UNGUIDED = SamplingConfig(cfg_scale=1.0, stop_at_end=False)


def small_model(backbone: Backbone) -> MotionTokenGenerator:
    torch.manual_seed(2026)
    cfg = GeneratorConfig(
        backbone=backbone,
        d_model=64,
        n_layers=2,
        mamba_n_layers=2,
        d_text=32,
        num_codebooks=2,
        codebook_size=16,
        max_seq_len=32,
        dropout=0.0,
        d_state=8,
        d_conv=4,
        expand=2,
        dt_rank=8,
        n_heads=4,
    )
    return MotionTokenGenerator(cfg).eval()


def streamed(model, anchors=FULL_HISTORY, report=None):
    text = torch.randn(1, model.cfg.d_text, generator=torch.Generator().manual_seed(7))
    uniforms = seeded_sampling_uniforms([2026], STEPS, model.cfg.num_codebooks, "cpu")
    tokens = model.stream_token_indices(text, STEPS, UNGUIDED, uniforms, anchors, on_state=report)
    return torch.stack(list(tokens), dim=1)


def reported_sizes(model, anchors=FULL_HISTORY):
    sizes = []
    streamed(model, anchors, lambda state: sizes.append(streaming_state_size_bytes(state)))
    return sizes


def test_transformer_state_grows_by_one_cached_token_per_step():
    model = small_model(Backbone.TRANSFORMER)
    sizes = reported_sizes(model)
    per_token = 2 * model.cfg.n_layers * model.cfg.d_model * FLOAT32
    assert len(sizes) == STEPS
    assert {b - a for a, b in itertools.pairwise(sizes)} == {per_token}


def test_mamba_state_is_reported_constant():
    sizes = reported_sizes(small_model(Backbone.MAMBA))
    assert len(sizes) == STEPS and len(set(sizes)) == 1 and sizes[0] > 0


def test_re_anchored_transformer_state_stays_bounded():
    model = small_model(Backbone.TRANSFORMER)
    per_token = 2 * model.cfg.n_layers * model.cfg.d_model * FLOAT32
    sizes = reported_sizes(model, StreamAnchors(every=4, context=4))
    assert max(sizes) <= per_token * (1 + 4 + 4)
    assert reported_sizes(model)[-1] == per_token * STEPS


@pytest.mark.parametrize("backbone", [Backbone.TRANSFORMER, Backbone.MAMBA])
def test_reporting_does_not_change_the_tokens(backbone):
    model = small_model(backbone)
    torch.testing.assert_close(
        streamed(model), streamed(model, report=lambda state: None), rtol=0, atol=0
    )
