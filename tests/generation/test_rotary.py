from dataclasses import replace

import pytest
import torch

from text2motion.generation.contracts import Backbone, GeneratorConfig, PositionEncoding
from text2motion.generation.model.generator import MotionTokenGenerator
from text2motion.generation.model.layers import apply_rotary, rotary_angles

ROTARY_CONFIG = GeneratorConfig(
    backbone=Backbone.TRANSFORMER,
    d_model=64,
    n_layers=2,
    d_text=32,
    num_codebooks=2,
    codebook_size=16,
    max_seq_len=16,
    n_heads=4,
    position=PositionEncoding.ROTARY,
)


def streamed_logits(gen: MotionTokenGenerator, tokens: torch.Tensor, text: torch.Tensor):
    state = gen.backbone.init_state(tokens.size(0), tokens.device)
    h, state = gen.backbone.step(gen.project_text_prefix(text)[:, 0], state)
    outs = [gen.predict_token_logits(h)]
    for t in range(tokens.size(1) - 1):
        h, state = gen.backbone.step(gen.embed_motion_tokens(tokens[:, t]), state)
        outs.append(gen.predict_token_logits(h))
    return torch.stack(outs, dim=1)


def test_rotary_attention_depends_only_on_the_distance():
    torch.manual_seed(2026)
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)
    near = apply_rotary(q, rotary_angles(torch.tensor([7]), 16)) @ apply_rotary(
        k, rotary_angles(torch.tensor([3]), 16)
    ).transpose(-1, -2)
    far = apply_rotary(q, rotary_angles(torch.tensor([107]), 16)) @ apply_rotary(
        k, rotary_angles(torch.tensor([103]), 16)
    ).transpose(-1, -2)
    torch.testing.assert_close(near, far, atol=1e-4, rtol=1e-4)


def test_rotary_transformer_has_no_position_table_and_no_position_limit():
    gen = MotionTokenGenerator(ROTARY_CONFIG)
    assert gen.backbone.max_positions is None
    assert not any("pos" in name.split(".") for name, _ in gen.named_parameters())


def test_learned_positions_stay_the_default():
    gen = MotionTokenGenerator(replace(ROTARY_CONFIG, position=PositionEncoding.LEARNED))
    assert gen.backbone.max_positions == ROTARY_CONFIG.max_seq_len + 1


@pytest.mark.parametrize("length", [8, 40])
def test_rotary_streaming_matches_the_parallel_pass_past_max_seq_len(length):
    torch.manual_seed(2026)
    gen = MotionTokenGenerator(ROTARY_CONFIG).eval()
    tokens = torch.randint(0, ROTARY_CONFIG.codebook_size, (2, length, 2))
    text = torch.randn(2, ROTARY_CONFIG.d_text)
    with torch.no_grad():
        parallel = gen(tokens, text)
        streamed = streamed_logits(gen, tokens, text)
    torch.testing.assert_close(parallel, streamed, atol=1e-4, rtol=1e-4)


def test_an_unknown_position_encoding_fails_loud():
    with pytest.raises(ValueError):
        PositionEncoding("alibi")
