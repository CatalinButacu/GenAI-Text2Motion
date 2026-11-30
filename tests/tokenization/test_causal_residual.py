import pytest
import torch

from text2motion.tokenization.contracts import (
    ResidualVectorQuantizationConfig,
    TokenizerConfig,
    TokenizerKind,
)
from text2motion.tokenization.network.builder import build_tokenizer_network
from text2motion.tokenization.network.motion_convolution import CausalConvolution1d

DOWNSAMPLE = 4
WIDTH = 64


def build(causal: bool, heading: bool = False):
    shape = TokenizerConfig(
        width=WIDTH,
        downsample=DOWNSAMPLE,
        num_quantizers=2,
        n_resblocks=1,
        kind=TokenizerKind.RESIDUAL_VECTOR,
        causal=causal,
        heading_correction=heading,
        heading_weight=0.01,
    )
    residual = ResidualVectorQuantizationConfig(
        width=WIDTH,
        downsample=DOWNSAMPLE,
        n_resblocks=1,
        num_quantizers=2,
        codebook_size=16,
        code_dim=16,
        quant_dropout=0.0,
    )
    torch.manual_seed(2026)
    return build_tokenizer_network(shape, residual).eval()


@pytest.mark.parametrize("causal", [True, False])
def test_causal_flag_reaches_the_residual_network(causal):
    module = build(causal)
    has_causal = any(isinstance(layer, CausalConvolution1d) for layer in module.modules())
    assert has_causal == causal


def test_causal_residual_encoder_ignores_future_frames():
    module = build(causal=True)
    generator = torch.Generator().manual_seed(2026)
    first = torch.randn(1, 32, 263, generator=generator)
    second = first.clone()
    second[:, 16:] = torch.randn(1, 16, 263, generator=generator)
    with torch.no_grad():
        before = module.encoder(first)[:, : 16 // DOWNSAMPLE]
        after = module.encoder(second)[:, : 16 // DOWNSAMPLE]

    assert torch.allclose(before, after, atol=1e-6)


def test_residual_heading_head_starts_at_zero_and_keeps_the_output():
    plain, corrected = build(causal=True), build(causal=True, heading=True)
    assert plain.heading_head is None
    assert corrected.heading_head is not None
    assert corrected.heading_weight == pytest.approx(0.01)
    corrected.load_state_dict(
        plain.state_dict() | corrected.heading_head.state_dict(prefix="heading_head.")
    )
    motion = torch.randn(2, 32, 263)
    with torch.no_grad():
        assert torch.allclose(plain(motion).reconstruction, corrected(motion).reconstruction)


def test_old_residual_network_keeps_its_parameter_names():
    names = set(build(causal=False).state_dict())
    assert not any(name.startswith("heading_head") for name in names)
    assert "encoder.net.0.weight" in names
    assert "rvq.quantizers.0.codebook" in names or any(name.startswith("rvq.") for name in names)
