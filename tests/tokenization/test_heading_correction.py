import torch

from text2motion.tokenization.contracts import TokenizerConfig
from text2motion.tokenization.network.finite_scalar import FiniteScalarQuantizationTokenizer
from text2motion.tokenization.network.losses import heading_reconstruction_loss

FRAMES = 32
SPLIT = 16


def build(heading: bool, random_head: bool = False) -> FiniteScalarQuantizationTokenizer:
    config = TokenizerConfig(
        width=64,
        num_quantizers=2,
        n_resblocks=1,
        causal=True,
        heading_correction=heading,
    )
    torch.manual_seed(2026)
    module = FiniteScalarQuantizationTokenizer(config).eval()
    assert (module.heading_head is not None) == heading
    if random_head and module.heading_head is not None:
        torch.nn.init.normal_(module.heading_head.weight, std=0.1)
    return module


def test_a_trained_heading_head_changes_only_the_turning_channel():
    motion = torch.randn(2, FRAMES, 263, generator=torch.Generator().manual_seed(2026))
    with torch.no_grad():
        plain = build(heading=True)(motion)[0]
        turned = build(heading=True, random_head=True)(motion)[0]
    assert not torch.allclose(plain[..., :1], turned[..., :1])
    assert torch.allclose(plain[..., 1:], turned[..., 1:])


def test_a_zero_initialised_heading_head_leaves_the_output_unchanged():
    motion = torch.randn(2, FRAMES, 263, generator=torch.Generator().manual_seed(2026))
    with torch.no_grad():
        plain = build(heading=False)(motion)[0]
        corrected = build(heading=True)(motion)[0]
    assert torch.allclose(plain, corrected, atol=1e-6)


def test_the_heading_loss_is_zero_for_an_exact_reconstruction():
    motion = torch.randn(2, FRAMES, 263, generator=torch.Generator().manual_seed(2026))
    assert heading_reconstruction_loss(motion, motion).item() == 0.0


def test_the_heading_loss_grows_with_an_accumulating_turning_error():
    motion = torch.zeros(1, FRAMES, 263)
    reconstruction = motion.clone()
    reconstruction[..., 0] = 0.01
    assert heading_reconstruction_loss(reconstruction, motion).item() > 0.0


def test_a_causal_heading_correction_does_not_read_later_frames():
    generator = torch.Generator().manual_seed(2026)
    first = torch.randn(1, FRAMES, 263, generator=generator)
    second = first.clone()
    second[:, SPLIT:] = torch.randn(1, FRAMES - SPLIT, 263, generator=generator)
    module = build(heading=True, random_head=True)
    with torch.no_grad():
        before = module(first)[0][:, :SPLIT]
        after = module(second)[0][:, :SPLIT]
    assert torch.allclose(before, after, atol=1e-6)


def test_stream_heading_matches_reconstruction_and_preserves_legacy_channels():
    from text2motion.generation.decoder import StreamingMotionDecoder
    from text2motion.tokenization.contracts import ResidualVectorQuantizationConfig
    from text2motion.tokenization.network.residual import ResidualVectorQuantizationTokenizer

    torch.manual_seed(2026)
    config = ResidualVectorQuantizationConfig(
        width=64,
        code_dim=16,
        codebook_size=32,
        num_quantizers=2,
        downsample=2,
        n_resblocks=1,
        quant_dropout=0.0,
    )
    module = ResidualVectorQuantizationTokenizer(
        config, causal=True, heading_correction=True
    ).eval()
    assert module.heading_head is not None
    torch.nn.init.normal_(module.heading_head.weight, std=0.1)
    motion = torch.randn(2, FRAMES, 263)
    mean, std = torch.randn(263), torch.rand(263) + 0.5
    with torch.no_grad():
        codes = module.encode(motion)
        legacy = module.decode(codes)
        corrected = module.decode_with_heading(codes)
        torch.testing.assert_close(corrected, module(motion).reconstruction, atol=1e-5, rtol=1e-5)
        assert torch.equal(legacy[..., 1:], corrected[..., 1:])
        assert not torch.allclose(legacy[..., 0], corrected[..., 0])
        for enabled, expected in ((False, legacy), (True, corrected)):
            decoder = StreamingMotionDecoder(
                module,
                2,
                mean,
                std,
                chunk_tokens=3,
                left_context=32,
                lookahead=0,
                correct_heading=enabled,
            )
            actual = torch.cat(list(decoder.stream_tokens(codes.unbind(1))), dim=1)
            torch.testing.assert_close(actual, expected * std + mean, atol=1e-5, rtol=1e-5)


def test_stream_heading_requires_a_heading_head():
    import pytest

    from text2motion.generation.decoder import StreamingMotionDecoder

    with pytest.raises(ValueError, match="heading head"):
        StreamingMotionDecoder(
            build(False), 4, torch.zeros(263), torch.ones(263), correct_heading=True
        )
