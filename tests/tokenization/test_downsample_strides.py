import hashlib
from types import MappingProxyType

import pytest
import torch

from text2motion.tokenization.contracts import TokenizerConfig
from text2motion.tokenization.network.finite_scalar import FiniteScalarQuantizationTokenizer
from text2motion.tokenization.network.motion_convolution import downsample_strides

DOWNSAMPLE_4_KEYS = MappingProxyType({True: "c3ebf86d982619ae", False: "1040ca64fdd5c3a3"})
DOWNSAMPLE_4_SUMS = MappingProxyType({True: -19.346437, False: -6.280291})


def build(downsample: int, causal: bool) -> FiniteScalarQuantizationTokenizer:
    config = TokenizerConfig(
        width=64, num_quantizers=2, n_resblocks=1, causal=causal, downsample=downsample
    )
    torch.manual_seed(2026)
    return FiniteScalarQuantizationTokenizer(config).eval()


def test_strides_keep_the_old_stage_order():
    assert downsample_strides(1) == ()
    assert downsample_strides(4) == (2, 2)
    assert downsample_strides(8) == (2, 2, 2)
    assert downsample_strides(3) == (3,)
    assert downsample_strides(12) == (3, 2, 2)


@pytest.mark.parametrize(
    ("downsample", "strides"),
    [(5, (5,)), (9, (3, 3)), (10, (5, 2)), (15, (5, 3)), (18, (3, 3, 2)), (60, (5, 3, 2, 2))],
)
def test_strides_cover_products_of_two_three_and_five(downsample, strides):
    assert downsample_strides(downsample) == strides


@pytest.mark.parametrize("downsample", [0, 7, 14, 49])
def test_other_factors_are_rejected(downsample):
    with pytest.raises(ValueError, match="downsample"):
        downsample_strides(downsample)


@pytest.mark.parametrize("downsample", [5, 9, 10, 15])
@pytest.mark.parametrize("causal", [True, False])
def test_new_strides_give_one_token_per_downsample_frames(downsample, causal):
    module = build(downsample, causal)
    frames = downsample * 4
    with torch.no_grad():
        latent = module.encoder(torch.randn(1, frames, 263))
        restored = module.decoder(latent)

    assert latent.shape[1] == 4
    assert restored.shape[1] == frames


@pytest.mark.parametrize("causal", [True, False])
def test_downsample_4_keeps_its_checkpoint_keys_and_output(causal):
    module = build(4, causal)
    keys = hashlib.sha256(" ".join(module.state_dict()).encode()).hexdigest()[:16]
    with torch.no_grad():
        torch.manual_seed(7)
        output = module(torch.randn(2, 32, 263))[0]

    assert keys == DOWNSAMPLE_4_KEYS[causal]
    assert round(float(output.sum()), 6) == pytest.approx(DOWNSAMPLE_4_SUMS[causal], abs=1e-4)


@pytest.mark.parametrize("causal", [True, False])
def test_downsample_12_gives_one_token_per_12_frames(causal):
    module = build(12, causal)
    with torch.no_grad():
        latent = module.encoder(torch.randn(1, 48, 263))
        frames = module.decoder(latent)

    assert latent.shape[1] == 4
    assert frames.shape[1] == 48


def test_downsample_12_stays_causal():
    module = build(12, causal=True)
    generator = torch.Generator().manual_seed(2026)
    first = torch.randn(1, 48, 263, generator=generator)
    second = first.clone()
    second[:, 24:] = torch.randn(1, 24, 263, generator=generator)
    with torch.no_grad():
        before, after = module.encoder(first)[:, :2], module.encoder(second)[:, :2]
        tokens = torch.randn(1, 4, 64, generator=generator)
        changed = tokens.clone()
        changed[:, 2:] = torch.randn(1, 2, 64, generator=generator)
        decoded, decoded_changed = module.decoder(tokens)[:, :24], module.decoder(changed)[:, :24]

    assert torch.allclose(before, after, atol=1e-6)
    assert torch.allclose(decoded, decoded_changed, atol=1e-6)
