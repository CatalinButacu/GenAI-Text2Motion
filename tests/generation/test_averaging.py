from dataclasses import replace

import pytest
import torch

from text2motion.generation.contracts import NO_ANCHORS, Backbone, GeneratorConfig, SamplingConfig
from text2motion.generation.decoder import StreamingMotionDecoder
from text2motion.generation.model.generator import MotionTokenGenerator
from text2motion.generation.model.streaming.averaging import FineCodeAverage
from text2motion.generation.model.streaming.loop import stream_decodable, stream_steps
from text2motion.tokenization.contracts import ResidualVectorQuantizationConfig
from text2motion.tokenization.network.residual import ResidualVectorQuantizationTokenizer

LEVELS = 4
VOCAB = 16
STEPS = 13
SAMPLING = SamplingConfig(temperature=1.0, top_p=1.0, cfg_scale=3.0)
GEN = GeneratorConfig(
    backbone=Backbone.MAMBA,
    d_model=32,
    n_layers=2,
    d_text=16,
    num_codebooks=LEVELS,
    codebook_size=VOCAB,
    max_seq_len=64,
    d_state=8,
    d_conv=4,
    expand=2,
    dt_rank=8,
)


def network() -> ResidualVectorQuantizationTokenizer:
    torch.manual_seed(2026)
    config = ResidualVectorQuantizationConfig(
        width=32,
        downsample=2,
        n_resblocks=1,
        num_quantizers=LEVELS,
        codebook_size=VOCAB,
        code_dim=8,
    )
    module = ResidualVectorQuantizationTokenizer(config).eval()
    for unit in module.quantizer_stack().quantizers:
        embed = unit.get_buffer("embed")
        embed.copy_(torch.randn_like(embed))
    return module


def twin(backbone: Backbone) -> MotionTokenGenerator:
    torch.manual_seed(2026)
    return MotionTokenGenerator(replace(GEN, backbone=backbone)).eval()


def run_steps(model, module, sampling, average):
    text = torch.randn(2, GEN.d_text, generator=torch.Generator().manual_seed(1))
    uniforms = torch.rand(2, STEPS, LEVELS, 1, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        return list(
            stream_steps(model, text, STEPS, sampling, uniforms, NO_ANCHORS, average=average)
        )


@pytest.mark.parametrize("backbone", list(Backbone))
def test_averaging_never_changes_the_drawn_tokens(backbone):
    model, module = twin(backbone), network()
    plain = run_steps(model, module, SAMPLING, None)
    averaged = run_steps(model, module, SAMPLING, FineCodeAverage(module, 2, SAMPLING))
    assert all(torch.equal(a.tokens, b.tokens) for a, b in zip(plain, averaged, strict=True))
    assert all(step.codes is None for step in plain)


def test_drawing_every_level_equals_the_plain_decoder_input():
    model, module = twin(Backbone.MAMBA), network()
    for step in run_steps(model, module, SAMPLING, FineCodeAverage(module, LEVELS, SAMPLING)):
        expected = module.quantizer_stack().indices_to_codes(step.tokens)
        assert step.codes is not None and torch.allclose(step.codes, expected, atol=1e-6)


@pytest.mark.parametrize("scale", [1.0, 3.0])
def test_fine_levels_are_the_guided_expected_codes(scale):
    module = network()
    sampling = replace(SAMPLING, cfg_scale=scale, temperature=0.7)
    rows = 1 if scale == 1.0 else 2
    logits = torch.randn(rows, LEVELS, VOCAB + 1, generator=torch.Generator().manual_seed(3))
    tokens = torch.tensor([[5, 7, 1, 2]])
    guided = logits[0] if rows == 1 else logits[1] + scale * (logits[0] - logits[1])
    vocabulary = torch.arange(VOCAB)
    tables = [q.indices_to_codes(vocabulary) for q in module.quantizer_stack().quantizers]
    expected = tables[0][5] + tables[1][7]
    for level in (2, 3):
        expected = expected + (guided[level, :VOCAB] / 0.7).softmax(-1) @ tables[level]
    codes = FineCodeAverage(module, 2, sampling).codes(tokens, logits)
    assert torch.allclose(codes[0], expected, atol=1e-5)


@pytest.mark.parametrize("backbone", list(Backbone))
def test_streamed_averaged_frames_equal_the_whole_decode(backbone):
    model, module = twin(backbone), network()
    sampling = replace(SAMPLING, drawn_codes=2)
    text = torch.randn(1, GEN.d_text, generator=torch.Generator().manual_seed(4))
    decoder = StreamingMotionDecoder(module, 2, torch.zeros(263), torch.ones(263), chunk_tokens=3)
    with torch.no_grad():
        torch.manual_seed(5)
        codes = torch.stack(list(stream_decodable(model, module, text, STEPS, sampling)), dim=1)
        torch.manual_seed(5)
        streamed = torch.cat(list(decoder.stream(model, text, STEPS, sampling)), dim=1)
        whole = module.decode_codes(codes)
    assert codes.is_floating_point()
    assert torch.allclose(streamed, whole, atol=1e-4)


@pytest.mark.parametrize("drawn", [0, -1, LEVELS + 1])
def test_an_impossible_level_count_is_rejected(drawn):
    with pytest.raises(ValueError, match="drawn_codes must be within"):
        FineCodeAverage(network(), drawn, SAMPLING)


def test_greedy_temperature_is_rejected():
    with pytest.raises(ValueError, match="positive temperature"):
        FineCodeAverage(network(), 2, replace(SAMPLING, temperature=0.0))


def test_a_token_stream_refuses_averaged_codes():
    text = torch.randn(1, GEN.d_text)
    with pytest.raises(ValueError, match="use stream_steps"):
        twin(Backbone.MAMBA).stream_token_indices(text, 3, replace(SAMPLING, drawn_codes=2))
