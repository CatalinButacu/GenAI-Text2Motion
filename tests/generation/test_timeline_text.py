from dataclasses import replace
from types import MappingProxyType

import pytest
import torch

from text2motion.app.config.schema import ApplicationConfig
from text2motion.app.config.validation import validate_config
from text2motion.dataset.contracts import MotionDataConfig
from text2motion.dataset.training.batching import TimedMotionBatch
from text2motion.generation.contracts import Backbone, GeneratorConfig, GeneratorTrainingConfig
from text2motion.generation.losses import weighted_token_ce
from text2motion.generation.model.generator import MotionTokenGenerator
from text2motion.generation.timeline import (
    TimedCondition,
    segment_at,
    timed_condition,
    token_segments,
    token_weights,
)
from text2motion.generation.training.trainer import GeneratorTrainer
from text2motion.tokenization.contracts import TokenizerConfig
from text2motion.tokenization.network.finite_scalar import FiniteScalarQuantizationTokenizer

TOK = TokenizerConfig(in_dim=263, width=64, downsample=4, num_quantizers=2, fsq_levels=(4, 4))
TEXTS = MappingProxyType({"walk": 1.0, "run": -1.0, "jump": 0.5})


def small_cfg(backbone: Backbone = Backbone.MAMBA, **options) -> GeneratorConfig:
    return replace(BASE, backbone=backbone, **options)


BASE = GeneratorConfig(
    d_model=64,
    n_layers=2,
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
    per_step_text=True,
)


def trained_like(cfg: GeneratorConfig) -> MotionTokenGenerator:
    model = MotionTokenGenerator(cfg).eval()
    with torch.no_grad():
        model.text_proj.get_parameter("bias").normal_(std=0.5)
    return model


def fake_encode(texts: list[str]) -> torch.Tensor:
    return torch.stack([torch.full((1, 32), TEXTS[text]) for text in texts])


def timed_batch(frames: int = 32, timelines=None) -> TimedMotionBatch:
    timelines = timelines or [((0, 16, "walk"), (16, frames, "run")), ((0, frames, "jump"),)]
    weights = torch.ones(len(timelines), frames)
    weights[:, 14:18] = 2.0
    return TimedMotionBatch(
        torch.randn(len(timelines), frames, 263),
        torch.full((len(timelines),), frames),
        ["walk, then run", "jump"][: len(timelines)],
        list(timelines),
        weights,
    )


def previous_forward(model: MotionTokenGenerator, tokens, text_emb) -> torch.Tensor:
    prefix = model.project_text_prefix(text_emb)
    text_vector = model.per_step_text_vector(text_emb, prefix)
    emb = model.add_per_step_text(model.embed_motion_tokens(tokens), text_vector)
    seq_in = torch.cat([prefix, emb[:, :-1]], dim=1)
    h = model.backbone(model.emb_drop(seq_in))[:, prefix.size(1) - 1 :]
    return model.predict_token_logits(h)


@pytest.mark.parametrize("per_step", [False, True])
@pytest.mark.parametrize("backbone", list(Backbone))
@torch.no_grad()
def test_the_default_path_is_unchanged_bit_for_bit(backbone, per_step):
    torch.manual_seed(2026)
    model = trained_like(small_cfg(backbone, per_step_text=per_step))
    tokens = torch.randint(16, (2, 8, 2))
    text = torch.randn(2, 32)
    assert torch.equal(model(tokens, text), previous_forward(model, tokens, text))


@pytest.mark.parametrize("backbone", list(Backbone))
@torch.no_grad()
def test_constant_per_token_text_equals_the_default_path(backbone):
    torch.manual_seed(2026)
    model = trained_like(small_cfg(backbone))
    tokens = torch.randint(16, (2, 8, 2))
    text = torch.randn(2, 32)
    default = model(tokens, text)
    assert torch.equal(default, model(tokens, text, None))
    constant = model(tokens, text, text[:, None].expand(2, 8, 32))
    torch.testing.assert_close(constant, default, rtol=0, atol=1e-6)


@pytest.mark.parametrize("backbone", list(Backbone))
@torch.no_grad()
def test_a_segment_switch_changes_the_logits_from_the_switch_on(backbone):
    torch.manual_seed(2026)
    model = trained_like(small_cfg(backbone))
    tokens = torch.randint(16, (1, 8, 2))
    first, second = torch.randn(32), torch.randn(32)
    steady = first.expand(1, 8, 32).clone()
    switched = steady.clone()
    switched[:, 5:] = second
    a = model(tokens, first[None], steady)
    b = model(tokens, first[None], switched)
    assert torch.equal(a[:, :5], b[:, :5])
    assert (a[:, 5:] - b[:, 5:]).abs().amax(dim=(-1, -2)).min() > 1e-4


def test_per_token_text_needs_per_step_text_and_the_right_shape():
    tokens = torch.randint(16, (2, 8, 2))
    with pytest.raises(ValueError, match="per_step_text"):
        MotionTokenGenerator(small_cfg(per_step_text=False))(
            tokens, torch.randn(2, 32), torch.randn(2, 8, 32)
        )
    with pytest.raises(ValueError, match="batch, tokens, d_text"):
        MotionTokenGenerator(small_cfg())(tokens, torch.randn(2, 32), torch.randn(2, 7, 32))


def test_tokens_follow_the_latest_started_label_and_hold_it_in_gaps():
    timeline = ((4, 12, "walk"), (8, 10, "wave"), (16, 20, "run"))
    assert [segment_at(timeline, f) for f in (0, 4, 8, 10, 13, 18)] == [0, 0, 1, 0, 0, 2]
    assert token_segments(timeline, 5, 4, 20) == [0, 0, 1, 0, 2]


@pytest.mark.parametrize(
    ("timeline", "message"),
    [
        ((), "at least one labeled segment"),
        (((5, 5, "walk"),), "0 <= start < end"),
        (((0, 40, "walk"),), "0 <= start < end"),
        (((-1, 4, "walk"),), "0 <= start < end"),
        (((0, 4, " "),), "has no text"),
    ],
)
def test_bad_timelines_raise(timeline, message):
    with pytest.raises(ValueError, match=message):
        token_segments(timeline, 8, 4, 32)


def test_bad_token_counts_and_weights_raise():
    with pytest.raises(ValueError, match="must be positive"):
        token_segments(((0, 4, "walk"),), 0, 4, 32)
    with pytest.raises(ValueError, match="do not cover"):
        token_weights(torch.ones(1, 8), torch.tensor([8]), 4, 4)
    with pytest.raises(ValueError, match="negative"):
        token_weights(-torch.ones(1, 16), torch.tensor([16]), 4, 4)
    with pytest.raises(ValueError, match="do not match"):
        weighted_token_ce(torch.randn(1, 4, 2, 16), torch.zeros(1, 4, 2).long(), torch.ones(1, 3))
    with pytest.raises(ValueError, match="every token weight is zero"):
        weighted_token_ce(torch.randn(1, 4, 2, 16), torch.zeros(1, 4, 2).long(), torch.zeros(1, 4))


def test_timed_condition_maps_texts_weights_and_the_end_slot():
    timed = timed_condition(timed_batch(), fake_encode, 4, True, small_cfg())
    assert timed.step_text.shape == (2, 8, 32) and timed.prefix_text.shape == (2, 1, 32)
    assert timed.step_text[0, :4, 0].tolist() == [1.0] * 4
    assert timed.step_text[0, 4:, 0].tolist() == [-1.0] * 4
    assert timed.weights[0].tolist() == [1, 1, 1, 1.5, 1.5, 1, 1, 1]
    step_text, weights = timed.aligned(9)
    assert step_text.shape == (2, 9, 32) and weights[:, -1].tolist() == [0.0, 0.0]
    with pytest.raises(ValueError, match="the targets have 10"):
        timed.aligned(10)


def test_over_long_windows_and_missing_options_raise():
    with pytest.raises(ValueError, match="does not fit generator.max_seq_len 8"):
        timed_condition(timed_batch(), fake_encode, 4, True, small_cfg(max_seq_len=8))
    with pytest.raises(ValueError, match="per_step_text"):
        timed_condition(timed_batch(), fake_encode, 4, True, small_cfg(per_step_text=False))
    short = replace(timed_batch(), timelines=[((0, 32, "walk"),)])
    with pytest.raises(ValueError, match="1 timelines for a batch of 2"):
        timed_condition(short, fake_encode, 4, True, small_cfg())


def test_config_validation_rejects_long_windows_that_do_not_fit():
    data = MotionDataConfig(long_window_seconds=40.0)
    long_generator = GeneratorConfig(per_step_text=True, max_seq_len=201)
    validate_config(ApplicationConfig(data=data, generator=long_generator))
    with pytest.raises(ValueError, match="max_seq_len >= 201"):
        validate_config(ApplicationConfig(data=data, generator=GeneratorConfig(max_seq_len=200)))
    timeline = GeneratorTrainingConfig(timeline_text=True)
    with pytest.raises(ValueError, match="long_window_seconds > 0"):
        validate_config(ApplicationConfig(train=timeline))
    with pytest.raises(ValueError, match="per_step_text"):
        validate_config(
            ApplicationConfig(data=data, generator=GeneratorConfig(max_seq_len=201), train=timeline)
        )
    with pytest.raises(ValueError, match="needs timeline_text"):
        GeneratorTrainingConfig(weight_frames=True)


def timeline_trainer(training: GeneratorTrainingConfig) -> GeneratorTrainer:
    torch.manual_seed(2026)
    generator = MotionTokenGenerator(small_cfg(use_end_token=True))
    trainer = GeneratorTrainer(generator, FiniteScalarQuantizationTokenizer(TOK), training, 4)
    trainer.batch.encode = fake_encode
    return trainer


def test_the_trainer_uses_the_timeline_and_ignores_the_end_token():
    training = GeneratorTrainingConfig(
        cfg_dropout=0.0, pkeep=1.0, timeline_text=True, weight_frames=True
    )
    trainer = timeline_trainer(training)
    seen: list[TimedCondition | None] = []
    original = trainer.batch.loss_parts

    def spy(*args, **kwargs):
        seen.append(args[-1])
        return original(*args, **kwargs)

    trainer.batch.loss_parts = spy
    means = trainer.train_epoch([timed_batch(), timed_batch()], "cpu")
    assert torch.isfinite(torch.tensor(means["ce"]))
    assert all(isinstance(timed, TimedCondition) for timed in seen) and len(seen) == 2


def test_without_timeline_text_a_timed_batch_uses_the_joined_caption():
    trainer = timeline_trainer(GeneratorTrainingConfig(cfg_dropout=0.0, pkeep=1.0))
    trainer.batch.encode = lambda texts: torch.stack([torch.ones(1, 32) for _ in texts])
    text, timed = trainer.batch.condition(timed_batch())
    assert timed is None and text.shape == (2, 1, 32)


def test_the_overfit_gate_trains_and_measures_through_the_per_token_text():
    from typing import cast

    from torch import nn

    from text2motion.generation.model.text_encoder import CLIPTextEncoder
    from text2motion.generation.training.overfit import overfit_single_batch

    training = GeneratorTrainingConfig(cfg_dropout=0.0, pkeep=1.0, timeline_text=True)
    trainer = timeline_trainer(training)
    trainer.text_encoder = cast(CLIPTextEncoder, nn.Identity())
    seen: list[bool] = []
    original = trainer.token_generator.forward

    def spy(tokens, text_emb, step_text=None):
        seen.append(step_text is not None)
        return original(tokens, text_emb, step_text)

    trainer.token_generator.forward = spy
    metrics = overfit_single_batch(trainer, timed_batch(), "cpu", steps=2)
    assert metrics["steps"] >= 1 and seen and all(seen)


def test_timed_condition_accepts_the_real_encoder_shape_and_refuses_others():
    from text2motion.generation.timeline import text_vectors

    flat = torch.randn(3, 512)
    assert torch.equal(text_vectors(flat, 3), flat)
    assert torch.equal(text_vectors(flat.unsqueeze(1), 3), flat)
    with pytest.raises(ValueError, match="text encoder must give"):
        text_vectors(torch.randn(3, 2, 512), 3)
    with pytest.raises(ValueError, match="text encoder must give"):
        text_vectors(flat, 4)
