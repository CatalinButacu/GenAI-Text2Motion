from dataclasses import replace

import pytest
import torch
from scripts.evaluation import history_ce_sweep as sweep

from text2motion.generation.contracts import Backbone, GeneratorConfig, PositionEncoding
from text2motion.generation.model.generator import MotionTokenGenerator


def tiny_model(backbone: Backbone) -> MotionTokenGenerator:
    torch.manual_seed(sweep.SEED)
    return MotionTokenGenerator(
        GeneratorConfig(
            backbone=backbone,
            position=PositionEncoding.ROTARY,
            d_model=16,
            n_layers=1,
            d_text=8,
            num_codebooks=2,
            codebook_size=8,
            d_state=4,
            n_heads=2,
            dt_rank=2,
            per_step_text=True,
        )
    ).eval()


@pytest.mark.parametrize("backbone", tuple(Backbone))
def test_sweep_scores_identical_targets_for_both_twins(backbone, monkeypatch):
    model = tiny_model(backbone)
    tokens = torch.randint(0, 8, (39, 2))
    text = torch.randn(39, 8)
    recording = sweep.EncodedRecording("real", tokens, text)
    donor = sweep.EncodedRecording("donor", (tokens + 1) % 8, text)
    seen = []
    real_ce = sweep.token_ce_loss

    def spy(logits, targets):
        seen.append(targets.reshape(-1, 2))
        return real_ce(logits, targets)

    monkeypatch.setattr(sweep, "token_ce_loss", spy)
    with torch.inference_mode():
        scores = sweep.recording_ce(model, recording, (8, 36), donor, batch_size=2)
    assert tuple(scores) == ("8", "36", "full", "shuffle")
    chunks = (seen[:2], seen[2:4], seen[4:5], seen[5:])
    for chunk in chunks:
        torch.testing.assert_close(torch.cat(chunk), tokens[36:])


def test_shuffle_replaces_only_old_motion_and_keeps_timed_text():
    tokens = torch.arange(39)[:, None]
    text = torch.arange(39)[:, None]
    recording = sweep.EncodedRecording("real", tokens, text)
    donor = torch.tensor([[100], [101]])
    positions = torch.tensor([36, 38])

    def check_model(motion, prefix, step_text):
        assert motion[0, :3, 0].tolist() == [100, 1, 2]
        assert motion[1, :4, 0].tolist() == [100, 101, 100, 3]
        torch.testing.assert_close(prefix, text[:1].expand(2, 1, -1))
        torch.testing.assert_close(step_text[0, :37], text[:37])
        torch.testing.assert_close(step_text[1], text)
        return step_text

    torch.testing.assert_close(
        sweep.window_logits(check_model, recording, positions, None, donor), text[positions]
    )


@pytest.mark.parametrize("backbone", tuple(Backbone))
def test_eight_token_window_excludes_old_motion_and_the_target(backbone):
    model = tiny_model(backbone)
    tokens = torch.randint(0, 8, (20, 2))
    text = torch.randn(20, 8)
    recording = sweep.EncodedRecording("real", tokens, text)
    target = torch.tensor([17])
    changed = tokens.clone()
    changed[:9] = (changed[:9] + 1) % 8
    changed[17:] = (changed[17:] + 1) % 8
    control = replace(recording, tokens=changed)
    with torch.inference_mode():
        logits = sweep.window_logits(model, recording, target, 8, None)
        torch.testing.assert_close(logits, sweep.window_logits(model, control, target, 8, None))
        reference = model(tokens[None, 9:18], text[None, :1], text[None, 9:18])
        torch.testing.assert_close(logits, reference[:, -1])
        full = sweep.window_logits(model, recording, target, None, None)
        assert not torch.allclose(full, sweep.window_logits(model, control, target, None, None))


def test_paired_recording_delta_is_exactly_zero_for_full():
    scores = [{"8": 4.0, "full": 1.0}, {"8": 8.0, "full": 7.0}]
    summary = sweep.summarize(scores)
    assert summary["8"] == {
        "mean_ce": 6.0,
        "delta_mean": 2.0,
        "delta_ci_lo": 1.0,
        "delta_ci_hi": 3.0,
    }
    assert summary["full"] == {
        "mean_ce": 4.0,
        "delta_mean": 0.0,
        "delta_ci_lo": 0.0,
        "delta_ci_hi": 0.0,
    }


def test_target_cap_keeps_original_positions_and_aligned_labels():
    tokens = torch.arange(9)[:, None]
    recording = sweep.EncodedRecording("real", tokens, tokens + 100)
    capped = recording.capped(5)
    torch.testing.assert_close(capped.tokens, tokens[:5])
    torch.testing.assert_close(capped.step_text, tokens[:5] + 100)
    torch.testing.assert_close(recording.capped(None).tokens, tokens)


@pytest.mark.parametrize(
    "values",
    [
        (),
        ("full",),
        ("8",),
        ("0", "full"),
        ("8", "8", "full"),
        ("35", "8", "full"),
        ("8", "full", "100", "full"),
    ],
)
def test_malformed_histories_are_refused(values):
    with pytest.raises(ValueError, match="--histories"):
        sweep.parse_histories(values)
