from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scripts.evaluation import recall_probe as probe
from tests.evaluation.test_whole_stream_eval import SMALL

from text2motion.generation.contracts import Backbone, StudioSamplingConfig
from text2motion.generation.model.generator import MotionTokenGenerator
from text2motion.generation.model.streaming import decoding, loop
from text2motion.motion.representation import JOINTS


@pytest.mark.parametrize("delay", [-1, 36, 35.0, "35", True])
def test_refuses_malformed_delay(delay):
    with pytest.raises(ValueError, match="delay"):
        probe.token_counts(delay, False)


def test_sanity_scores_only_the_explicit_cue():
    assert probe.token_counts(0, True) == (40,)
    assert probe.token_counts(0, False) == (40, 40)
    with pytest.raises(ValueError, match="sanity"):
        probe.token_counts(35, True)


def test_wrist_feature_distinguishes_left_from_right():
    joints = np.zeros((3, JOINTS, 3))
    joints[:, 20, 1] = 1.4
    joints[:, 21, 1] = 1.0
    assert probe.wrist_height(joints, 20) == pytest.approx(0.4)
    joints[:, [20, 21]] = joints[:, [21, 20]]
    assert probe.wrist_height(joints, 20) == pytest.approx(-0.4)


def test_forward_velocity_follows_body_heading_not_world_axis():
    joints = np.zeros((3, JOINTS, 3))
    joints[:, 16, 2] = -0.2
    joints[:, 17, 2] = 0.2
    joints[:, 0, 0] = [0.0, 0.1, 0.2]
    assert probe.forward_velocity(joints, 20) == pytest.approx(2.0)
    joints[:, 0, 0] *= -1
    assert probe.forward_velocity(joints, 20) == pytest.approx(-2.0)
    joints[:, 17] = joints[:, 16]
    with pytest.raises(ValueError, match="facing"):
        probe.forward_velocity(joints, 20)


def test_paired_accuracy_uses_order_and_half_credit_for_ties():
    values = np.array([[[1, -1], [1, 1], [-1, 1], [2, 1]]])
    hits = probe.paired_accuracy(values)
    assert hits.tolist() == [[1, 0.5, 0, 1]]
    assert probe.bootstrap_interval(np.full((2, 4), 0.5)) == [0.5, 0.5]


def test_recall_scores_query_not_cue(monkeypatch):
    def decode(indices):
        features = torch.zeros(*indices.shape, 263)
        features[:2, :3, 4 + 3 * (20 - 1) + 1] = 1.0
        features[2:, :3, 4 + 3 * (21 - 1) + 1] = 1.0
        return features

    def fake_indices(pipeline, cue, counts, policy, seeds, sampling):
        return torch.zeros(len(seeds) * 2, sum(counts), dtype=torch.long)

    monkeypatch.setattr(probe, "SEGMENT_TOKENS", 3)
    monkeypatch.setattr(probe, "CUES", probe.CUES[:1])
    monkeypatch.setattr(probe, "paired_indices", fake_indices)
    pipeline = SimpleNamespace(
        downsample=1, tokenizer=SimpleNamespace(network=SimpleNamespace(decode=decode))
    )
    scaler = SimpleNamespace(denormalize=lambda clip: clip)
    policy = probe.chosen_policies(35, ["full_context"])[0]
    sampling = StudioSamplingConfig()
    args = SimpleNamespace(sanity=True, pairs=2, batch_size=2, fps=20)
    assert probe.run_case(pipeline, scaler, policy, 0, args, sampling)["accuracy"] == 1.0
    args.sanity = False
    assert probe.run_case(pipeline, scaler, policy, 35, args, sampling)["accuracy"] == 0.5


@pytest.mark.parametrize("backbone", list(Backbone))
@pytest.mark.parametrize("name", ["full_context", "window_35", "reset_19_keep_16"])
@torch.no_grad()
def test_tiny_model_shares_draws_at_exact_text_boundaries(monkeypatch, backbone, name):
    torch.manual_seed(2026)
    model = MotionTokenGenerator(replace(SMALL, backbone=backbone)).eval()
    cue = probe.CUES[0]
    texts = (cue.a, cue.b, probe.FILLER, probe.QUERY)

    def encode(prompts):
        return torch.tensor([texts.index(prompt) for prompt in prompts], dtype=torch.float32)[
            :, None, None
        ].expand(-1, 1, SMALL.d_text)

    draws = []
    projects = []
    sample = loop.sample_step
    project = loop.project_text

    def record_sample(model, logits, config, uniforms, index):
        draws.append(uniforms[:, index].clone())
        return sample(model, logits, config, uniforms, index)

    def record_project(model, text, guided):
        projects.append(text[:, 0, 0].tolist())
        return project(model, text, guided)

    monkeypatch.setattr(loop, "sample_step", record_sample)
    monkeypatch.setattr(loop, "project_text", record_project)
    pipeline = SimpleNamespace(token_generator=model, text_encoder=encode)
    (policy,) = probe.chosen_policies(probe.WINDOW, [name])
    counts = (3, 35, 3)
    tokens = probe.paired_indices(
        pipeline, cue, counts, policy, probe.stream_seeds(2), StudioSamplingConfig()
    )
    assert tokens.shape == (4, sum(counts), SMALL.num_codebooks)
    assert projects[:3] == [[0, 0, 1, 1]] * 3
    assert projects[3:38] == [[2, 2, 2, 2]] * 35
    assert projects[38:] == [[3, 3, 3, 3]] * 3
    assert all(torch.equal(step[:2], step[2:]) for step in draws)
    assert not torch.equal(draws[3][0], draws[3][1])


def random_cue_encoder(cue, device):
    texts = (cue.a, cue.b, probe.FILLER, probe.QUERY)
    encoded = {text: torch.randn(1, SMALL.d_text, device=device) for text in texts}
    return lambda prompts: torch.stack([encoded[p] for p in prompts])


def replay_mamba(backbone, sequence):
    state = backbone.init_state(len(sequence), sequence.device)
    hidden, state = backbone.step(sequence[:, 0], state)
    for embedded in sequence[:, 1:].unbind(1):
        hidden, state = backbone.step(embedded, state)
    return hidden, state


@pytest.mark.parametrize("name", ["window_35", "reset_19_keep_16"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@torch.no_grad()
def test_mamba_recall_prefill_matches_token_replay(monkeypatch, name, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(2026)
    cfg = replace(SMALL, backbone=Backbone.MAMBA, use_kernel=True)
    model = MotionTokenGenerator(cfg).to(device).eval()
    cue = probe.CUES[0]
    pipeline = SimpleNamespace(token_generator=model, text_encoder=random_cue_encoder(cue, device))
    (policy,) = probe.chosen_policies(probe.WINDOW, [name])
    logits = []
    sample = loop.sample_step

    def record(*args):
        logits.append(args[1].clone())
        return sample(*args)

    def generate():
        return probe.paired_indices(
            pipeline, cue, (4, 35, 5), policy, probe.stream_seeds(2), StudioSamplingConfig()
        )

    monkeypatch.setattr(loop, "sample_step", record)
    actual = generate()
    actual_logits = torch.stack(logits)
    logits.clear()
    monkeypatch.setattr(decoding, "prefill_mamba", replay_mamba)
    torch.testing.assert_close(actual, generate(), rtol=0, atol=0)
    torch.testing.assert_close(actual_logits, torch.stack(logits), rtol=1e-5, atol=1e-6)
