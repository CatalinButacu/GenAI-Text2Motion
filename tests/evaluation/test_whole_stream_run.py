from dataclasses import replace
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest
import torch
from scripts.evaluation import whole_stream_data as data
from scripts.evaluation import whole_stream_run as run
from scripts.evaluation.long_stream import chosen_policies
from tests.evaluation.test_whole_stream_eval import SMALL

from text2motion.generation.contracts import Backbone, StudioSamplingConfig
from text2motion.generation.model.generator import MotionTokenGenerator

TEXTS = MappingProxyType({"walk": 1.0, "run": -1.0, "jump": 0.5})


def fake_pipeline(per_step_text: bool) -> SimpleNamespace:
    torch.manual_seed(0)
    model = MotionTokenGenerator(replace(SMALL, per_step_text=per_step_text)).eval()

    def encode(texts: list[str]) -> torch.Tensor:
        return torch.stack([torch.full((1, 16), TEXTS[text]) for text in texts])

    def decode(indices: torch.Tensor) -> torch.Tensor:
        frames = indices.float().repeat_interleave(2, dim=1)[..., :1] * 0.01
        ramp = torch.linspace(0, 1, 263).expand(*frames.shape[:2], 263)
        return frames * ramp + 0.001 * torch.arange(frames.size(1))[None, :, None]

    network = SimpleNamespace(decode=decode)
    return SimpleNamespace(
        token_generator=model,
        text_encoder=encode,
        tokenizer=SimpleNamespace(network=network),
        downsample=2,
    )


def fake_evaluator() -> SimpleNamespace:
    def embed(clips: list[np.ndarray]) -> np.ndarray:
        return np.stack([np.r_[clip.mean(0)[::40], clip.std(0)[::40]] for clip in clips])

    resources = SimpleNamespace(device="cpu", denormalize=lambda clip: clip)
    return SimpleNamespace(resources=resources, compute_motion_embeddings=embed)


def recordings() -> tuple[data.HeldOutRecording, ...]:
    rng = np.random.default_rng(0)
    timeline = ((0, 200, "walk"), (180, 400, "run"), (400, 501, "jump"))
    return tuple(
        data.HeldOutRecording(f"W00000{i}", rng.normal(size=(501, 263)) * 0.01, timeline)
        for i in range(2)
    )


def setup(evaluator) -> run.WholeSetup:
    chosen = data.buckets((0.0, 10.0))
    found = recordings()
    return run.WholeSetup(
        recordings=found,
        buckets=chosen,
        window_frames=100,
        samples=2,
        sampling=StudioSamplingConfig(),
        reference=run.reference(evaluator, found, chosen, 100, 2),
    )


@pytest.mark.parametrize(
    ("name", "per_step"), [("full_context", True), ("reset_19_keep_16", False)]
)
def test_run_policy_scores_every_bucket(name: str, per_step: bool):
    evaluator = fake_evaluator()
    (policy,) = chosen_policies(35, [name])
    with torch.no_grad():
        result = run.run_policy(
            policy, fake_pipeline(per_step), evaluator, setup(evaluator), per_step
        )
    rows = result["buckets"]
    assert [row["bucket"] for row in rows] == ["0-10s", "10s+"]
    assert [row["real_windows"] for row in rows] == [4, 6]
    assert [row["generated_windows"] for row in rows] == [8, 12]
    assert all(np.isfinite(row["fid"]) and "foot_skate_m_per_s" in row for row in rows)
    assert result["mean_fid_from_10s"] == rows[1]["fid"]
    assert result["text_follow"] == (run.PER_TOKEN if per_step else run.AT_REANCHORS)


def test_reference_rejects_thin_buckets():
    evaluator = fake_evaluator()
    with pytest.raises(ValueError, match="fewer than 2"):
        run.reference(evaluator, recordings(), data.buckets(), 100, 2)


def test_bad_decoded_motion_raises():
    pipeline = fake_pipeline(True)
    pipeline.tokenizer.network.decode = lambda indices: torch.full((1, 4, 263), float("nan"))
    resources = fake_evaluator().resources
    with pytest.raises(RuntimeError, match="finite motion"):
        run.decoded_streams(pipeline, resources, torch.zeros(1, 2, 2, dtype=torch.long))


def test_transformer_backbone_streams_too():
    pipeline = fake_pipeline(True)
    pipeline.token_generator = MotionTokenGenerator(
        replace(SMALL, backbone=Backbone.TRANSFORMER, max_seq_len=512)
    ).eval()
    with torch.no_grad():
        streams = run.per_token_streams(
            pipeline, fake_evaluator().resources, (("walk", 5),), 2, StudioSamplingConfig()
        )
    assert [stream.shape for stream in streams] == [(10, 263), (10, 263)]
