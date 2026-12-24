from types import SimpleNamespace
from typing import Any

import torch

from text2motion.app.stages.train_generator import initial_text_encoder


def stub_app() -> Any:
    models = SimpleNamespace(load_text_encoder=lambda state=None: state)
    return SimpleNamespace(device="cpu", models=models)


def test_text_encoder_starts_from_the_checkpoint_weights(tmp_path):
    path = tmp_path / "twin.pt"
    trained = {"text_projection": torch.full((2, 2), 3.0)}
    torch.save({"generator": {"w": torch.zeros(1)}, "text_encoder": trained}, path)
    loaded: Any = initial_text_encoder(stub_app(), path)
    assert torch.equal(loaded["text_projection"], trained["text_projection"])


def test_text_encoder_stays_original_without_trained_text_weights(tmp_path):
    path = tmp_path / "prior.pt"
    torch.save({"generator": {"w": torch.zeros(1)}}, path)
    assert initial_text_encoder(stub_app(), path) is None
    assert initial_text_encoder(stub_app(), None) is None
