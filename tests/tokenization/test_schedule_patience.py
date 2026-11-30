from contextlib import contextmanager
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from text2motion.motion.contracts import RunOutputs
from text2motion.tokenization.contracts import (
    LearningRateSchedule,
    TokenizerConfig,
    TokenizerSchedule,
)
from text2motion.tokenization.network.finite_scalar import FiniteScalarQuantizationTokenizer
from text2motion.tokenization.training.loop import (
    epoch_learning_rate,
    patience_message,
    train_tokenizer,
)
from text2motion.tokenization.training.trainer import TokenizerTrainer

COSINE = LearningRateSchedule.COSINE


class StubTrainer:
    def __init__(self) -> None:
        self.base_lr = 1e-3
        self.best_epoch = -1
        self.steps_taken = 0
        self.optimizer = SimpleNamespace(param_groups=[{"lr": 1e-3}])
        self.trained_epochs = 0
        self.learning_rates: list[float] = []

    def train_epoch(self, loader, device, max_steps=None):
        self.trained_epochs += 1
        self.learning_rates.append(self.optimizer.param_groups[0]["lr"])
        return {"recon": 1.0, "total": 1.0, "perplexity": 1.0, "usage_frac": 1.0, "commit": 0.0}

    @contextmanager
    def ema_weights(self):
        yield torch.nn.Linear(1, 1)

    def resume_state(self, epoch, best_fid, run_dir):
        return {"epoch": epoch, "best_fid": best_fid, "best_epoch": self.best_epoch}


def test_each_epoch_writes_the_heartbeat_that_the_run_guard_watches(tmp_path):
    loader = SimpleNamespace(dataset=SimpleNamespace(set_epoch=lambda epoch: None))
    metrics = {"clips": 1, "mpjpe_mm": 1.0, "feature_l2": 1.0, "recon_fid": 1.0}
    train_tokenizer(
        cast(TokenizerTrainer, StubTrainer()),
        loader,
        TokenizerSchedule(epochs=3, eval_every=3),
        "cpu",
        lambda split: metrics,
        tmp_path / "tokenizer.pt",
        tmp_path / "tokenizer_last.pt",
        RunOutputs(run_dir=tmp_path),
    )
    assert (tmp_path / "heartbeat").read_text(encoding="utf-8") == "3"


def run(tmp_path, trainer: StubTrainer, schedule: TokenizerSchedule, fids: list[float]) -> float:
    loader = SimpleNamespace(dataset=SimpleNamespace(set_epoch=lambda epoch: None))
    scores = iter(fids)

    def evaluate(split):
        return {"clips": 1, "mpjpe_mm": 1.0, "feature_l2": 1.0, "recon_fid": next(scores)}

    return train_tokenizer(
        cast(TokenizerTrainer, trainer),
        loader,
        schedule,
        "cpu",
        evaluate,
        tmp_path / "tokenizer.pt",
        tmp_path / "tokenizer_last.pt",
    )


def test_constant_schedule_keeps_the_base_rate():
    schedule = TokenizerSchedule(epochs=10, eval_every=1)
    assert epoch_learning_rate(1e-3, 7, schedule) == 1e-3


def test_cosine_schedule_falls_from_the_base_rate_to_zero():
    schedule = TokenizerSchedule(epochs=100, eval_every=10, lr_schedule=COSINE)
    assert epoch_learning_rate(1e-3, 0, schedule) == pytest.approx(1e-3)
    assert epoch_learning_rate(1e-3, 50, schedule) == pytest.approx(5e-4)
    assert epoch_learning_rate(1e-3, 99, schedule) < 1e-6


def test_patience_shorter_than_the_evaluation_gap_is_rejected():
    with pytest.raises(ValueError, match="patience_epochs"):
        TokenizerSchedule(epochs=10, eval_every=10, patience_epochs=5)


def test_patience_message_waits_the_full_patience():
    schedule = TokenizerSchedule(epochs=500, eval_every=10, patience_epochs=50)
    trainer = cast(TokenizerTrainer, SimpleNamespace(best_epoch=9))
    assert patience_message(schedule, trainer, 58) == ""
    assert "the run stops" in patience_message(schedule, trainer, 59)


def test_training_stops_after_the_patience_without_improvement(tmp_path):
    trainer = StubTrainer()
    schedule = TokenizerSchedule(epochs=100, eval_every=1, patience_epochs=3)
    best = run(tmp_path, trainer, schedule, [0.5, 0.4, 0.6, 0.6, 0.6, 0.1])
    assert best == pytest.approx(0.4)
    assert trainer.best_epoch == 1
    assert trainer.trained_epochs == 5


def test_training_without_patience_runs_every_epoch_with_the_cosine_rate(tmp_path):
    trainer = StubTrainer()
    schedule = TokenizerSchedule(epochs=4, eval_every=1, lr_schedule=COSINE)
    run(tmp_path, trainer, schedule, [0.5, 0.6, 0.7, 0.8])
    assert trainer.trained_epochs == 4
    assert trainer.learning_rates[0] == pytest.approx(1e-3)
    assert trainer.learning_rates == sorted(trainer.learning_rates, reverse=True)


def test_best_epoch_survives_a_resume_file():
    config = TokenizerConfig(width=32, num_quantizers=2, n_resblocks=1)
    torch.manual_seed(2026)
    first = TokenizerTrainer(FiniteScalarQuantizationTokenizer(config), 1e-3, 0.0, 0.9)
    first.best_epoch = 41
    state = first.resume_state(44, 0.2, None)
    second = TokenizerTrainer(FiniteScalarQuantizationTokenizer(config), 1e-3, 0.0, 0.9)
    assert second.load_resume_state(state, False) == (45, 0.2)
    assert second.best_epoch == 41


def test_an_old_resume_file_counts_patience_from_its_epoch():
    config = TokenizerConfig(width=32, num_quantizers=2, n_resblocks=1)
    first = TokenizerTrainer(FiniteScalarQuantizationTokenizer(config), 1e-3, 0.0, 0.9)
    state = first.resume_state(44, 0.2, None)
    del state["best_epoch"]
    second = TokenizerTrainer(FiniteScalarQuantizationTokenizer(config), 1e-3, 0.0, 0.9)
    second.load_resume_state(state, False)
    assert second.best_epoch == 44
