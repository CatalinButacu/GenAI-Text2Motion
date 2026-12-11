from types import MappingProxyType

import numpy as np
import pytest
from pydantic import ValidationError

from text2motion.app.requests.data import TrainTokenizerRequest
from text2motion.motion.normalization import MotionScaler
from text2motion.tokenization.contracts import TokenizerSchedule
from text2motion.tokenization.reconstruction_metrics import normalized_error_per_clip
from text2motion.tokenization.training.loop import target_message

REQUIRED = MappingProxyType({"config": "configs/default.yaml", "tokenizer": "fsq"})


@pytest.mark.parametrize(
    ("metric", "target", "message"),
    [
        ("recon_fid", None, "go together"),
        (None, 0.001, "go together"),
        ("loss", 0.001, "not one of"),
        ("feature_mse_norm", 0.0, "positive"),
        ("feature_mse_norm", -1.0, "positive"),
    ],
)
def test_a_bad_stop_rule_is_refused_by_the_schedule(metric, target, message):
    with pytest.raises(ValueError, match=message):
        TokenizerSchedule(epochs=10, eval_every=1, stop_metric=metric, stop_target=target)


def test_a_bad_stop_rule_is_refused_at_the_command_line():
    with pytest.raises(ValidationError, match="not one of"):
        TrainTokenizerRequest(**REQUIRED, stop_metric="loss", stop_target=0.001)
    with pytest.raises(ValidationError, match="go together"):
        TrainTokenizerRequest(**REQUIRED, stop_metric="recon_fid")


def test_the_run_stops_once_the_metric_reaches_the_target():
    schedule = TokenizerSchedule(
        epochs=10, eval_every=1, stop_metric="feature_mse_norm", stop_target=0.001
    )
    assert target_message(schedule, {"feature_mse_norm": 0.002}) == ""
    assert "reached the target" in target_message(schedule, {"feature_mse_norm": 0.001})


def test_no_stop_rule_never_stops_and_a_missing_metric_fails_loud():
    assert target_message(TokenizerSchedule(epochs=10, eval_every=1), {}) == ""
    schedule = TokenizerSchedule(epochs=10, eval_every=1, stop_metric="mpjpe_mm", stop_target=1.0)
    with pytest.raises(KeyError, match="not measured"):
        target_message(schedule, {"recon_fid": 0.1})


def test_the_normalized_error_is_the_mean_square_in_standard_units():
    scaler = MotionScaler(np.zeros(2, np.float32), np.array([1.0, 2.0], np.float32))
    reference = np.zeros((1, 3, 2), np.float32)
    reconstruction = np.tile(np.array([1.0, 2.0], np.float32), (1, 3, 1))
    assert normalized_error_per_clip(reference, reconstruction, scaler) == pytest.approx([1.0])


def test_an_unknown_precision_is_refused_by_the_trainer_and_the_command_line():
    import torch

    from text2motion.tokenization.training.trainer import TokenizerTrainer

    with pytest.raises(ValueError, match="precision"):
        TokenizerTrainer(torch.nn.Linear(2, 2), 1e-3, 0.0, 0.9, precision="fp8")
    with pytest.raises(ValidationError, match="precision"):
        TrainTokenizerRequest(**REQUIRED, precision="fp16")
    assert TrainTokenizerRequest(**REQUIRED).precision == "tf32"
