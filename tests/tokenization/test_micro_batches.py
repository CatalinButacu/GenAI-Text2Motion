import pytest
import torch

from text2motion.app.requests.data import TrainTokenizerRequest
from text2motion.tokenization.contracts import TokenizerConfig, TokenizerKind
from text2motion.tokenization.network.finite_scalar import FiniteScalarQuantizationTokenizer
from text2motion.tokenization.training.trainer import TokenizerTrainer, micro_batches_of

CFG = TokenizerConfig(in_dim=263, width=64, downsample=4, num_quantizers=2, fsq_levels=(4, 4))


def gradients_after_one_step(
    micro_batches: int, motion: torch.Tensor, lengths: torch.Tensor
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    torch.manual_seed(2026)
    network = FiniteScalarQuantizationTokenizer(CFG).eval()
    trainer = TokenizerTrainer(
        network, lr=1e-3, weight_decay=0.0, ema_decay=0.9, micro_batches=micro_batches
    )
    parts = trainer.train_step(motion, lengths)
    gradients = {
        name: parameter.grad.clone()
        for name, parameter in network.named_parameters()
        if parameter.grad is not None
    }
    return gradients, parts


def relative_gap(first: dict[str, torch.Tensor], second: dict[str, torch.Tensor]) -> float:
    difference = torch.cat([(first[name] - second[name]).flatten() for name in first])
    reference = torch.cat([first[name].flatten() for name in first])
    return float(difference.norm() / reference.norm())


def test_micro_batches_give_the_full_batch_gradient_for_full_clips():
    torch.manual_seed(7)
    motion = torch.randn(4, 32, 263)
    lengths = torch.full((4,), 32)
    whole, whole_parts = gradients_after_one_step(1, motion, lengths)
    split, split_parts = gradients_after_one_step(2, motion, lengths)
    assert whole.keys() == split.keys()
    assert relative_gap(whole, split) < 1e-5
    for key in ("recon", "total", "commit"):
        assert torch.allclose(whole_parts[key], split_parts[key], atol=1e-6), key


def test_micro_batches_weight_padded_clips_by_their_frames():
    torch.manual_seed(7)
    motion = torch.randn(4, 32, 263)
    lengths = torch.tensor([32, 30, 12, 8])
    whole, _ = gradients_after_one_step(1, motion, lengths)
    split, _ = gradients_after_one_step(2, motion, lengths)
    chunks = micro_batches_of(motion, lengths, 2)
    assert [weight for _, _, weight in chunks] == pytest.approx([62 / 82, 20 / 82])
    assert relative_gap(whole, split) < 0.05


def test_a_batch_smaller_than_the_micro_batch_count_fails():
    with pytest.raises(ValueError, match="cannot split into 3 parts"):
        micro_batches_of(torch.randn(2, 8, 263), None, 3)


def test_the_trainer_needs_at_least_one_micro_batch():
    with pytest.raises(ValueError, match="at least 1"):
        TokenizerTrainer(FiniteScalarQuantizationTokenizer(CFG), 1e-3, 0.0, 0.9, micro_batches=0)


def test_the_request_keeps_one_micro_batch_by_default(tmp_path):
    request = TrainTokenizerRequest(
        config=tmp_path / "unused.yaml", tokenizer=TokenizerKind.FINITE_SCALAR
    )
    assert request.micro_batches == 1
