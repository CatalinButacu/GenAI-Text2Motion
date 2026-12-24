from __future__ import annotations

import pytest
import torch
from torch import nn

from text2motion.generation.training.optimizer import clip_gradients


def parameters_with(*gradients: list[float]) -> list[nn.Parameter]:
    parameters = [nn.Parameter(torch.zeros(len(values))) for values in gradients]
    for parameter, values in zip(parameters, gradients, strict=True):
        parameter.grad = torch.tensor(values)
    return parameters


def gradient_values(parameter: nn.Parameter) -> list[float]:
    assert parameter.grad is not None
    return parameter.grad.tolist()


def test_finite_gradients_whose_squares_overflow_are_clipped() -> None:
    parameters = parameters_with([3e19, 0.0], [4e19])
    norm = clip_gradients(parameters, 1.0)
    assert float(norm) == pytest.approx(5e19)
    assert gradient_values(parameters[0]) == pytest.approx([0.6, 0.0])
    assert gradient_values(parameters[1]) == pytest.approx([0.8])


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_a_non_finite_gradient_stops_the_run(value: float) -> None:
    with pytest.raises(RuntimeError, match="non-finite"):
        clip_gradients(parameters_with([1.0, value]), 1.0)


def test_ordinary_gradients_match_the_torch_clipping() -> None:
    torch.manual_seed(0)
    values = [torch.randn(50).tolist(), torch.randn(7).tolist()]
    ours, reference = parameters_with(*values), parameters_with(*values)
    norm = clip_gradients(ours, 1.0)
    assert float(norm) == pytest.approx(float(nn.utils.clip_grad_norm_(reference, 1.0)), rel=1e-6)
    for left, right in zip(ours, reference, strict=True):
        torch.testing.assert_close(left.grad, right.grad)


def test_parameters_without_gradients_are_ignored() -> None:
    parameters = [*parameters_with([0.3, 0.4]), nn.Parameter(torch.zeros(2))]
    clip_gradients(parameters, 1.0)
    assert gradient_values(parameters[0]) == pytest.approx([0.3, 0.4])
    assert parameters[1].grad is None
