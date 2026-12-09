from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch
from torch import nn
from torch.nn import functional as F

DT_MIN = 1e-3
DT_MAX = 1e-1
DT_FLOOR = 1e-4
ROTARY_BASE = 10000.0


############################################################
#       RMSNorm
############################################################
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, self.weight.shape, self.weight, self.eps)


EMBEDDING_STD = 0.02


def init_reference_embedding(embedding: nn.Embedding) -> None:
    nn.init.normal_(embedding.weight, std=EMBEDDING_STD)


def zero_linear_bias(layer: nn.Linear) -> None:
    if layer.bias is None:
        raise ValueError("the reference init zeros a bias that this layer does not have")
    nn.init.zeros_(layer.bias)


def init_text_bias(layer: nn.Linear, std: float) -> None:
    if std < 0:
        raise ValueError(f"text_bias_std must be >= 0, got {std}")
    if std == 0:
        zero_linear_bias(layer)
        return
    if layer.bias is None:
        raise ValueError("text_bias_std needs a text projection with a bias")
    nn.init.normal_(layer.bias, std=std)


MAPPER_START_STD = 1e-3


############################################################
#       TextMapper
############################################################
class TextMapper(nn.Module):
    def __init__(self, d_text: int, hidden: int, tokens: int, d_model: int) -> None:
        super().__init__()
        if hidden < 1 or tokens < 1:
            raise ValueError(
                f"text mapper needs hidden >= 1 and tokens >= 1, got {hidden}, {tokens}"
            )
        self.tokens = tokens
        self.d_model = d_model
        self.net = nn.Sequential(
            nn.Linear(d_text, hidden), nn.GELU(), nn.Linear(hidden, tokens * d_model)
        )

    def output_layer(self) -> nn.Linear:
        layer = self.net[2]
        if not isinstance(layer, nn.Linear):
            raise TypeError(f"the text mapper output must be a Linear layer, got {type(layer)}")
        return layer

    def forward(self, text: torch.Tensor) -> torch.Tensor:
        batch, length, _ = text.shape
        return self.net(text).reshape(batch, length * self.tokens, self.d_model)

    def start_from_prefix(self, prefix_bias: torch.Tensor) -> None:
        if prefix_bias.shape != (self.d_model,):
            raise ValueError(
                f"prior prefix bias must have shape ({self.d_model},), got {tuple(prefix_bias.shape)}"
            )
        last = self.output_layer()
        with torch.no_grad():
            nn.init.normal_(last.weight, std=MAPPER_START_STD)
            last.bias.copy_(prefix_bias.repeat(self.tokens))


def build_text_path(
    d_text: int, d_model: int, hidden: int, tokens: int, bias_std: float
) -> nn.Module:
    if hidden == 0 and tokens == 1:
        layer = nn.Linear(d_text, d_model)
        init_text_bias(layer, bias_std)
        return layer
    mapper = TextMapper(d_text, hidden, tokens, d_model)
    init_text_bias(mapper.output_layer(), bias_std)
    return mapper


def init_residual_output(layer: nn.Linear, residual_count: int) -> None:
    if residual_count < 1:
        raise ValueError(f"residual_count must be >= 1, got {residual_count}")
    with torch.no_grad():
        nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
        layer.weight.div_(math.sqrt(residual_count))


def rotary_angles(positions: torch.Tensor, d_head: int) -> torch.Tensor:
    if d_head % 2:
        raise ValueError(f"rotary positions need an even head size, got {d_head}")
    steps = torch.arange(0, d_head, 2, device=positions.device, dtype=torch.float32)
    return positions.float()[:, None] * ROTARY_BASE ** (-steps / d_head)[None, :]


def apply_rotary(t: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    half = t.size(-1) // 2
    first, second = t[..., :half], t[..., half:]
    cos, sin = angles.cos().to(t.dtype), angles.sin().to(t.dtype)
    return torch.cat([first * cos - second * sin, first * sin + second * cos], dim=-1)


############################################################
#       SequenceBackbone
############################################################
class SequenceBackbone(nn.Module, ABC):
    @property
    @abstractmethod
    def max_positions(self) -> int | None: ...

    @abstractmethod
    def init_state(self, batch: int, device: torch.device) -> list: ...

    @abstractmethod
    def step(self, x_t: torch.Tensor, state: list) -> tuple[torch.Tensor, list]: ...


def init_reference_dt(dt_proj: nn.Linear, dt_rank: int) -> None:
    bound = dt_rank**-0.5
    span = math.log(DT_MAX) - math.log(DT_MIN)
    with torch.no_grad():
        nn.init.uniform_(dt_proj.weight, -bound, bound)
        dt = torch.exp(torch.rand(dt_proj.out_features) * span + math.log(DT_MIN))
        dt = dt.clamp(min=DT_FLOOR)
        dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))


def parallel_scan(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    length = a.size(1)
    shift = 1
    while shift < length:
        pad = (0, 0, 0, 0, shift, 0)
        a_prev = F.pad(a[:, :-shift], pad, value=1.0)
        x_prev = F.pad(x[:, :-shift], pad, value=0.0)
        x = x + a * x_prev
        a = a * a_prev
        shift *= 2
    return x
