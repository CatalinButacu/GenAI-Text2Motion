from __future__ import annotations

import torch
from torch.nn import functional as F

from text2motion.motion.recovery import (
    recover_from_ric,
)
from text2motion.motion.representation import (
    FOOT_CONTACT_JOINTS,
    FPS,
    JOINTS,
    SLICES,
)

GUIDANCE = 6.0
DRAWN_CODES = 2
SAMPLES_PER_BONE = 12
CONTACT_LIMITS = (
    ((18, 20), (0, 9), 0.12),
    ((19, 21), (0, 9), 0.12),
    ((18, 20), (1, 4), 0.08),
    ((19, 21), (2, 5), 0.08),
    ((18, 20), (19, 21), 0.06),
    ((18, 20), (12, 15), 0.10),
    ((19, 21), (12, 15), 0.10),
    ((4, 7), (5, 8), 0.07),
)


def frame_mask(recon: torch.Tensor, frame_lengths: torch.Tensor | None) -> torch.Tensor | None:
    if frame_lengths is None:
        return None
    return (
        torch.arange(recon.size(1), device=recon.device)[None, :] < frame_lengths[:, None]
    ).float()[..., None]


def dynamics_terms(
    recon: torch.Tensor,
    gt: torch.Tensor,
    frame_lengths: torch.Tensor | None,
    mean: torch.Tensor,
    std: torch.Tensor,
    fps: int = FPS,
) -> dict[str, torch.Tensor]:
    per_evaluator_frame = fps / FPS
    recon_positions = recover_from_ric(recon * std + mean, JOINTS)
    gt_raw = gt * std + mean
    gt_positions = recover_from_ric(gt_raw, JOINTS)
    mask = frame_mask(recon, frame_lengths)
    valid = torch.ones_like(recon[..., :1]) if mask is None else mask
    return {
        "foot_skate": foot_skate_term(recon_positions, gt_raw, valid) * per_evaluator_frame,
        "accel": acceleration_term(recon_positions, gt_positions, valid) * per_evaluator_frame**2,
    }


def foot_skate_term(
    recon_positions: torch.Tensor, gt_raw: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    feet = list(FOOT_CONTACT_JOINTS)
    foot_velocity = (
        recon_positions[:, 1:, feet][..., [0, 2]] - recon_positions[:, :-1, feet][..., [0, 2]]
    )
    contact = gt_raw[:, :-1, SLICES["foot"]].clamp(0.0, 1.0) * valid[:, 1:]
    return (foot_velocity.norm(dim=-1) * contact).sum() / contact.sum().clamp(min=1.0)


def acceleration_term(
    recon_positions: torch.Tensor, gt_positions: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    recon_acceleration = (
        recon_positions[:, 2:] - 2 * recon_positions[:, 1:-1] + recon_positions[:, :-2]
    )
    gt_acceleration = gt_positions[:, 2:] - 2 * gt_positions[:, 1:-1] + gt_positions[:, :-2]
    acceleration_valid = (valid[:, 2:] * valid[:, 1:-1] * valid[:, :-2]).unsqueeze(-1)
    acceleration_gap = (recon_acceleration - gt_acceleration).abs() * acceleration_valid
    return acceleration_gap.sum() / (acceleration_valid.sum().clamp(min=1.0) * JOINTS * 3)


def drawn_codes(
    logits: torch.Tensor, null_logits: torch.Tensor, tables: list[torch.Tensor]
) -> list[torch.Tensor]:
    null = null_logits.detach().float()
    guided = null + GUIDANCE * (logits.float() - null)
    codes = []
    for level, table in enumerate(tables):
        chances = guided[..., level, : table.size(0)].softmax(-1)
        if level < DRAWN_CODES:
            drawn = torch.multinomial(chances.detach().flatten(0, -2), 1).view(chances.shape[:-1])
            chances = F.one_hot(drawn, table.size(0)) + chances - chances.detach()
        codes.append(chances @ table.float())
    return codes


def bone_points(positions: torch.Tensor, bone: tuple[int, int]) -> torch.Tensor:
    share = torch.linspace(0, 1, SAMPLES_PER_BONE, device=positions.device)[:, None]
    first, last = positions[..., bone[0], None, :], positions[..., bone[1], None, :]
    return first * (1 - share) + last * share


def bone_gaps(positions: torch.Tensor) -> torch.Tensor:
    gaps = [
        torch.cdist(bone_points(positions, first), bone_points(positions, second)).amin((-1, -2))
        for first, second, _ in CONTACT_LIMITS
    ]
    return torch.stack(gaps, dim=-1)


def crossing_term(
    motion: torch.Tensor,
    gt: torch.Tensor,
    frame_lengths: torch.Tensor | None,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    limits = torch.tensor([limit for *_, limit in CONTACT_LIMITS], device=motion.device)
    allowed = torch.minimum(bone_gaps(recover_from_ric(gt * std + mean, JOINTS)), limits)
    gaps = bone_gaps(recover_from_ric(motion * std + mean, JOINTS))
    depth = ((allowed - gaps).clamp(min=0) / limits).sum(-1, keepdim=True)
    mask = frame_mask(motion, frame_lengths)
    valid = torch.ones_like(depth) if mask is None else mask
    return (depth * valid).sum() / valid.sum().clamp(min=1.0)
