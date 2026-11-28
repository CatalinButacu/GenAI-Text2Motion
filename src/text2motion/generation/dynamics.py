from __future__ import annotations

import torch

from text2motion.motion.recovery import (
    recover_from_ric,
)
from text2motion.motion.representation import (
    FOOT_CONTACT_JOINTS,
    FPS,
    JOINTS,
    SLICES,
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
