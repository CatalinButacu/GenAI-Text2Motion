from __future__ import annotations

import torch
from torch.nn import functional as F

from text2motion.generation.model.mamba import MambaBackbone


def prefill_mamba(
    backbone: MambaBackbone, sequence: torch.Tensor
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    state = []
    for block in backbone.typed_blocks():
        use_kernel = block.mixer.use_kernel and sequence.is_cuda
        update, ssm, inputs = block.mixer.scan_sequence(block.norm(sequence), use_kernel=use_kernel)
        sequence = sequence + update
        history = F.pad(inputs.transpose(1, 2), (block.mixer.d_conv - 1, 0))
        state.append(
            (
                ssm.clone(memory_format=torch.contiguous_format),
                history[..., inputs.size(1) :].clone(),
            )
        )
    return backbone.norm_f(sequence[:, -1]), state
