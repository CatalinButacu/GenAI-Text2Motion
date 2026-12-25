from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from text2motion.dataset.training.batching import TimedMotionBatch
from text2motion.generation.contracts import GeneratorTrainingConfig, MixedPrecisionMode
from text2motion.generation.losses import LossBatch, LossSetup, generator_loss
from text2motion.generation.model.generator import MotionTokenGenerator
from text2motion.generation.timeline import TimedCondition, timed_condition
from text2motion.motion.contracts import MotionBatch
from text2motion.motion.kinematics import Skeleton
from text2motion.motion.representation import KINEMATIC_CHAINS, RAW_OFFSETS

if TYPE_CHECKING:
    from text2motion.generation.training.trainer import GeneratorTrainer


def build_kinematic_context(
    token_generator: MotionTokenGenerator,
    training_config: GeneratorTrainingConfig,
    mean: np.ndarray | None,
    std: np.ndarray | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, Skeleton | None]:
    if not training_config.loss_weights.needs_positions:
        return None, None, None
    if mean is None or std is None:
        raise ValueError(
            "FK-consistency and dynamics losses need mean/std (pass them to GeneratorTrainer)"
        )
    device = next(token_generator.parameters()).device
    mean_tensor = torch.from_numpy(np.asarray(mean, dtype=np.float32)).to(device)
    std_tensor = torch.from_numpy(np.asarray(std, dtype=np.float32)).to(device)
    skeleton = Skeleton(torch.tensor(RAW_OFFSETS), KINEMATIC_CHAINS, str(device))
    return mean_tensor, std_tensor, skeleton


def unguided_logits(
    trainer: GeneratorTrainer, input_tokens: torch.Tensor, text_emb: torch.Tensor, training: bool
) -> torch.Tensor | None:
    if not training or trainer.training_config.loss_weights.crossing <= 0:
        return None
    with torch.no_grad():
        return trainer.token_generator(input_tokens, torch.zeros_like(text_emb))


############################################################
#       GeneratorBatch
############################################################
class GeneratorBatch:
    def __init__(
        self, trainer: GeneratorTrainer, mean: np.ndarray | None, std: np.ndarray | None
    ) -> None:
        self.trainer = trainer
        self._mean, self._std, self._skeleton = build_kinematic_context(
            trainer.token_generator, trainer.training_config, mean, std
        )

    def encode(self, texts: list[str]) -> torch.Tensor:
        if self.trainer.text_encoder is None:
            raise RuntimeError("trainer has no text_encoder; pass a precomputed text_emb instead")
        return self.trainer.text_encoder(texts)

    def condition(
        self, batch: MotionBatch | TimedMotionBatch
    ) -> tuple[torch.Tensor, TimedCondition | None]:
        config = self.trainer.training_config
        if not (config.timeline_text and isinstance(batch, TimedMotionBatch)):
            return self.encode(list(batch.captions)), None
        timed = timed_condition(
            batch,
            self.encode,
            self.trainer.downsample,
            config.weight_frames,
            self.trainer.token_generator.cfg,
        )
        return timed.prefix_text, timed

    def drop_text(
        self, text_emb: torch.Tensor, step_text: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.trainer.training_config.cfg_dropout <= 0:
            return text_emb, step_text
        keep_shape = (text_emb.size(0),) + (1,) * (text_emb.dim() - 1)
        keep = (
            torch.rand(keep_shape, device=text_emb.device)
            >= self.trainer.training_config.cfg_dropout
        ).float()
        dropped = None if step_text is None else step_text * keep.reshape(-1, 1, 1)
        return text_emb * keep, dropped

    def append_end_targets(
        self, target_tokens: torch.Tensor, lengths: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, t_tokens, _ = target_tokens.shape
        device = target_tokens.device
        end_id = self.trainer.token_generator.end_id
        if end_id is None:
            raise ValueError("the generator has no end token; set use_end_token")
        if lengths is None:
            token_lengths = torch.full((batch,), t_tokens, device=device, dtype=torch.long)
        else:
            token_lengths = (lengths // self.trainer.downsample).clamp(min=1, max=t_tokens)
        pad = torch.full_like(target_tokens[:, :1], end_id)
        target_tokens = torch.cat([target_tokens, pad], dim=1)
        target_tokens[torch.arange(batch, device=device), token_lengths] = end_id
        return target_tokens, token_lengths + 1

    def token_targets(
        self,
        gt_motion: torch.Tensor,
        lengths: torch.Tensor | None,
        with_training_noise: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        with torch.no_grad():
            target_tokens = self.trainer.tokenizer_network.encode(gt_motion)

        token_lengths = None
        if self.trainer.token_generator.end_id is not None:
            target_tokens, token_lengths = self.append_end_targets(target_tokens, lengths)

        input_tokens = target_tokens
        if with_training_noise and self.trainer.training_config.pkeep < 1.0:
            input_tokens = self.corrupt_tokens(target_tokens)
        return target_tokens, token_lengths, input_tokens

    def corrupt_tokens(self, target_tokens: torch.Tensor) -> torch.Tensor:
        shape = target_tokens.shape
        if self.trainer.training_config.pkeep_whole_step:
            shape = (*shape[:-1], 1)
        corrupt = (
            torch.rand(shape, device=target_tokens.device) >= self.trainer.training_config.pkeep
        )
        random_tokens = torch.randint_like(
            target_tokens, self.trainer.token_generator.cfg.codebook_size
        )
        return torch.where(corrupt, random_tokens, target_tokens)

    def loss_parts(
        self,
        gt_motion: torch.Tensor,
        text_emb: torch.Tensor,
        lengths: torch.Tensor | None,
        target_tokens: torch.Tensor,
        token_lengths: torch.Tensor | None,
        input_tokens: torch.Tensor,
        with_training_noise: bool,
        timed: TimedCondition | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        amp_on = self.trainer.training_config.amp == MixedPrecisionMode.BF16 and gt_motion.is_cuda
        step_text, weights = (None, None) if timed is None else timed.aligned(input_tokens.size(1))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
            logits = self.predict(input_tokens, text_emb, step_text, with_training_noise)
            return generator_loss(
                LossBatch(
                    logits=logits,
                    target_tokens=target_tokens,
                    gt_motion=gt_motion,
                    lengths=lengths,
                    token_lengths=token_lengths,
                    token_weights=weights,
                    null_logits=unguided_logits(
                        self.trainer, input_tokens, text_emb, with_training_noise
                    ),
                ),
                self.loss_setup(),
            )

    def predict(
        self,
        input_tokens: torch.Tensor,
        text_emb: torch.Tensor,
        step_text: torch.Tensor | None,
        with_training_noise: bool,
    ) -> torch.Tensor:
        unconditional = self.trainer.training_config.cfg_dropout >= 1.0
        noisy = with_training_noise or unconditional
        condition, step_text = (
            self.drop_text(text_emb, step_text) if noisy else (text_emb, step_text)
        )
        if step_text is None:
            return self.trainer.token_generator(input_tokens, condition)
        return self.trainer.token_generator(input_tokens, condition, step_text)

    def loss_setup(self) -> LossSetup:
        return LossSetup(
            tokenizer=self.trainer.tokenizer_network,
            weights=self.trainer.training_config.loss_weights,
            downsample=self.trainer.downsample,
            has_end=self.trainer.token_generator.end_id is not None,
            mean=self._mean,
            std=self._std,
            skeleton=self._skeleton,
            weighter=self.trainer.weighter,
            fps=self.trainer.fps,
        )
