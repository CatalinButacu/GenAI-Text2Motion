from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from text2motion.generation.decoder import StreamingMotionDecoder
from text2motion.generation.pipeline import TextToMotionGenerator
from text2motion.motion.representation import FPS


############################################################
#       LoadedInferencePipeline
############################################################
@dataclass(frozen=True)
class LoadedInferencePipeline:
    generator: TextToMotionGenerator
    decoder: StreamingMotionDecoder
    backbone: str
    checkpoint: str
    downsample: int
    trained_steps: int
    max_steps: int
    device: str
    identity: dict[str, str]
    anchor_every: int = 0
    anchor_context: int = 16
    drawn_codes: int | None = None
    fps: int = FPS

    def hello(self) -> dict:
        return {
            "type": "hello",
            "identity": self.identity,
            "ckpt": self.checkpoint,
            "backbone": self.backbone,
            "downsample": self.downsample,
            "trained_steps": self.trained_steps,
            "max_steps": self.max_steps,
            "device": self.device,
            "model": self.model_facts(),
        }

    def model_facts(self) -> dict:
        tokens = self.generator.token_generator
        cfg = tokens.cfg
        mamba = self.backbone.lower() == "mamba"
        return {
            "parameters": sum(p.numel() for p in tokens.parameters()),
            "layers": cfg.mamba_n_layers if mamba else cfg.n_layers,
            "d_model": cfg.d_model,
            "position": str(cfg.position.value),
            "codebooks": cfg.num_codebooks,
            "codebook_size": cfg.codebook_size,
            "anchor_every": self.anchor_every,
            "anchor_context": self.anchor_context,
            "drawn_codes": self.drawn_codes,
            "fps": self.fps,
        }


type InferencePipelineLoader = Callable[[dict], LoadedInferencePipeline]
