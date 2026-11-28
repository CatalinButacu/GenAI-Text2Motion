from __future__ import annotations

from pathlib import Path

from pydantic import Field

from text2motion.app.requests.base import (
    ServiceAddressRequest,
)
from text2motion.generation.contracts import (
    Backbone,
    StudioSamplingConfig,
)
from text2motion.motion.representation import FPS


############################################################
#       ModelServiceRequest
############################################################
class ModelServiceRequest(ServiceAddressRequest):
    ckpt: Path | None = Field(
        default=None, description="generator checkpoint; default from the config"
    )
    run_name: str | None = Field(
        default=None,
        description="twin run name; picks runs/checkpoints/generator/generator_<backbone>_<run_name>.pt",
    )
    tokenizer_ckpt: Path | None = Field(
        default=None,
        description="frozen tokenizer checkpoint; it must be the one the generator was trained on",
    )
    backbone: Backbone = Field(
        default=Backbone.TRANSFORMER,
        description="sequence mixer: mamba has a fixed-size state, transformer has a cache that grows",
    )


############################################################
#       ServeRequest
############################################################
class ServeRequest(ModelServiceRequest):
    idle_seconds: int | None = Field(
        default=None,
        description="the service stops after this many seconds without a request",
    )


############################################################
#       StudioRequest
############################################################
class StudioRequest(ModelServiceRequest):
    model_dir: Path | None = Field(
        default=None,
        description="SMPL-X model folder; without it the studio shows the skeleton only",
    )
    studio_config: Path = Field(
        default=Path("configs/studio.yml"),
        description="YAML file with display, fit and panel settings",
    )
    model: str | None = Field(
        default=None,
        description="key of a model in the model registry; it sets config, checkpoint and backbone",
    )
    steps: int = Field(
        default=0,
        description="token steps for each generation; one step is 4 frames; 0 uses the model maximum",
    )
    seconds: float = Field(
        default=0.0,
        description="motion length in seconds for each generation; above 0 it replaces --steps",
    )
    cfg_scale: float = Field(
        default=StudioSamplingConfig().cfg_scale,
        description="guidance scale; higher follows the text more closely and varies less",
    )
    temperature: float = Field(
        default=StudioSamplingConfig().temperature,
        description="sampling temperature; higher gives more varied motion",
    )
    top_p: float = Field(
        default=StudioSamplingConfig().top_p,
        description="nucleus threshold; lower removes unlikely tokens",
    )
    fps: int = Field(
        default=FPS,
        gt=0,
        description="frame rate of the motion data, before display upsampling; default data.fps",
    )
