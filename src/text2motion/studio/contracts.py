from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from text2motion.motion.contracts import StreamedChunk


############################################################
#       SmplxFitResult
############################################################
@dataclass
class SmplxFitResult:
    vertices: np.ndarray
    faces: np.ndarray
    global_orient: np.ndarray
    body_pose: np.ndarray
    transl: np.ndarray
    betas: np.ndarray
    joint_err_cm: float


############################################################
#       ViewerHost
############################################################
@runtime_checkable
class ViewerHost(Protocol):
    scene: Any
    playback_fps: float
    run_animations: bool
    gui_controls: dict[str, Callable[[], None]]
    viewports: Any
    viewport_mode: Any
    shadows_enabled: Any
    _past_frametimes: np.ndarray

    def toggle_animation(self, run: bool) -> None: ...

    def reload_settings(self) -> None: ...

    def center_view_on_node(self, node: Any) -> None: ...


############################################################
#       StudioLaunchArguments
############################################################
class StudioLaunchArguments(Protocol):
    @property
    def config(self) -> object: ...

    @property
    def ckpt(self) -> object: ...

    @property
    def tokenizer_ckpt(self) -> object: ...

    @property
    def backbone(self) -> object: ...

    @property
    def fps(self) -> float: ...

    @property
    def steps(self) -> int: ...

    @property
    def seconds(self) -> float: ...

    @property
    def temperature(self) -> float: ...

    @property
    def top_p(self) -> float: ...

    @property
    def cfg_scale(self) -> float: ...


############################################################
#       MotionInferenceClientPort
############################################################
@runtime_checkable
class MotionInferenceClientPort(Protocol):
    hello: dict[str, Any]
    last_stats: dict[str, Any] | None
    last_live: dict[str, Any] | None

    def generate(
        self,
        prompt: str,
        steps: int,
        temperature: float,
        top_p: float,
        cfg_scale: float,
        should_cancel: Callable[[], bool] | None = None,
    ) -> Iterator[StreamedChunk]: ...

    def steer(self, prompt: str) -> None: ...

    def load(
        self, config: str, ckpt: str, tokenizer_ckpt: str, backbone: str
    ) -> dict[str, Any]: ...
