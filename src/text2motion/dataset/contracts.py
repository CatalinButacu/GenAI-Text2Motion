from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from text2motion.motion.contracts import EvalProtocol
from text2motion.motion.representation import (
    FPS,
    RepresentationTrack,
)

GRAVITY_M_PER_S2 = 9.81
SOURCE_NAMES = ("amass", "babel", "humanml3d", "humman", "motion_only")
SEED = 2026
AMASS_LABEL_FPS = 120
MOTIONX_FPS = 30
MOTIONX_POINTS = 144
MOTIONX_SUBSETS = ("animation", "haa500", "humman", "idea400", "kungfu", "music", "perform")
STEP0_AMASS_SUBSETS = frozenset({"GRAB", "BMLrub", "HUMAN4D"})
CLIP_NAME_SEPARATOR = "__"
UNSAFE_FILE_CHARACTERS = r'[<>:"/\\|?* ]'
MIN_UPRIGHT_SHARE = 0.5
MIN_CLIP_SECONDS = 2.0
HEAD_JOINT = 15
FOOT_JOINTS = (10, 11)
FEET = ((7, 10), (8, 11))
SEGMENTS = (
    (12, 15, 6.94),
    (0, 12, 43.46),
    (16, 18, 2.71),
    (17, 19, 2.71),
    (18, 20, 1.62),
    (19, 21, 1.62),
    (20, 20, 0.61),
    (21, 21, 0.61),
    (1, 4, 14.16),
    (2, 5, 14.16),
    (4, 7, 4.33),
    (5, 8, 4.33),
    (7, 10, 1.37),
    (8, 11, 1.37),
)
CONTACT_HEIGHT_M = (
    0.15,
    0.15,
    0.15,
    0.10,
    0.10,
    0.10,
    0.10,
    0.10,
    0.10,
    0.10,
    0.05,
    0.05,
    0.10,
    0.10,
    0.10,
    0.10,
    0.10,
    0.10,
    0.10,
    0.10,
    0.08,
    0.08,
)


def clip_name(*parts: str) -> str:
    return re.sub(UNSAFE_FILE_CHARACTERS, "_", CLIP_NAME_SEPARATOR.join(parts))


def subset_of(name: str, source: str) -> str:
    return name.split(CLIP_NAME_SEPARATOR)[0] if CLIP_NAME_SEPARATOR in name else source


############################################################
#       NewtonLimits
############################################################
@dataclass(frozen=True)
class NewtonLimits:
    hover_fraction_of_g: float = 0.5
    quasi_static_m_per_s2: float = 1.0
    support_margin_m: float = 0.10
    min_flight_seconds: float = 0.15
    min_unbalanced_seconds: float = 0.25
    reject_violation_share: float = 0.5


############################################################
#       QualityLimits
############################################################
@dataclass(frozen=True)
class QualityLimits:
    contact_height_m: float = 0.05
    skid_m_per_s: float = 0.5
    float_tolerance_m: float = 0.005
    yaw_percentile: float = 99.0
    trees: int = 100


############################################################
#       DatasetPaths
############################################################
@dataclass(frozen=True)
class DatasetPaths:
    repo: Path
    amass_raw: Path
    work: Path | None = None

    @property
    def hml3d_official(self) -> Path:
        return self.repo / "data" / "HumanML3D_official"

    @property
    def extra(self) -> Path:
        return self.repo / "data" / "extra_motion"

    @property
    def motionx(self) -> Path:
        return self.extra / "motionx_pp"

    @property
    def smplx_models(self) -> Path:
        return self.repo / "data" / "smplx_models"

    @property
    def notes(self) -> Path:
        return self.repo / "docs" / "notes"

    @property
    def clock_csv(self) -> Path:
        folder = self.work if self.work is not None else self.notes
        return folder / "amass_clock_check.csv"

    def hml3d_at(self, fps: int) -> Path:
        root = self.work if self.work is not None else self.repo / "data"
        return root / f"HumanML3D_{fps}fps"

    def joints(self, fps: int, source: str) -> Path:
        return self.extra / f"joints{fps}" / source

    def features(self, fps: int, source: str) -> Path:
        return self.extra / f"features{fps}" / source


############################################################
#       CaptionWeighting
############################################################
class CaptionWeighting(StrEnum):
    UNIFORM = "uniform"
    RARE_VERB = "rare_verb"


############################################################
#       ClipWeighting
############################################################
class ClipWeighting(StrEnum):
    UNIFORM = "uniform"
    MOTION_CLASS = "motion_class"
    UNIFORM_REPLACEMENT = "uniform_replacement"
    VERB = "verb"


def require_list_file(name: str) -> None:
    if not name.endswith(".txt") or "/" in name or "\\" in name:
        raise ValueError(
            f"data.train_list must be a .txt file name in the view folder, got {name!r}"
        )


LONG_WEIGHTINGS = ("real_transitions", "soft_seams", "uniform")


def check_long_windows(window: float, stride: float, fps: int, weighting: str) -> None:
    if window < 0 or (window > 0 and stride <= 0):
        raise ValueError(f"long windows need window >= 0 and stride > 0, got {window}, {stride}")
    if window > 0 and min(round(window * fps), round(stride * fps)) < 1:
        raise ValueError(f"long windows of {window} s every {stride} s are under one frame")
    if window > 0 and weighting not in LONG_WEIGHTINGS:
        raise ValueError(f"data.long_weighting {weighting!r} is not one of {LONG_WEIGHTINGS}")


############################################################
#       MotionDataConfig
############################################################
@dataclass(frozen=True)
class MotionDataConfig:
    track: RepresentationTrack = RepresentationTrack.HML3D_263
    sources: tuple[str, ...] = ("humanml3d",)
    mirror_augment: bool = True
    caption_weighting: CaptionWeighting = CaptionWeighting.UNIFORM
    clip_weighting: ClipWeighting = ClipWeighting.UNIFORM
    motion_classes: Path | None = None
    max_motion_len: int = 196
    min_motion_len: int = 40
    fps: int = FPS
    view_method: str = "stride"
    train_list: str = "train_allowed.txt"
    eval_protocol: EvalProtocol = EvalProtocol.OFFICIAL
    long_window_seconds: float = 0.0
    long_stride_seconds: float = 10.0
    long_view: Path = Path("data/views/BABELWhole_120fps_to_20fps_stride")
    long_labels: Path = Path("data/BABELWhole_120fps/labels.json")
    long_weighting: str = "uniform"

    @property
    def long_window_frames(self) -> int:
        return round(self.long_window_seconds * self.fps)

    @property
    def long_stride_frames(self) -> int:
        return round(self.long_stride_seconds * self.fps)

    def __post_init__(self) -> None:
        require_list_file(self.train_list)
        check_long_windows(
            self.long_window_seconds, self.long_stride_seconds, self.fps, self.long_weighting
        )
        if self.view_method not in VIEW_METHODS:
            raise ValueError(f"data.view_method {self.view_method!r} is not one of {VIEW_METHODS}")
        if self.fps <= 0:
            raise ValueError(f"data fps must be positive, got {self.fps}")
        if not 0 < self.min_motion_len <= self.max_motion_len:
            raise ValueError(
                f"motion lengths need 0 < min_motion_len <= max_motion_len, got "
                f"{self.min_motion_len} and {self.max_motion_len}"
            )
        if not self.sources:
            raise ValueError("the data config needs at least one motion source")
        for name in self.sources:
            if name not in SOURCE_NAMES:
                raise ValueError(
                    f"unknown motion source {name!r}; registered: {sorted(SOURCE_NAMES)}"
                )
        if self.clip_weighting is ClipWeighting.MOTION_CLASS and self.motion_classes is None:
            raise ValueError("motion_class clip weighting needs the motion_classes verb map")
        if (
            self.clip_weighting is ClipWeighting.VERB
            and self.caption_weighting is CaptionWeighting.RARE_VERB
        ):
            raise ValueError("verb clip weighting picks its own caption; use uniform captions")


FEATURES_MANIFEST = "features_manifest.json"
VIEW_METHODS = ("stride", "lowpass")
