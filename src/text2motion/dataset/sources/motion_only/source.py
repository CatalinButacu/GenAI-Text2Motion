from __future__ import annotations

from pathlib import Path

from text2motion.dataset.sources.base import RecordingSource
from text2motion.dataset.sources.motion_only.master import (
    DEFAULT_PREFIX,
    MIRROR_PREFIX,
    SOURCE_PREFIXES,
)

CLIP_PREFIXES = frozenset((DEFAULT_PREFIX, *(prefix for _, prefix in SOURCE_PREFIXES)))


############################################################
#       MotionOnlySource
############################################################
class MotionOnlySource(RecordingSource):
    name = "motion_only"

    def list_recordings(self, raw_dir: Path) -> list[Path]:
        return []

    def split_of(self, clip: str) -> str | None:
        return "train" if clip.removeprefix(MIRROR_PREFIX)[:1] in CLIP_PREFIXES else None
