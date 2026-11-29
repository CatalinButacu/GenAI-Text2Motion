from __future__ import annotations

from pathlib import Path

from text2motion.dataset.sources.babel.index import CLIP_PREFIX
from text2motion.dataset.sources.base import RecordingSource


############################################################
#       BabelSource
############################################################
class BabelSource(RecordingSource):
    name = "babel"

    def list_recordings(self, raw_dir: Path) -> list[Path]:
        return []

    def split_of(self, clip: str) -> str | None:
        return "train" if clip.removeprefix("M").startswith(CLIP_PREFIX) else None
