from __future__ import annotations

from pathlib import Path

from text2motion.dataset.sources.base import RecordingSource

CLIP_PREFIX = "H"


############################################################
#       HummanSource
############################################################
class HummanSource(RecordingSource):
    name = "humman"

    def list_recordings(self, raw_dir: Path) -> list[Path]:
        return []

    def split_of(self, clip: str) -> str | None:
        return "train" if clip.removeprefix("M").startswith(CLIP_PREFIX) else None
