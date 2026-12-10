from __future__ import annotations

from multiprocessing import RawValue
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset

from text2motion.dataset.contracts import MotionDataConfig
from text2motion.dataset.long.builders import (
    LabeledRecording,
    real_sequence,
    window_recording,
    window_starts,
)
from text2motion.dataset.long.contracts import FrameWeighting
from text2motion.dataset.training.batching import TimedMotionClip, item_rng
from text2motion.dataset.training.captions import CaptionPicker
from text2motion.dataset.training.clip_index import ClipIndex, check_no_missing_files
from text2motion.dataset.training.sampling import (
    TrainWeighting,
    crop_to_max_frames,
    train_weighting,
)
from text2motion.motion.contracts import (
    MotionClip,
    Split,
    TextAnnotation,
)
from text2motion.motion.normalization import MotionScaler
from text2motion.motion.representation import DIM

__all__ = ("CaptionedMotionDataset", "LongWindowDataset", "check_no_missing_files")
TIMELINE_JOINER = ", then "


############################################################
#       CaptionedMotionDataset
############################################################
class CaptionedMotionDataset(Dataset):
    def __init__(
        self,
        root: Path,
        data: MotionDataConfig,
        split: Split | str = Split.TRAIN,
        texts_dir: Path | None = None,
        *,
        seed: int,
        scaler: MotionScaler | None = None,
    ) -> None:
        split = Split(split)
        self._max_len = data.max_motion_len
        self._train = split == Split.TRAIN
        self._seed = seed
        self._epoch = RawValue("q", 0)

        root = Path(root)
        self.scaler = scaler if scaler is not None else MotionScaler.load(root, dim=DIM)
        self._index = ClipIndex(root, data, split, texts_dir)
        self.dropped_clip_ids = self._index.dropped_clip_ids

        weighting = train_weighting(self._index, data) if self._train else TrainWeighting()
        self._clip_weights = weighting.clip_weights
        self._picker = CaptionPicker(
            data.min_motion_len, data.fps, weighting.verb_clip_counts, weighting.verb_group_sizes
        )

    @property
    def verb_clip_counts(self) -> dict[str, int] | None:
        return self._picker.verb_clip_counts

    @property
    def clip_weights(self) -> np.ndarray | None:
        return None if self._clip_weights is None else self._clip_weights.copy()

    @property
    def clip_ids(self) -> list[str]:
        return list(self._index.ids)

    def captions(self) -> list[str]:
        return sorted(
            {
                annotation.caption
                for annotations in self._index.annotations.values()
                for annotation in annotations
            }
        )

    def caption_weights(self, annotations: list[TextAnnotation]) -> np.ndarray:
        return self._picker.caption_weights(annotations)

    def set_epoch(self, epoch: int) -> None:
        self._epoch.value = int(epoch)

    def __len__(self) -> int:
        return len(self._index.ids)

    def __getitem__(self, idx: int) -> MotionClip:
        count = len(self._index.ids)
        if not -count <= idx < count:
            raise IndexError(f"index {idx} is out of range for {count} clips")
        idx = idx % count
        clip_id = self._index.ids[idx]
        feat = self._index.load_features(clip_id)

        rng = item_rng(self._seed, self._epoch.value, idx)
        annotations = self._index.annotations[clip_id]
        annotation, feat = self._picker.select_captioned_segment(annotations, feat, rng)
        cropped = crop_to_max_frames(feat, self._max_len, self._train, rng)
        feat = self.scaler.normalize(cropped)
        return MotionClip(
            features=torch.from_numpy(feat),
            frame_count=feat.shape[0],
            caption=annotation.caption,
            clip_id=clip_id,
        )


############################################################
#       CombinedCaptionedDataset
############################################################
class CombinedCaptionedDataset(ConcatDataset):
    def __init__(self, primary: CaptionedMotionDataset, *extras: CaptionedMotionDataset) -> None:
        parts = (primary, *extras)
        if any(part.clip_weights is not None for part in parts):
            raise ValueError("clip weighting is not defined for several training sources")
        super().__init__(parts)
        self.parts = parts
        self.scaler = primary.scaler

    @property
    def clip_weights(self) -> None:
        return None

    @property
    def clip_ids(self) -> list[str]:
        return [clip_id for part in self.parts for clip_id in part.clip_ids]

    def captions(self) -> list[str]:
        return sorted({caption for part in self.parts for caption in part.captions()})

    def set_epoch(self, epoch: int) -> None:
        for part in self.parts:
            part.set_epoch(epoch)


def timeline_caption(timeline: tuple[tuple[int, int, str], ...]) -> str:
    texts: list[str] = []
    for _, _, text in sorted(timeline):
        if not texts or texts[-1] != text:
            texts.append(text)
    return TIMELINE_JOINER.join(texts)


############################################################
#       LongWindowDataset
############################################################
class LongWindowDataset(Dataset):
    def __init__(
        self,
        recordings: tuple[LabeledRecording, ...],
        window: int,
        stride: int,
        scaler: MotionScaler,
        weighting: FrameWeighting,
        transition_frames: int = 10,
    ) -> None:
        if transition_frames < 0:
            raise ValueError(f"transition_frames must not be negative, got {transition_frames}")
        self.transition_frames = transition_frames
        self.recordings = recordings
        self.window = window
        self.scaler = scaler
        self.weighting = weighting
        self.starts = window_starts(recordings, window, stride)
        if not self.starts:
            raise ValueError(
                f"no labeled window of {window} frames fits in {len(recordings)} recordings"
            )

    @property
    def clip_weights(self) -> None:
        return None

    def captions(self) -> list[str]:
        return sorted({timeline_caption(self.cut(index).labels) for index in range(len(self))})

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError(f"epoch must not be negative, got {epoch}")

    def cut(self, idx: int) -> LabeledRecording:
        if not 0 <= idx < len(self.starts):
            raise IndexError(f"index {idx} is out of range for {len(self.starts)} windows")
        recording, start = self.starts[idx]
        return window_recording(self.recordings[recording], start, self.window)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> TimedMotionClip:
        piece = self.cut(idx)
        weights = self.weighting.weights(real_sequence(piece, self.transition_frames, "window"))
        features = self.scaler.normalize(piece.features)
        recording, start = self.starts[idx]
        clip = MotionClip(
            features=torch.from_numpy(features),
            frame_count=features.shape[0],
            caption=timeline_caption(piece.labels),
            clip_id=f"long{recording}@{start}",
        )
        return TimedMotionClip(clip, piece.labels, torch.from_numpy(weights))
