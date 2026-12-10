from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from text2motion.dataset.contracts import FEATURES_MANIFEST, MotionDataConfig
from text2motion.dataset.long.recordings import WholeLongSource
from text2motion.dataset.long.registry import WEIGHTINGS, make
from text2motion.dataset.training.batching import collate_motion_clips, collate_timed_clips
from text2motion.dataset.training.captioned import (
    CaptionedMotionDataset,
    CombinedCaptionedDataset,
    LongWindowDataset,
)
from text2motion.dataset.training.windows import (
    MixedWindowDataset,
    MotionWindowDataset,
    PooledWindowDataset,
)
from text2motion.motion.contracts import (
    Split,
)
from text2motion.motion.normalization import MotionScaler
from text2motion.motion.representation import DIM, FPS
from text2motion.motion.storage import (
    FEATURES_DIR,
    listed_clip_ids,
)

logger = logging.getLogger(__name__)


def check_data_frame_rate(root: Path, fps: int) -> None:
    manifest = root / FEATURES_MANIFEST
    if not manifest.is_file():
        if fps != FPS:
            raise ValueError(
                f"{root} has no {FEATURES_MANIFEST}, so its frame rate is unknown; only the "
                f"official {FPS} fps release may lack it, but data.fps is {fps}"
            )
        return
    built = int(json.loads(manifest.read_text(encoding="utf-8"))["recipe"]["fps"])
    if built != fps:
        raise ValueError(f"{root} was built at {built} fps, but data.fps is {fps}")


def long_window_dataset(data: MotionDataConfig, scaler: MotionScaler) -> LongWindowDataset:
    check_data_frame_rate(Path(data.long_view), data.fps)
    source = WholeLongSource(Path(data.long_view), Path(data.long_labels), data.fps)
    return LongWindowDataset(
        source.recordings(),
        data.long_window_frames,
        data.long_stride_frames,
        scaler,
        make(WEIGHTINGS, data.long_weighting),
    )


############################################################
#       MotionDataModule
############################################################
class MotionDataModule:
    def __init__(
        self,
        root: Path,
        data: MotionDataConfig | None = None,
        texts_dir: Path | None = None,
        *,
        seed: int,
        extra_train: tuple[tuple[Path, Path], ...] = (),
    ) -> None:
        if root is None:
            raise ValueError("motion repository root must be set (regenerated 263 output dir)")
        self.root = Path(root)
        self.data = data or MotionDataConfig()
        check_data_frame_rate(self.root, self.data.fps)
        self.texts_dir = Path(texts_dir) if texts_dir is not None else None
        self.seed = seed
        self.extra_train = extra_train
        for root, _ in extra_train:
            check_data_frame_rate(Path(root), self.data.fps)

    def load_scaler(self) -> MotionScaler:
        return MotionScaler.load(self.root, dim=DIM)

    def captioned_dataset(
        self, split: Split | str
    ) -> CaptionedMotionDataset | CombinedCaptionedDataset:
        primary = CaptionedMotionDataset(
            self.root, self.data, split=split, texts_dir=self.texts_dir, seed=self.seed
        )
        if Split(split) is not Split.TRAIN or not self.extra_train:
            return primary
        extras = [
            CaptionedMotionDataset(
                root, self.data, Split.TRAIN, texts, seed=self.seed, scaler=primary.scaler
            )
            for root, texts in self.extra_train
        ]
        return CombinedCaptionedDataset(primary, *extras)

    def window_dataset(
        self, split: Split | str, window: int
    ) -> MotionWindowDataset | PooledWindowDataset:
        primary = MotionWindowDataset(self.root, self.data, split, window, seed=self.seed)
        if Split(split) is not Split.TRAIN or not self.extra_train:
            return primary
        extras = [
            MotionWindowDataset(
                root, self.data, Split.TRAIN, window, seed=self.seed, scaler=primary.scaler
            )
            for root, _ in self.extra_train
        ]
        return PooledWindowDataset([primary, *extras])

    def extension_window_dataset(
        self, extension_root: Path, window: int, scaler: MotionScaler
    ) -> MotionWindowDataset:
        vec_dir = Path(extension_root) / FEATURES_DIR
        names = listed_clip_ids(Path(extension_root) / self.data.train_list)
        missing = [name for name in names if not (vec_dir / f"{name}.npy").is_file()]
        if not names or missing:
            raise FileNotFoundError(
                f"extension train list has {len(missing)} names without a feature file under {vec_dir}"
                f" (first: {missing[:3]}); the list is required so that no split leaks in"
            )
        return MotionWindowDataset(
            extension_root,
            self.data,
            Split.TRAIN,
            window,
            seed=self.seed,
            names=names,
            scaler=scaler,
        )

    def mixed_window_batch_loader(
        self,
        window: int,
        batch_size: int,
        extension_root: Path,
        share: float,
        num_workers: int = 0,
    ) -> DataLoader:
        if self.extra_train:
            raise ValueError("amass_share mixing and extra data.sources cannot be combined")
        primary = MotionWindowDataset(self.root, self.data, Split.TRAIN, window, seed=self.seed)
        extension = self.extension_window_dataset(extension_root, window, primary.scaler)
        return DataLoader(
            MixedWindowDataset(primary, extension, share, seed=self.seed),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=collate_motion_clips,
            drop_last=True,
            pin_memory=True,
            persistent_workers=num_workers > 0,
            prefetch_factor=2 if num_workers > 0 else None,
        )

    def long_window_batch_loader(
        self, batch_size: int, shuffle: bool, num_workers: int
    ) -> DataLoader:
        if self.extra_train:
            raise ValueError("long windows and extra data.sources cannot be combined")
        return DataLoader(
            long_window_dataset(self.data, self.load_scaler()),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=collate_timed_clips,
            drop_last=True,
            pin_memory=True,
            persistent_workers=num_workers > 0,
            prefetch_factor=2 if num_workers > 0 else None,
        )

    def captioned_batch_loader(
        self,
        split: Split | str,
        batch_size: int,
        shuffle: bool | None = None,
        num_workers: int = 0,
    ) -> DataLoader:
        split = Split(split)
        if split is Split.TRAIN and self.data.long_window_seconds > 0:
            return self.long_window_batch_loader(batch_size, shuffle is not False, num_workers)
        dataset = self.captioned_dataset(split)
        shuffled = (split == Split.TRAIN) if shuffle is None else shuffle
        weights = dataset.clip_weights if shuffled else None
        sampler = None if weights is None else self.weighted_sampler(weights)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffled and sampler is None,
            sampler=sampler,
            num_workers=num_workers,
            collate_fn=collate_motion_clips,
            drop_last=(split == Split.TRAIN),
            pin_memory=True,
            persistent_workers=num_workers > 0,
            prefetch_factor=2 if num_workers > 0 else None,
        )

    def weighted_sampler(self, weights: np.ndarray) -> WeightedRandomSampler:
        return WeightedRandomSampler(
            weights.tolist(),
            num_samples=len(weights),
            replacement=True,
            generator=torch.Generator().manual_seed(self.seed),
        )

    def window_batch_loader(
        self,
        split: Split | str,
        window: int,
        batch_size: int,
        num_workers: int = 0,
    ) -> DataLoader:
        split = Split(split)
        return DataLoader(
            self.window_dataset(split, window),
            batch_size=batch_size,
            shuffle=(split == Split.TRAIN),
            num_workers=num_workers,
            collate_fn=collate_motion_clips,
            drop_last=(split == Split.TRAIN),
            pin_memory=True,
            persistent_workers=num_workers > 0,
            prefetch_factor=2 if num_workers > 0 else None,
        )
