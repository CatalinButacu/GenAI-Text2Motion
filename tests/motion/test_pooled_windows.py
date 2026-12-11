from pathlib import Path

import numpy as np
import pytest

from text2motion.dataset.contracts import MotionDataConfig
from text2motion.dataset.training.module import MotionDataModule
from text2motion.dataset.training.windows import MotionWindowDataset, PooledWindowDataset
from text2motion.motion.contracts import Split
from text2motion.motion.normalization import MEAN_FILE, STD_FILE
from text2motion.motion.storage import FEATURES_DIR

DIM = 263
WINDOW = 40
DATA = MotionDataConfig(mirror_augment=False, train_list="train_legal.txt")


def write_root(root: Path, legal: list[str], held_out: list[str]) -> Path:
    (root / FEATURES_DIR).mkdir(parents=True)
    np.save(root / MEAN_FILE, np.zeros(DIM, np.float32))
    np.save(root / STD_FILE, np.ones(DIM, np.float32))
    for index, name in enumerate(legal + held_out):
        frames = np.random.default_rng(index).standard_normal((60, DIM)).astype(np.float32)
        np.save(root / FEATURES_DIR / f"{name}.npy", frames)
    every = "".join(f"{name}\n" for name in legal + held_out)
    for name in ("train.txt", "val.txt"):
        (root / name).write_text(every, encoding="utf-8")
    (root / "train_legal.txt").write_text("".join(f"{n}\n" for n in legal), encoding="utf-8")
    return root


def module(tmp_path: Path, extras: int) -> MotionDataModule:
    primary = write_root(tmp_path / "hml", ["A", "B"], ["H"])
    extra = tuple(
        (write_root(tmp_path / f"extra{i}", [f"X{i}"], [f"Y{i}"]), tmp_path) for i in range(extras)
    )
    return MotionDataModule(primary, DATA, seed=2026, extra_train=extra)


def test_training_windows_pool_every_source_and_read_only_legal_clips(tmp_path: Path):
    pool = module(tmp_path, extras=2).window_dataset(Split.TRAIN, WINDOW)
    assert isinstance(pool, PooledWindowDataset)
    assert [part._ids for part in pool.parts] == [["A", "B"], ["X0"], ["X1"]]
    pool.set_epoch(3)
    assert all(part._epoch.value == 3 for part in pool.parts)


def test_validation_windows_never_pool_extra_sources(tmp_path: Path):
    windows = module(tmp_path, extras=1).window_dataset(Split.VALIDATION, WINDOW)
    assert isinstance(windows, MotionWindowDataset)


def test_the_amass_extension_reads_the_legal_list_not_the_full_train_list(tmp_path: Path):
    repository = module(tmp_path, extras=0)
    extension_root = write_root(tmp_path / "amass", ["L"], ["HELD"])
    primary = repository.window_dataset(Split.TRAIN, WINDOW)
    extension = repository.extension_window_dataset(extension_root, WINDOW, primary.scaler)
    assert extension._ids == ["L"]


def test_amass_mixing_with_extra_sources_is_refused(tmp_path: Path):
    repository = module(tmp_path, extras=1)
    with pytest.raises(ValueError, match="cannot be combined"):
        repository.mixed_window_batch_loader(WINDOW, 2, tmp_path / "amass", 0.5)


def test_a_pool_needs_two_parts_with_one_scaler(tmp_path: Path):
    root = write_root(tmp_path / "hml", ["A"], [])
    first = MotionWindowDataset(root, DATA, Split.TRAIN, WINDOW, seed=2026)
    with pytest.raises(ValueError, match="at least two"):
        PooledWindowDataset([first])
    other = MotionWindowDataset(root, DATA, Split.TRAIN, WINDOW, seed=2026)
    with pytest.raises(ValueError, match="share the primary scaler"):
        PooledWindowDataset([first, other])


def test_windows_are_served_from_memory_maps_and_normalized_on_read(tmp_path: Path):
    root = write_root(tmp_path / "hml", ["A", "B"], [])
    np.save(root / "Mean.npy", np.full(DIM, 0.5, np.float32))
    np.save(root / "Std.npy", np.full(DIM, 2.0, np.float32))
    windows = MotionWindowDataset(root, DATA, Split.TRAIN, WINDOW, seed=2026)
    assert all(isinstance(clip, np.memmap) for clip in windows._cache)
    windows.set_epoch(4)
    for index in range(len(windows)):
        start = int(windows.window_starts()[index])
        raw = np.load(root / FEATURES_DIR / f"{windows._ids[index]}.npy")
        expected = (raw[start : start + WINDOW] - 0.5) / 2.0
        np.testing.assert_allclose(windows[index].features.numpy(), expected, rtol=1e-6)
