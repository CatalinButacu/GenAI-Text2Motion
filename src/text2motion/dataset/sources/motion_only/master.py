from __future__ import annotations

import csv
import os
import tarfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from text2motion.dataset.core.windows import CropError, cut_mirrored_window
from text2motion.dataset.sources.amass.reader import EXCLUDED_AMASS_FOLDERS, amass_capture_key
from text2motion.dataset.sources.amass.trim import head_trim_frames
from text2motion.motion.representation import JOINTS, swap_left_right

RAW_SUFFIX = "_stageii.npz"
MIN_SECONDS = 2.0
SOURCE_PREFIXES = (("GRAB", "G"),)
DEFAULT_PREFIX = "A"
PROVENANCE_FIELDS = ("name", "pose_file", "stored_fps", "clock_evidence", "frames")
MIRROR_PREFIX = "M"
PLACEHOLDER_CAPTION = "a person moves.##0.0#0.0\n"


def is_outside(member: str, used: frozenset[str]) -> bool:
    parts = Path(member).parts
    if not member.endswith(RAW_SUFFIX) or EXCLUDED_AMASS_FOLDERS.intersection(parts):
        return False
    return amass_capture_key(member) not in used


def unpack_outside(
    archive: Path, used: frozenset[str], raw_root: Path, needs_raw: Callable[[str], bool]
) -> list[str]:
    if not archive.is_file():
        raise FileNotFoundError(f"archive {archive} is missing")
    outside = []
    with tarfile.open(archive, "r|bz2") as bundle:
        for member in bundle:
            if member.isfile() and is_outside(member.name, used):
                outside.append(member.name)
                if needs_raw(member.name):
                    bundle.extract(member, raw_root, filter="data")
    return outside


def pose_source_path(member: str) -> str:
    return "./pose_data/" + member.removesuffix(".npz") + ".npy"


def clip_prefix(relative: str) -> str:
    top = Path(relative).parts[0]
    return next((prefix for folder, prefix in SOURCE_PREFIXES if folder == top), DEFAULT_PREFIX)


def motion_clip(pose_path: Path, relative: str, fps: int) -> np.ndarray | None:
    data = np.load(pose_path)[:, :JOINTS]
    trim = head_trim_frames(relative, fps)
    if data.shape[0] - trim < MIN_SECONDS * fps:
        return None
    try:
        return cut_mirrored_window(data, 0, data.shape[0] - trim, trim)
    except CropError:
        return None


def write_clips(
    clocked: Path, joints_dir: Path, fps: int, rates: dict[str, tuple[int, str]]
) -> list[tuple]:
    joints_dir.mkdir(parents=True, exist_ok=True)
    counters: dict[str, int] = {}
    rows = []
    for pose_path in sorted(clocked.rglob("*.npy")):
        relative = pose_path.relative_to(clocked).as_posix()
        clip = motion_clip(pose_path, relative, fps)
        if clip is None:
            continue
        prefix = clip_prefix(relative)
        counters[prefix] = counters.get(prefix, 0) + 1
        name = f"{prefix}{counters[prefix]:06d}"
        np.save(joints_dir / f"{name}.npy", clip.astype(np.float32))
        rate, evidence = rates[relative]
        rows.append((name, relative, rate, evidence, clip.shape[0]))
    return rows


def write_provenance(path: Path, rows: list[tuple]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(PROVENANCE_FIELDS)
        writer.writerows(rows)


def link_existing_poses(known_root: Path, out_root: Path, members: list[str]) -> list[str]:
    linked = []
    for member in members:
        relative = member.removesuffix(".npz") + ".npy"
        source, target = known_root / relative, out_root / relative
        if source.is_file() and not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, target)
            linked.append(member)
    return linked


def write_mirrors(joints_dir: Path, names: list[str]) -> int:
    written = 0
    for name in names:
        target = joints_dir / f"{MIRROR_PREFIX}{name}.npy"
        if not target.is_file():
            np.save(target, swap_left_right(np.load(joints_dir / f"{name}.npy")))
            written += 1
    return written


def write_placeholder_texts(texts_dir: Path, names: list[str]) -> int:
    texts_dir.mkdir(parents=True, exist_ok=True)
    clips = [clip for name in names for clip in (name, f"{MIRROR_PREFIX}{name}")]
    for clip in clips:
        (texts_dir / f"{clip}.txt").write_text(PLACEHOLDER_CAPTION, encoding="utf-8")
    return len(clips)
