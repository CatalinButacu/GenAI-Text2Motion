from __future__ import annotations

import os
import tarfile
from pathlib import Path

import numpy as np

from text2motion.dataset.contracts import AMASS_LABEL_FPS
from text2motion.dataset.sources.amass.reader import resolve_pose_path

STORED_RATES = (120, 100, 60)
RATE_TOLERANCE = 0.03


def link_known_poses(known_root: Path, out_root: Path, source_paths: list[str]) -> list[str]:
    missing = []
    for source_path in source_paths:
        found = resolve_pose_path(source_path, known_root)
        if found is None:
            missing.append(source_path)
            continue
        target = out_root / found.relative_to(known_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file():
            os.link(found, target)
    return missing


def unpack_members(archive: Path, members: set[str], raw_root: Path) -> set[str]:
    if not archive.is_file():
        raise FileNotFoundError(f"archive {archive} is missing")
    found = {member for member in members if (raw_root / member).is_file()}
    if found == members:
        return found
    with tarfile.open(archive, "r|bz2") as bundle:
        for member in bundle:
            if member.name in members:
                bundle.extract(member, raw_root, filter="data")
                found.add(member.name)
    return found


def stored_rate(label_clock_frames: int, babel_seconds: float) -> int | None:
    if babel_seconds <= 0:
        return None
    label_seconds = label_clock_frames / AMASS_LABEL_FPS
    for rate in STORED_RATES:
        expected = babel_seconds * AMASS_LABEL_FPS / rate
        if abs(label_seconds - expected) <= RATE_TOLERANCE * expected:
            return rate
    return None


def true_clock_seconds(source_path: str, pose_root: Path, fps: int) -> float | None:
    found = resolve_pose_path(source_path, pose_root)
    if found is None:
        return None
    return len(np.load(found, mmap_mode="r")) / fps


def matches_babel(seconds: float | None, babel_seconds: float) -> bool:
    return seconds is not None and abs(seconds - babel_seconds) <= RATE_TOLERANCE * babel_seconds
