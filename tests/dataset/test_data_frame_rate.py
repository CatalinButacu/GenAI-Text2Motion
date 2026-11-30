import json
from pathlib import Path

import pytest

from text2motion.dataset.contracts import MotionDataConfig
from text2motion.dataset.training.captions import annotation_frame_range
from text2motion.dataset.training.module import MotionDataModule
from text2motion.motion.contracts import TextAnnotation


def data_folder(root: Path, fps: int | None) -> Path:
    root.mkdir(parents=True)
    if fps is not None:
        manifest = {"recipe": {"fps": fps}, "written": 1, "complete": True}
        (root / "features_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_a_caption_segment_in_seconds_maps_to_frames_at_the_data_rate():
    annotation = TextAnnotation("a person waves", ["wave/VERB"], 1.0, 2.5)

    assert annotation_frame_range(annotation, 600, 20) == (20, 50)
    assert annotation_frame_range(annotation, 600, 60) == (60, 150)


def test_the_data_frame_rate_must_be_positive():
    with pytest.raises(ValueError, match="positive"):
        MotionDataConfig(fps=0)


def test_a_frame_rate_between_evaluator_multiples_is_allowed():
    assert MotionDataConfig(fps=30, max_motion_len=294, min_motion_len=60).fps == 30


def test_the_default_frame_rate_is_the_humanml3d_rate():
    assert MotionDataConfig().fps == 20


def test_a_folder_built_at_another_frame_rate_fails(tmp_path):
    root = data_folder(tmp_path / "hml60", 60)

    with pytest.raises(ValueError, match="built at 60 fps"):
        MotionDataModule(root, MotionDataConfig(fps=20), seed=2026)


def test_a_matching_folder_opens(tmp_path):
    root = data_folder(tmp_path / "hml60", 60)
    config = MotionDataConfig(fps=60, min_motion_len=120, max_motion_len=588)

    assert MotionDataModule(root, config, seed=2026).data.fps == 60


def test_a_folder_without_a_manifest_is_only_accepted_at_20_fps(tmp_path):
    root = data_folder(tmp_path / "official", None)

    assert MotionDataModule(root, MotionDataConfig(), seed=2026).data.fps == 20
    with pytest.raises(ValueError, match="features_manifest.json"):
        MotionDataModule(root, MotionDataConfig(fps=60), seed=2026)
