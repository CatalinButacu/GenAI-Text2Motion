import json
from pathlib import Path

import numpy as np

from text2motion.dataset.sources.humanml3d.index_stage import drop_from_splits, record_dropped
from text2motion.dataset.sources.humanml3d.source import HumanML3DSource


def make_official(folder: Path) -> None:
    (folder / "new_joint_vecs").mkdir(parents=True)
    (folder / "index.csv").write_text(
        "source_path,start_frame,end_frame,new_name\n"
        "./pose_data/A/a.npy,0,10,000001.npy\n"
        "./pose_data/B/b.npy,0,10,000002.npy\n",
        encoding="utf-8",
    )
    (folder / "train.txt").write_text("000001\n", encoding="utf-8")
    (folder / "val.txt").write_text("000002\n", encoding="utf-8")
    (folder / "test.txt").write_text("", encoding="utf-8")
    rng = np.random.default_rng(2026)
    for name in ("000001", "M000001", "000002", "M000002"):
        np.save(
            folder / "new_joint_vecs" / f"{name}.npy", rng.normal(size=(8, 263)).astype(np.float32)
        )


def test_fill_writes_training_clips_and_their_mirror_only(tmp_path: Path) -> None:
    official = tmp_path / "official"
    make_official(official)
    out = tmp_path / "out"
    joints = out / "joints"
    joints.mkdir(parents=True)
    (out / "index_manifest.json").write_text(
        json.dumps({"missing_names": ["000001.npy", "000002.npy"]}), encoding="utf-8"
    )
    filled, dropped = HumanML3DSource(official).fill_missing(out, joints, fps=60)
    assert (filled, dropped) == (1, [])
    assert (joints / "000001.npy").is_file()
    assert (joints / "M000001.npy").is_file()
    assert not (joints / "000002.npy").exists()
    assert not (joints / "M000002.npy").exists()


def test_filled_clips_have_the_requested_frame_rate(tmp_path: Path) -> None:
    official = tmp_path / "official"
    make_official(official)
    out = tmp_path / "out"
    joints = out / "joints"
    joints.mkdir(parents=True)
    (out / "index_manifest.json").write_text(
        json.dumps({"missing_names": ["000001.npy"]}), encoding="utf-8"
    )
    HumanML3DSource(official).fill_missing(out, joints, fps=60)
    clip = np.load(joints / "000001.npy")
    assert clip.shape[0] == 8 * 3 - 2
    assert clip.shape[1:] == (22, 3)


def test_evaluation_splits_are_filled_when_asked(tmp_path: Path) -> None:
    official = tmp_path / "official"
    make_official(official)
    out = tmp_path / "out"
    joints = out / "joints"
    joints.mkdir(parents=True)
    (out / "index_manifest.json").write_text(
        json.dumps({"missing_names": ["000001.npy", "000002.npy"]}), encoding="utf-8"
    )
    filled, dropped = HumanML3DSource(official).fill_missing(
        out, joints, fps=60, splits=("train", "val", "test")
    )
    assert (filled, dropped) == (2, [])
    assert (joints / "000002.npy").is_file()


def test_a_one_frame_clip_is_dropped_from_the_splits_and_recorded(tmp_path: Path) -> None:
    official = tmp_path / "official"
    make_official(official)
    for name in ("000001", "M000001"):
        np.save(official / "new_joint_vecs" / f"{name}.npy", np.zeros((1, 263), np.float32))
    out = tmp_path / "out"
    joints = out / "joints"
    joints.mkdir(parents=True)
    (out / "index_manifest.json").write_text(
        json.dumps({"missing_names": ["000001.npy", "000002.npy"]}), encoding="utf-8"
    )
    (out / "train.txt").write_bytes(b"000001\r\nM000001\r\n000003\r\n")
    (out / "val.txt").write_bytes(b"000002\r\n")
    (out / "test.txt").write_bytes(b"")
    (out / "dropped_index_rows.csv").write_text("new_name,source_path,reason\n", encoding="utf-8")

    filled, dropped = HumanML3DSource(official).fill_missing(
        out, joints, fps=60, splits=("train", "val", "test")
    )
    drop_from_splits(out, dropped)
    record_dropped(out, dropped)

    assert (filled, dropped) == (1, ["000001"])
    assert not (joints / "000001.npy").exists()
    assert (out / "train.txt").read_bytes() == b"000003\r\n"
    assert (out / "val.txt").read_bytes() == b"000002\r\n"
    rows = (out / "dropped_index_rows.csv").read_text(encoding="utf-8").splitlines()
    assert [row.split(",")[0] for row in rows[1:]] == ["000001", "M000001"]
