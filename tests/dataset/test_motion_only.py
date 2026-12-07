import numpy as np

from text2motion.dataset.sources.amass.reader import amass_capture_key
from text2motion.dataset.sources.motion_only.clocks import (
    DATASET_EVIDENCE,
    LABEL_EVIDENCE,
    SUBJECT_EVIDENCE,
    read_clock_tables,
    stored_rate_of,
)
from text2motion.dataset.sources.motion_only.master import (
    clip_prefix,
    is_outside,
    link_existing_poses,
    motion_clip,
    write_mirrors,
    write_placeholder_texts,
)
from text2motion.dataset.sources.motion_only.source import MotionOnlySource
from text2motion.dataset.sources.registry import source_named
from text2motion.motion.representation import swap_left_right
from text2motion.motion.storage import parse_text_file

CLOCK_HEADER = (
    "source_path,dataset,label_fps,clips,corr_60,corr_100,corr_120,stored_fps,margin,status\n"
)


def clock_csv(tmp_path, rows: list[tuple[str, int, str]]):
    path = tmp_path / "clock.csv"
    lines = [f"{source},x,120,1,0,0,0,{rate},0.1,{status}\n" for source, rate, status in rows]
    path.write_text(CLOCK_HEADER + "".join(lines), encoding="utf-8")
    return path


def test_the_stored_rate_comes_from_the_subject_then_the_dataset_then_the_label(tmp_path):
    tables = read_clock_tables(
        clock_csv(
            tmp_path,
            [
                ("./pose_data/CMU/01/01_01_poses.npy", 120, "ok"),
                ("./pose_data/CMU/02/02_01_poses.npy", 60, "ok"),
                ("./pose_data/KIT/3/walk_poses.npy", 100, "ok"),
                ("./pose_data/KIT/4/run_poses.npy", 60, "no_match"),
            ],
        )
    )

    assert stored_rate_of("CMU/02/02_09_stageii.npz", tables, 120) == (60, SUBJECT_EVIDENCE)
    assert stored_rate_of("KIT/9/jump_stageii.npz", tables, 120) == (100, DATASET_EVIDENCE)
    assert stored_rate_of("CMU/77/77_01_stageii.npz", tables, 120) == (120, LABEL_EVIDENCE)
    assert stored_rate_of("SOMA/a/b_stageii.npz", tables, 120) == (120, LABEL_EVIDENCE)


def test_only_smplx_files_outside_humanml3d_and_outside_moyo_are_used():
    used = frozenset({amass_capture_key("./pose_data/KIT/3/walk_poses.npy")})

    assert not is_outside("KIT/3/walk_stageii.npz", used)
    assert is_outside("KIT/3/jump_stageii.npz", used)
    assert not is_outside("MOYO/x/pose_stageii.npz", used)
    assert not is_outside("KIT/3/shape.npz", used)


def test_grab_clips_get_their_own_prefix():
    assert clip_prefix("GRAB/s1/apple_eat_1_stageii.npy") == "G"
    assert clip_prefix("BMLrub/rub001/0001_walk_stageii.npy") == "A"


def test_a_clip_is_trimmed_flipped_and_dropped_when_shorter_than_two_seconds(tmp_path):
    pose = np.arange(600 * 22 * 3, dtype=np.float32).reshape(600, 22, 3)
    np.save(tmp_path / "a.npy", pose)
    np.save(tmp_path / "b.npy", pose[:200])

    clip = motion_clip(tmp_path / "a.npy", "HDM05/dg/a_stageii.npy", 120)

    assert clip is not None
    assert clip.shape == (600 - 360, 22, 3)
    np.testing.assert_array_equal(clip[0, :, 0], -pose[360, :, 0])
    assert motion_clip(tmp_path / "b.npy", "BMLrub/rub001/b_stageii.npy", 120) is None


def test_existing_poses_are_linked_and_not_copied(tmp_path):
    known, out = tmp_path / "known", tmp_path / "out"
    (known / "BMLrub" / "rub001").mkdir(parents=True)
    np.save(known / "BMLrub" / "rub001" / "a_stageii.npy", np.zeros((5, 22, 3)))

    linked = link_existing_poses(
        known, out, ["BMLrub/rub001/a_stageii.npz", "BMLrub/rub001/b_stageii.npz"]
    )

    assert linked == ["BMLrub/rub001/a_stageii.npz"]
    assert (out / "BMLrub" / "rub001" / "a_stageii.npy").stat().st_nlink == 2


def test_the_motion_only_source_is_registered_and_train_only():
    source = source_named("motion_only")()
    assert isinstance(source, MotionOnlySource)
    assert source.split_of("A000001") == "train"
    assert source.split_of("MG000004") == "train"
    assert source.split_of("000021") is None
    assert source.split_of("B000001") is None


def test_mirrors_are_written_once_with_the_left_right_swap(tmp_path):
    joints = np.random.default_rng(0).normal(size=(30, 22, 3)).astype(np.float32)
    np.save(tmp_path / "A000001.npy", joints)
    assert write_mirrors(tmp_path, ["A000001"]) == 1
    np.testing.assert_array_equal(np.load(tmp_path / "MA000001.npy"), swap_left_right(joints))
    assert write_mirrors(tmp_path, ["A000001"]) == 0


def test_placeholder_texts_cover_the_clip_and_its_mirror(tmp_path):
    assert write_placeholder_texts(tmp_path, ["A000001"]) == 2
    for clip in ("A000001", "MA000001"):
        annotations = parse_text_file(tmp_path / f"{clip}.txt")
        assert [annotation.caption for annotation in annotations] == ["a person moves."]
