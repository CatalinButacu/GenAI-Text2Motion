import pytest

from text2motion.dataset.sources.amass.reader import amass_capture_key


@pytest.mark.parametrize(
    ("humanml3d", "babel"),
    [
        (
            "./pose_data/MPI_HDM05/dg/HDM_dg_03-11_03_120_poses.npy",
            "MPIHDM05/dg/HDM_dg_03-11_03_120_poses.npz",
        ),
        (
            "./pose_data/DFaust_67/50002/50002_jumping_jacks_poses.npy",
            "DFaust67/50002/50002_jumping_jacks_poses.npz",
        ),
        ("./pose_data/MPI_Limits/03099/lar1_poses.npy", "MPILimits/03099/lar1_poses.npz"),
        (
            "./pose_data/MPI_mosh/00008/simple_crawl_poses.npy",
            "MPImosh/00008/simple_crawl_poses.npz",
        ),
        (
            "./pose_data/SSM_synced/20160330_03333/punch_kick_sync_poses.npy",
            "SSMsynced/20160330_03333/punch_kick_sync_poses.npz",
        ),
        (
            "./pose_data/Transitions_mocap/mazen_c3d/jumpingjacks_jumpinplace_poses.npy",
            "Transitionsmocap/mazen_c3d/jumpingjacks_jumpinplace_poses.npz",
        ),
        (
            "./pose_data/BioMotionLab_NTroje/rub055/0020_lifting_heavy2_poses.npy",
            "BMLrub/BioMotionLab_NTroje/rub055/0020_lifting_heavy2_poses.npz",
        ),
        (
            "./pose_data/Eyes_Japan_Dataset/kudo/gesture_etc-21-clapping-kudo_poses.npy",
            "EyesJapanDataset/kudo/gesture_etc-21-clapping-kudo_poses.npz",
        ),
    ],
)
def test_a_babel_path_and_its_humanml3d_path_give_the_same_recording(humanml3d, babel):
    assert amass_capture_key(babel) == amass_capture_key(humanml3d)
