import numpy as np
from analyze import OUT, ROOT, read, write
from contact import score
from scripts.evaluation.recall_probe import forward_velocity, recover_skeleton

from text2motion.evaluation.metrics import motion_quality_metrics

VIEW = ROOT.parents[3] / "data/views/HumanML3D_120fps_to_20fps_stride"


def main():
    refs = []
    for row in read(ROOT.parent / "A42/starts.csv"):
        k = int(row["cut"])
        x = np.load(VIEW / "new_joint_vecs" / (row["clip"] + ".npy"))
        joints = recover_skeleton(x[k - 32 : k + 80])
        refs.append(dict(clip=row["clip"], **score(joints)))
    assert len(refs) == 37
    for model in ("mamba", "transformer"):
        for arm in ("original", "constant", "planned"):
            for j in np.load(OUT / f"{model}-{arm}.npy").reshape(-1, 112, 22, 3):
                stats = score(j)
                assert abs(stats["forward"] - forward_velocity(j[48:], 20)) < 1e-5
                assert (
                    abs(stats["skate"] - motion_quality_metrics(j[32:], 20)["foot_skate_m_per_s"])
                    < 1e-5
                )
    write(ROOT / "reference.csv", refs)


if __name__ == "__main__":
    main()
