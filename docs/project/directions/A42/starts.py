import csv
from pathlib import Path

import numpy as np
from scripts.evaluation.recall_probe import forward_velocity, recover_skeleton

from data import VIEW

ROOT = Path(__file__).parent


def find_start(clip):
    x = np.load(VIEW / "new_joint_vecs" / f"{clip}.npy")
    speed = np.linalg.norm(x[:, 1:3], axis=1)*20
    for cut in range(32, len(x)-79, 2):
        before = speed[cut-20:cut].mean()
        if before > .24 or speed[cut:cut+16].mean() < .60 or speed[cut+16:cut+80].mean() < .55:
            continue
        joints = recover_skeleton(x[cut-32:cut+80])
        if joints[12:48, 0, 1].min() < .72:
            continue
        onset = forward_velocity(joints[32:48], 20)
        later = forward_velocity(joints[48:], 20)
        if onset >= .55 and later > .50:
            return dict(clip=clip, cut=cut, before=before, onset=onset, later=later)
    return None


def main():
    ids = sorted({s for s in (VIEW / "val.txt").read_text().splitlines() if not s.startswith("M")})
    np.random.default_rng(2026).shuffle(ids)
    rows = [r for clip in ids if (r := find_start(clip)) is not None]
    print(len(ids), len(rows))
    with (ROOT / "starts.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
