import csv
from pathlib import Path

import numpy as np
import torch
from scripts.evaluation.recall_probe import forward_velocity, recover_skeleton

VIEW = Path("data/views/HumanML3D_120fps_to_20fps_stride")
ROOT = Path(__file__).parent


def candidates(clip):
    features = np.load(VIEW / "new_joint_vecs" / f"{clip}.npy")
    if len(features) < 64:
        return
    speed = np.linalg.norm(features[:, 1:3], axis=1) * 20
    joints = None
    for boundary in range(32, len(features) - 31, 4):
        before = speed[boundary - 20:boundary].mean()
        after = speed[boundary:boundary + 16].mean()
        if .24 < before < .55 or .12 < after < .60:
            continue
        if joints is None:
            joints = recover_skeleton(features)
        if np.min(joints[boundary - 20:boundary + 16, 0, 1]) < .72:
            continue
        velocity = forward_velocity(joints[boundary:boundary + 16], 20)
        if after >= .60 and velocity < .55:
            continue
        yield (int(before >= .55), int(after >= .60)), (clip, boundary, before, after, velocity)


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(2026)
    seen = set()
    with (ROOT / "windows.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow("split,clip,boundary,before,after,velocity,from_move,to_walk".split(","))
        for split, source, limit in (("train", "train_legal", 48), ("val", "val", 8)):
            ids = sorted({s.removeprefix("M") for s in (VIEW / f"{source}.txt").read_text().splitlines()} - seen)
            rng.shuffle(ids)
            groups = {k: [] for k in ((0, 1), (1, 0), (0, 0), (1, 1))}
            for clip in ids:
                options = dict(candidates(clip))
                for key in groups:
                    if len(groups[key]) < limit and key in options:
                        groups[key].append(options[key])
                        seen.add(clip)
                        break
                if all(len(group) == limit for group in groups.values()):
                    break
            print(split, {k: len(v) for k, v in groups.items()})
            for key, group in groups.items():
                for row in group:
                    writer.writerow([split, *row, *key])


if __name__ == "__main__":
    main()
