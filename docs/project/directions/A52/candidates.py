import csv
import json
from pathlib import Path

import numpy as np
from actions import NAMES, features, hits
from audit import TEXT, VIEW, labels
from scripts.evaluation.recall_probe import recover_skeleton


def candidates():
    seen = {r[0] for r in json.loads(Path("runs/outputs/A50/windows.json").read_text())}
    val = {s.removeprefix("M") for s in (VIEW / "val_strict.txt").read_text().splitlines()}
    train = set((VIEW / "train_legal.txt").read_text().splitlines())
    assert not train.intersection(val)
    for clip in sorted(train - seen):
        if not clip or clip.startswith("M"):
            continue
        lines = (TEXT / (clip + ".txt")).read_text(encoding="utf8").splitlines()
        choices = [
            (i, j)
            for j, line in enumerate(lines)
            if line.endswith("#0.0#0.0")
            for i in labels(line.split("#")[0])
            if i in (3, 4)
        ]
        if not choices:
            continue
        x = np.load(VIEW / "new_joint_vecs" / (clip + ".npy"))
        if len(x) < 80:
            continue
        joints = recover_skeleton(x)
        for start in range(0, len(x) - 79, 8):
            f = features(joints[start : start + 80])
            matches = [(i, j) for i, j in choices if hits(f)[i]]
            if matches:
                i, j = matches[0]
                yield dict(
                    clip=clip,
                    action=NAMES[i],
                    caption_index=j,
                    frame=start,
                    frames=80,
                    angle=round(f["angle"], 2),
                    speed=round(f["speed"], 4),
                    raised=f["raised"],
                    reversals=f["reversals"],
                )
                break


if __name__ == "__main__":
    rows = list(candidates())
    assert len({r["clip"] for r in rows}) == len(rows)
    with Path(__file__).with_name("candidates.csv").open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
