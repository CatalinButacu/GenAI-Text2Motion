# .\.venv\Scripts\python.exe docs/project/directions/A57/calibrate.py
import csv
import json
from pathlib import Path

import numpy as np
from actions import features, hits
from audit import TEXT, VIEW, labels
from scripts.evaluation.recall_probe import recover_skeleton

OUT = Path(__file__).with_name("calibration.csv")
SPLITS = (("train", "train_legal.txt"), ("val", "val_strict.txt"))


def clip_labels(clip):
    found = set()
    for line in (TEXT / (clip + ".txt")).read_text(encoding="utf8").splitlines():
        found.update(labels(line.split("#")[0]))
    return found


def scan(clip):
    x = np.load(VIEW / "new_joint_vecs" / (clip + ".npy"))
    if len(x) < 80:
        return None
    joints = recover_skeleton(x)
    best = None
    flags = [0, 0, 0]
    for start in range(0, len(x) - 79, 8):
        f = features(joints[start : start + 80])
        h = hits(f)
        flags = [flags[0] | h[3], flags[1] | h[1], flags[2] | h[0]]
        if best is None or f["angle"] > best["angle"]:
            best = f
    assert best is not None
    return dict(
        turn_hit=int(flags[0]),
        walk_hit=int(flags[1]),
        stand_hit=int(flags[2]),
        best_angle=round(best["angle"], 2),
        best_speed=round(best["speed"], 4),
    )


def rows():
    for split, name in SPLITS:
        ids = sorted({s.removeprefix("M") for s in (VIEW / name).read_text().splitlines() if s})
        for clip in ids:
            found = clip_labels(clip)
            if not found.intersection({0, 1, 3}):
                continue
            result = scan(clip)
            if result is None:
                continue
            yield dict(
                split=split,
                clip=clip,
                turn=int(3 in found),
                walk=int(1 in found),
                stand=int(0 in found),
                **result,
            )


def summary(table):
    out = {}
    for split, _ in SPLITS:
        part = [r for r in table if r["split"] == split]
        for label in ("turn", "walk", "stand"):
            group = [r for r in part if r[label]]
            out[f"{split}_{label}"] = dict(
                clips=len(group),
                turn_hit=sum(r["turn_hit"] for r in group),
                walk_hit=sum(r["walk_hit"] for r in group),
                stand_hit=sum(r["stand_hit"] for r in group),
                angle_ge_90=sum(r["best_angle"] >= 90 for r in group),
            )
    return out


def main():
    table = list(rows())
    with OUT.open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(table[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    print(json.dumps(summary(table), indent=1))


if __name__ == "__main__":
    main()
