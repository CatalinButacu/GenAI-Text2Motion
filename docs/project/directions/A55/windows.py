import csv
import json
from pathlib import Path

import numpy as np
from actions import features, hits
from audit import TEXT, VIEW, labels
from avatars import recover_skeleton

ROOT = Path(__file__).parent
OUT = Path("runs/outputs/A55")
CAPS = (
    ("a person turns around in place", "someone makes a half turn on the spot"),
    ("someone walks straight ahead", "a person walks forward in a straight line"),
    ("the person remains motionless", "a person stands completely still"),
)


def main():
    train = set((VIEW / "train_legal.txt").read_text().splitlines())
    val = set((VIEW / "val_strict.txt").read_text().splitlines())
    assert not train.intersection(val)
    rng = np.random.default_rng(2026)
    with (ROOT.parent / "A52/candidates.csv").open() as f:
        choices = [
            r
            for r in csv.DictReader(f)
            if r["action"] == "turn" and 130 <= float(r["angle"]) <= 220
        ]
    rng.shuffle(choices)
    groups = [[], [], [], [], []]
    used = set()
    for r in choices:
        key = r["clip"]
        s = int(r["frame"])
        if len(groups[0]) == 64:
            break
        if key in train and key not in used:
            groups[0].append((key, s, CAPS[0][len(groups[0]) % 2]))
            used.add(key)
    for ids, isval in ((train, False), (val, True)):
        keys = sorted(k for k in ids - used if k and not k.startswith("M"))
        rng.shuffle(keys)
        for key in keys:
            if isval and len(groups[4]) == 32:
                break
            if not isval and [len(g) for g in groups[1:4]] == [64, 32, 96]:
                break
            lines = (TEXT / (key + ".txt")).read_text(encoding="utf8").splitlines()
            caps = [line.split("#")[0] for line in lines if line.endswith("#0.0#0.0")]
            if not caps:
                continue
            tags = {i for c in caps for i in labels(c)}
            if not isval and len(groups[3]) == 96 and not tags.intersection((0, 1)):
                continue
            x = np.load(VIEW / "new_joint_vecs" / (key + ".npy"))
            if len(x) < 80:
                continue
            if isval:
                groups[4].append((key, 0, caps[0]))
                continue
            f = features(recover_skeleton(x[:80]))
            for group, tag, count in ((1, 1, 64), (2, 0, 32)):
                if tag in tags and len(groups[group]) < count and hits(f)[tag] and f["angle"] < 10:
                    groups[group].append((key, 0, CAPS[group][len(groups[group]) % 2]))
                    break
            else:
                if len(groups[3]) < 96 and len(x) <= 120:
                    groups[3].append((key, 0, caps[0]))
    print([len(g) for g in groups])
    assert [len(g) for g in groups] == [64, 64, 32, 96, 32]
    rows = sum(groups, [])
    assert len({k for k, _, _ in rows}) == 288
    assert all(k in train - val for k, _, _ in rows[:256])
    assert all(k in val - train for k, _, _ in rows[256:])
    (OUT / "windows.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
