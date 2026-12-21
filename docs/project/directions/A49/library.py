import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
VIEW = Path("data/views/HumanML3D_120fps_to_20fps_stride")
OUT = Path("runs/outputs/A49")
PARENTS = (0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def legal():
    ids = set((VIEW / "train_legal.txt").read_text().splitlines())
    exclude = {
        i.removeprefix("M") for path in VIEW.glob("val*.txt") for i in path.read_text().splitlines()
    }
    return sorted(i for i in ids - exclude if i and not i.startswith("M"))


def heading(x):
    across = x[..., 17, :] - x[..., 16, :]
    front = across[..., [2, 0]] * np.array([1.0, -1.0])
    length = np.linalg.norm(front, axis=-1, keepdims=True)
    if np.min(length) < 1e-6:
        raise ValueError("Degenerate shoulders")
    return front / length


def candidates(i):
    x = np.load(VIEW / "new_joints" / (i + ".npy"))
    if len(x) < 86:
        return []
    assert x.shape[1:] == (22, 3) and np.isfinite(x).all()
    v = np.diff(x[:, 0], axis=0)[:, [0, 2]] * 20
    f = heading(x)
    speed = np.linalg.norm(v, axis=1)
    forward = (v * f[1:]).sum(-1)
    found = {}
    for k in range(6, len(x) - 79, 4):
        t = slice(k + 15, k + 79)
        if x[k - 1 : k + 80, 0, 1].min() < 0.75 or x[k - 1 : k + 80, 0, 1].max() > 1.18:
            continue
        if speed[k - 1 : k + 79].max() > 2.4:
            continue
        before = speed[k - 6 : k - 1].mean()
        if 0.25 < before < 0.5:
            continue
        after = speed[t].mean()
        if after < 0.11:
            action = 0
        elif 0.65 <= forward[t].mean() <= 1.5 and forward[t].mean() > 0.87 * after:
            action = 1
        else:
            continue
        if (f[k : k + 80] @ f[k - 1]).min() < 0.72:
            continue
        feet = x[k : k + 80, (7, 8, 10, 11)]
        y = feet[:, :, 1]
        grounded = y[1:] < np.percentile(y.min(1), 5) + 0.05
        slip = np.linalg.norm(np.diff(feet, axis=0)[:, :, [0, 2]], axis=-1)[grounded].mean() * 20
        if not np.isfinite(slip):
            raise ValueError("No contacts")
        lead = (x[k + 16 : k + 80, 7] - x[k + 16 : k + 80, 8])[:, [0, 2]]
        offsets = (lead * f[k + 16 : k + 80]).sum(1)
        if action and np.count_nonzero(np.diff(np.sign(offsets[np.abs(offsets) > 0.1]))) < 2:
            continue
        key = int(before >= 0.5), action
        quality = abs(after - action) + slip * 2
        if key not in found or quality < found[key]["cost"]:
            found[key] = dict(
                clip=i,
                cut=k,
                move=key[0],
                walk=action,
                before=before,
                after=after,
                slip=slip,
                cost=quality,
            )
    return list(found.values())


def main():
    rows = [row for i in legal() for row in candidates(i)]
    selected = []
    for move in (0, 1):
        for walk in (0, 1):
            group = sorted(
                [r for r in rows if (r["move"], r["walk"]) == (move, walk)], key=lambda r: r["cost"]
            )
            print(move, walk, len(group), flush=True)
            selected.extend(group[:64])
    write(ROOT / "library.csv", selected)


if __name__ == "__main__":
    main()
