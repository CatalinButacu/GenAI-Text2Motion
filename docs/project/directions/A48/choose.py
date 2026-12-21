from pathlib import Path

import numpy as np
from windows import VIEW, read, write

ROOT = Path(__file__).parent


def main():
    seen = {
        r["clip"]
        for r in read(ROOT.parent / "A39/windows.csv")
        + read(ROOT.parent / "A42/starts.csv")
        + read(ROOT.parent / "A45/validation.csv")
        + read(ROOT.parent / "A47/fresh.csv")
    }
    for path in VIEW.glob("val*.txt"):
        ids_in_file = path.read_text().splitlines()
        seen.update(i.removeprefix("M") for i in ids_in_file[:128])
        seen.update([i for i in ids_in_file if not i.startswith("M")][:128])
    ids = sorted(set((VIEW / "val.txt").read_text().splitlines()) - seen)
    np.random.default_rng(2026).shuffle(ids)
    val = [[], []]
    for clip in ids:
        if clip.startswith("M"):
            continue
        x = np.load(VIEW / "new_joint_vecs" / (clip + ".npy"))
        for k in range(32, len(x) - 31, 4):
            speed = np.linalg.norm(x[k - 20 : k, 1:3], axis=1).mean() * 20
            if 0.24 < speed < 0.55 or x[k - 20 : k, 3].min() < 0.72:
                continue
            move = int(speed >= 0.55)
            if len(val[move]) < 16:
                val[move].append(dict(clip=clip, boundary=k, from_move=move, before=speed))
                break
        if all(len(g) == 16 for g in val):
            break
    assert all(len(g) == 16 for g in val)
    write(ROOT / "fresh.csv", val[0] + val[1])


if __name__ == "__main__":
    main()
