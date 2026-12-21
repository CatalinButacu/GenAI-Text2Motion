import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

ROOT = Path(__file__).parent
VIEW = Path("data/views/HumanML3D_120fps_to_20fps_stride")


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with path.open("w", newline="") as file:
        out = csv.DictWriter(file, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def crop(row):
    x = np.load(VIEW/"new_joint_vecs"/(row["clip"]+".npy"))
    k = int(row["boundary"])
    return x[k-32:k+32]


def descriptor(x):
    return np.r_[x[28:31, 1:3].mean(0)*20, x[30, 4:67]/np.sqrt(21)*3]


def pairs(rows):
    selected = []
    for move in ("0","1"):
        groups = [[r for r in rows if r["from_move"]==move and r["to_walk"]==label] for label in ("0","1")]
        assert [len(g) for g in groups] == [48,48]
        a_features,b_features = [np.stack([descriptor(crop(r)) for r in g]) for g in groups]
        cost = cdist(a_features,b_features)
        a,b = linear_sum_assignment(cost)
        for i in np.argsort(cost[a,b])[:32]:
            left, right = groups[0][a[i]], groups[1][b[i]]
            for r in (left,right):
                x = crop(r)
                speed = np.linalg.norm(x[:,1:3], axis=1)*20
                assert np.isclose(speed[12:32].mean(),float(r["before"]))
                assert np.isclose(speed[32:48].mean(),float(r["after"]))
                assert speed[32:48].mean()>=.60 if r["to_walk"]=="1" else speed[32:48].mean()<=.12
                selected.append(dict(r, distance=float(cost[a[i],b[i]])))
    return selected


def main():
    prior = read(ROOT.parent/"A39/windows.csv")
    train = pairs([r for r in prior if r["split"]=="train"])
    legal = set((VIEW/"train_legal.txt").read_text().splitlines())
    assert len({r["clip"] for r in train})==128 and all(r["clip"] in legal for r in train)
    seen = {r["clip"] for r in prior+read(ROOT.parent/"A42/starts.csv")}
    for path in VIEW.glob("val*.txt"):
        ids_in_file = path.read_text().splitlines()
        seen.update(i.removeprefix("M") for i in ids_in_file[:128])
        seen.update([i for i in ids_in_file if not i.startswith("M")][:128])
    ids = sorted(set((VIEW/"val.txt").read_text().splitlines())-seen)
    np.random.default_rng(2026).shuffle(ids)
    val = [[],[]]
    for clip in ids:
        if clip.startswith("M"):
            continue
        x = np.load(VIEW/"new_joint_vecs"/(clip+".npy"))
        for k in range(32,len(x)-31,4):
            speed = np.linalg.norm(x[k-20:k,1:3],axis=1).mean()*20
            if .24 < speed < .55 or x[k-20:k,3].min()<.72:
                continue
            move=int(speed>=.55)
            if len(val[move])<16:
                val[move].append(dict(clip=clip,boundary=k,from_move=move,before=speed))
                break
        if all(len(g)==16 for g in val):
            break
    assert all(len(g)==16 for g in val)
    write(ROOT/"training.csv",train)
    write(ROOT/"validation.csv",val[0]+val[1])
    print(len(train),len(val[0]+val[1]),np.median([r["distance"] for r in train]))


if __name__=="__main__":
    main()
