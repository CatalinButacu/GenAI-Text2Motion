import csv
from pathlib import Path

src = Path("runs/outputs/A43/measures.csv")
dst = Path("docs/project/directions/A43/summary.csv")


def gt(v, t):
    return v not in ("", None) and float(v) > t


def lt(v, t):
    return v not in ("", None) and float(v) < t


groups = {}
with src.open(newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        key = (r["model"], r["supplied"], r["mode"])
        bucket = groups.setdefault(key, {"walk": {}, "stand": {}})[r["action"]]
        assert r["clip"] not in bucket, (key, r["action"], r["clip"])
        bucket[r["clip"]] = r

fields = [
    "model", "supplied", "mode",
    "walk_forward_gt_050", "stand_speed_lt_030", "both_success",
    "walk_v0_gt_050", "walk_v1_gt_050", "walk_v2_gt_050",
    "walk_v3_gt_050", "walk_v4_gt_050",
]

out = []
for key in sorted(groups):
    model, supplied, mode = key
    walk = groups[key]["walk"]
    stand = groups[key]["stand"]
    ids = set(walk)
    assert len(ids) == 37 and ids == set(stand), key

    walk_ok = {c for c in ids if gt(walk[c]["forward"], 0.50)}
    stand_ok = {c for c in ids if lt(stand[c]["speed"], 0.30)}

    cells = []
    for b in range(5):
        col = f"v{b}"
        if all(walk[c][col] == "" for c in ids):
            cells.append("")
        else:
            cells.append(sum(gt(walk[c][col], 0.50) for c in ids))

    out.append([model, supplied, mode, len(walk_ok), len(stand_ok), len(walk_ok & stand_ok)] + cells)

assert len(out) == 8
with dst.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(fields)
    w.writerows(out)
