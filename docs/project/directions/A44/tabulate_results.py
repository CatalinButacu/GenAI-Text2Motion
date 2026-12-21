import csv
import statistics
from collections import defaultdict
from pathlib import Path

SRC = Path("runs/outputs/A44/measures.csv")
DST = Path("docs/project/directions/A44/summary.csv")
FIELDS = ["model", "block", "arm", "actual_walk", "walk", "stand", "both", "walk_under_stand", "median_forward"]

groups = defaultdict(lambda: {"walk": {}, "stand": {}})

with SRC.open(newline="") as f:
    for r in csv.DictReader(f):
        key = (r["model"], int(r["block"]), r["arm"])
        assert r["clip"] not in groups[key][r["action"]]
        groups[key][r["action"]][r["clip"]] = {
            "forward": float(r["forward"]),
            "speed": float(r["speed"]),
            "actual": float(r["actual"]),
        }

assert len(groups) == 28

with DST.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()
    for key in sorted(groups):
        walk = groups[key]["walk"]
        stand = groups[key]["stand"]
        assert len(walk) == 37, key
        assert len(stand) == 37, key
        assert set(walk) == set(stand), key
        ids = sorted(walk)
        wp = {c: walk[c]["forward"] > 0.5 for c in ids}
        sp = {c: stand[c]["speed"] < 0.3 for c in ids}
        writer.writerow({
            "model": key[0],
            "block": key[1],
            "arm": key[2],
            "actual_walk": sum(walk[c]["actual"] > 0.5 for c in ids),
            "walk": sum(wp.values()),
            "stand": sum(sp.values()),
            "both": sum(wp[c] and sp[c] for c in ids),
            "walk_under_stand": sum(stand[c]["forward"] > 0.5 for c in ids),
            "median_forward": statistics.median(walk[c]["forward"] for c in ids),
        })
