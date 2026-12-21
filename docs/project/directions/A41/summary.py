import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

OUT = Path("runs/outputs/A41/complete")
ROOT = Path(__file__).parent


def groups_for(rows, keep):
    groups = defaultdict(list)
    for row in rows:
        if int(row["keep"]) == keep:
            groups[int(row["seed"]), int(row["walk"])].append(row)
    for group in groups.values():
        group.sort(key=lambda r: int(r["candidate"]))
        assert [int(r["candidate"]) for r in group] == list(range(4))
        assert sum(int(r["chosen"]) for r in group) == 1
        assert int(max(group, key=lambda r: float(r["rank"]))["chosen"]) == 1
    assert {s for s,a in groups if a} == {s for s,a in groups if not a}
    return groups


def summarize(groups, mode):
    passed = [set(), set()]
    used = []
    for (seed, walk), group in groups.items():
        choices = group if mode == "available" else group[:1] if mode == "first" else [r for r in group if int(r["chosen"])]
        if any(float(r["forward"]) > .5 if walk else float(r["speed"]) < .3 for r in choices):
            passed[walk].add(seed)
        if mode != "available":
            used.extend(choices)
    stats = {k:mean(float(r[k]) for r in used) if used else None for k in ("jerk","skate")}
    return dict(mode=mode, stand=len(passed[0]), walk=len(passed[1]), both=len(passed[0] & passed[1]), **stats)


def eligible(base, row, ms):
    return (row["mode"] == "chosen" and ms < 800 and row["both"] > base["both"]
            and row["walk"] > base["walk"] and row["stand"] >= base["stand"]
            and row["jerk"] <= base["jerk"] and row["skate"] <= base["skate"])


def audit(model, rows):
    for offset in range(0, 32, 2):
        history = None
        for keep in (16, 4):
            path = OUT / f"{model}-{keep}-{offset}"
            tokens = np.load(str(path)+"-tokens.npy")
            choices = np.load(str(path)+"-choice.npy")
            assert tokens.shape == (16, 80, 8)
            prefix = tokens[:, :40].reshape(2, 2, 4, 40, 8)
            assert (prefix == prefix[:1, :, :1]).all()
            if history is not None:
                np.testing.assert_array_equal(prefix, history)
            history = prefix
            start = offset * 16 + (16 if keep == 4 else 0)
            batch = rows[start:start+16]
            assert all(int(r["keep"]) == keep for r in batch)
            assert all(int(r["chosen"]) == (i%4 == choices[i//4]) for i,r in enumerate(batch))
            for i, row in enumerate(batch):
                assert int(row["walk"]) == i//8
                passed = float(row["forward"]) > .5 if i >= 8 else float(row["speed"]) < .3
                assert int(row["success"]) == int(passed)


def report(model, timing):
    with (OUT / f"{model}.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 512
    audit(model, rows)
    base = summarize(groups_for(rows, 16), "first")
    results = []
    for keep in (16, 4):
        groups = groups_for(rows, keep)
        assert len(groups) == 64
        times = timing[str(keep)]
        assert len(times) == 12 and min(times) > 0
        ms = float(np.percentile(times, 95))
        for mode in ("first", "chosen", "available"):
            row = summarize(groups, mode)
            results.append(dict(model=model, keep=keep, **row, p95_ms=ms if mode=="chosen" else None,
                                eligible=eligible(base, row, ms)))
    return results


def main():
    timing = json.loads((OUT / "probe-result.json").read_text())
    rows = [r for name in ("mamba", "transformer") for r in report(name, timing[name])]
    with (ROOT / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
