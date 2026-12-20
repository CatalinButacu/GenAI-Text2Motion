import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
FIELDS = ("value", "jerk", "onset", "internal", "j1", "j2", "j3", "slide", "jumps", "end")
ARMS = ("once", "mid", "generic", "motion", "zero")


def read_cases():
    with (ROOT / "T46-cases.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    data = {(r["model"], r["family"], r["branch"], int(r["case"])): r for r in rows}
    assert len(data) == len(rows) == 1280
    return data


def measure(data, key, arm):
    rows = [data[*key, arm, i] for i in range(64)]
    for i, r in enumerate(rows):
        ref = data[*key, "once", i]
        assert all(r[k] == ref[k] for k in ("initial", "hit", "sign"))
        assert int(r["sign"]) == 1 - 2 * (i // 2 % 2)
    a = np.array([[float(r[k]) for k in FIELDS] for r in rows])
    assert np.isfinite(a).all() and np.allclose(a[:, 3], a[:, 4:7].mean(1))
    sign = np.array([int(r["sign"]) for r in rows])
    for j in (0, -1):
        a[:, j] = a[:, j] * sign > 0
    return a


def compare(a, base):
    diff = a - base
    idx = np.random.default_rng(2026).integers(8, size=(10000, 8))
    low, high = np.quantile(diff.reshape(8, 8, -1).mean(1)[idx].mean(1), [0.025, 0.975], axis=0)
    return [
        int(a[:, 0].sum()),
        int(a[:, -1].sum()),
        int((diff[:, 0] > 0).sum()),
        int((diff[:, 0] < 0).sum()),
        100 * low[0],
        100 * high[0],
        *a[:, 1:8].mean(0),
        int(a[:, 8].sum()),
        low[5],
        high[5],
        int((diff[:, 5] > 0).sum()),
    ]


def main():
    data = read_cases()
    with (ROOT / "T46-summary.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            "model family arm reference correct late gains losses lo_pp hi_pp jerk onset internal j1 j2 j3 slide jumps j2_lo j2_hi j2_higher".split()
        )
        for model in ("mamba", "transformer"):
            for family in ("hand", "walk"):
                key = (model, family)
                for reference in ("once", "mid"):
                    base = measure(data, key, reference)
                    for arm in ARMS:
                        row = compare(measure(data, key, arm), base)
                        w.writerow([*key, arm, reference, *row])
                        if reference == "once":
                            print(
                                *key,
                                arm,
                                *np.round([row[i] for i in [0, 1, 10, 12, 13, 14, 15, 16]], 3),
                            )


if __name__ == "__main__":
    main()
