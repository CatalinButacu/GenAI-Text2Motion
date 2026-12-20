import csv

import numpy as np
from score51 import ROOT, read

ARMS = (
    "base_retrieved",
    "brief_retrieved",
    "base_neutral",
    "brief_neutral",
    "base_original",
    "brief_original",
)
PAIRS = ((1, 0), (1, 3), (0, 2), (5, 4), (5, 1), (3, 2))


def matrix(data, key, arm):
    split, model, family = key
    groups = ["replay", "fresh"] if split == "all" else [split]
    rows = [data[group, model, family, arm, i] for group in groups for i in range(64)]
    a = np.array(
        [
            [
                float(r[k])
                for k in ("value", "onset", "jerk", "slide", "jumps", "sign", "hit", "initial")
            ]
            for r in rows
        ]
    )
    assert np.isfinite(a).all() and (a[:, 5] == 1 - 2 * (np.arange(len(rows)) // 2 % 2)).all()
    a[:, 0] *= a[:, 5]
    return a


def indicators(a):
    x = a[:, 0]
    return np.column_stack([x > 0, x > 0.1, a[:, 1:5], x])


def stats(a):
    z = a[:, 0]
    return [
        len(a),
        int(a[:, 6].sum()),
        int((z > 0).sum()),
        int((z > 0.1).sum()),
        int(((z > 0.1) & (a[:, 5] > 0)).sum()),
        int(((z > 0.1) & (a[:, 5] < 0)).sum()),
        *a[:, 1:4].mean(0),
        int(a[:, 4].sum()),
        np.median(z),
    ]


def compare(a, b):
    assert np.array_equal(a[:, 5:], b[:, 5:])
    diff = indicators(a) - indicators(b)
    clusters = diff.reshape(-1, 8, diff.shape[1]).mean(1)
    n = len(clusters)
    idx = np.random.default_rng(2026).integers(n, size=(10000, n))
    lo, hi = np.quantile(clusters[idx].mean(1), [0.025, 0.975], axis=0)
    for i, metric in enumerate(
        ("sign_pp", "above_pp", "onset", "jerk", "slide", "jumps", "signed")
    ):
        scale = 100 if i < 2 else 1
        yield [
            metric,
            diff[:, i].mean() * scale,
            lo[i] * scale,
            hi[i] * scale,
            int((diff[:, i] > 0).sum()),
            int((diff[:, i] < 0).sum()),
        ]


def main():
    rows = read(ROOT / "T54-cases.csv")
    data = {(x["split"], x["model"], x["family"], x["branch"], int(x["case"])): x for x in rows}
    assert len(rows) == len(data) == 3072
    with (
        (ROOT / "T54-summary.csv").open("w", newline="") as s,
        (ROOT / "T54-contrasts.csv").open("w", newline="") as t,
    ):
        sw, tw = csv.writer(s), csv.writer(t)
        sw.writerow(
            "split model family arm n hits correct above_010 above_positive above_negative onset jerk slide jumps median".split()
        )
        tw.writerow("split model family arm reference metric delta lo hi higher lower".split())
        for split in ["replay", "fresh", "all"]:
            for model in ["mamba", "transformer"]:
                for family in ["hand", "walk"]:
                    key = (split, model, family)
                    arms = [matrix(data, key, k) for k in ARMS]
                    for name, a in zip(ARMS, arms, strict=True):
                        sw.writerow([*key, name, *stats(a)])
                    for i, j in PAIRS:
                        for result in compare(arms[i], arms[j]):
                            tw.writerow([*key, ARMS[i], ARMS[j], *result])


if __name__ == "__main__":
    main()
