import csv
from pathlib import Path

import numpy as np
from score46 import compare

ROOT = Path(__file__).parent
ARMS = ("off", "retrieved", "generic", "other", "oracle", "opposite")
FIELDS = ("value", "jerk", "onset", "internal", "j1", "j2", "j3", "slide", "jumps", "end")


def load():
    with (ROOT / "T49-cases.csv").open() as stream:
        r = list(csv.DictReader(stream))
    data = {(x["model"], x["family"], x["branch"], int(x["case"])): x for x in r}
    assert len(data) == len(r) == 1536
    return data


def evaluate(data, key):
    arms = {}
    rows = [data[*key, "off", i] for i in range(64)]
    sign = np.array([int(x["sign"]) for x in rows])
    assert (sign == 1 - 2 * (np.arange(64) // 2 % 2)).all()
    hit = np.array([int(x["hit"]) for x in rows], bool)
    initial = np.array([float(x["initial"]) for x in rows]) * sign > 0
    for arm in ARMS:
        a = [data[*key, arm, i] for i in range(64)]
        assert all(
            x[k] == y[k] for x, y in zip(rows, a, strict=True) for k in ("sign", "initial", "hit")
        )
        z = np.array([[float(x[k]) for k in FIELDS] for x in a])
        assert np.isfinite(z).all() and np.allclose(z[:, 3], z[:, 4:7].mean(1))
        for j in (0, -1):
            z[:, j] = z[:, j] * sign > 0
        arms[arm] = z
    assert np.allclose(arms["oracle"], np.where(hit[:, None], arms["retrieved"], arms["other"]))
    arms["intervening"] = np.where(hit[:, None], arms["other"], arms["retrieved"])
    for arm, a in arms.items():
        row = compare(a, arms["off"])
        yield [
            *key,
            arm,
            int(hit.sum()),
            int(initial.sum()),
            int(a[hit, 0].sum()),
            int(a[~hit, 0].sum()),
            *row[:14],
        ]


def contrasts(data):
    with (ROOT / "T49-contrasts.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow("model family branch reference gained lost delta_pp lo_pp hi_pp".split())
        idx = np.random.default_rng(2026).integers(8, size=(10000, 8))
        for m in ("mamba", "transformer"):
            for f in ("hand", "walk"):
                scores = {}
                for arm in ARMS:
                    rows = [data[m, f, arm, i] for i in range(64)]
                    scores[arm] = np.array(
                        [int(float(x["value"]) * int(x["sign"]) > 0) for x in rows]
                    )
                for branch, ref in (
                    ("retrieved", "generic"),
                    ("retrieved", "other"),
                    ("oracle", "opposite"),
                ):
                    diff = scores[branch] - scores[ref]
                    bounds = np.quantile(
                        diff.reshape(8, 8).mean(1)[idx].mean(1) * 100, [0.025, 0.975]
                    )
                    w.writerow(
                        [
                            m,
                            f,
                            branch,
                            ref,
                            (diff > 0).sum(),
                            (diff < 0).sum(),
                            diff.mean() * 100,
                            *bounds,
                        ]
                    )


def main():
    data = load()
    contrasts(data)
    with (ROOT / "T49-summary.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            "model family arm hits initial hit_correct miss_correct correct late gains losses lo_pp hi_pp jerk onset internal j1 j2 j3 slide jumps".split()
        )
        for model in ("mamba", "transformer"):
            for family in ("hand", "walk"):
                w.writerows(evaluate(data, (model, family)))


if __name__ == "__main__":
    main()
