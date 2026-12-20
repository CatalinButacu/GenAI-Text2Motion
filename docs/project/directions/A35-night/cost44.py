import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent


def main():
    rows_by_task = [list(csv.DictReader((ROOT / f"T{t}-cases.csv").open())) for t in (43, 44)]
    out = []
    for k in ("mamba", "transformer"):
        for f in ("hand", "walk"):
            vals = []
            for rows in rows_by_task:
                a = sorted(
                    [
                        x
                        for x in rows
                        if x["model"] == k and x["family"] == f and x["branch"] == "retrieved"
                    ],
                    key=lambda x: int(x["case"]),
                )
                assert len(a) == 64
                v = np.array(
                    [
                        [
                            float(x[t])
                            for t in ["jerk", "internal", "onset", "slide", "value", "sign"]
                        ]
                        for x in a
                    ]
                )
                v[:, 4] *= v[:, 5]
                v[:, 5] = (v[:, 0] * 77 - 9 * v[:, 1]) / 68
                assert v[:, 5].min() >= 0
                vals.append(v)
            x, y = vals
            assert abs(x[:, 2] - y[:, 2]).max() < 1e-5
            z = y - x
            rng = np.random.default_rng(2026)
            idx = rng.integers(8, size=(10000, 8))
            lo, hi = np.quantile(z.reshape(8, 8, 6).mean(1)[idx].mean(1), [0.025, 0.975], axis=0)
            for j, name in enumerate(["jerk", "internal", "onset", "slide", "signed", "away"]):
                out.append(
                    [
                        k,
                        f,
                        name,
                        x[:, j].mean(),
                        y[:, j].mean(),
                        z[:, j].mean(),
                        lo[j],
                        hi[j],
                        int((z[:, j] > 0).sum()),
                    ]
                )
                if name in ["internal", "away"]:
                    print(k, f, name, np.round(out[-1][3:], 4))
    assert len(out) == 24

    with (ROOT / "T44-cost.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow("model family metric once four delta lo hi higher".split())
        w.writerows(out)


if __name__ == "__main__":
    main()
