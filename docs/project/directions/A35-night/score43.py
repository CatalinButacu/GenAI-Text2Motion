import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
ARMS = ("retrieved", "neutral", "oracle", "opposite", "unrelated", "omit")
VALUES = ("sign", "hit", "initial", "value", "slide", "onset", "jumps")


def load():
    groups = {}
    with (ROOT / "T43-cases.csv").open() as stream:
        for r in csv.DictReader(stream):
            case = int(r["case"])
            assert int(r["sign"]) == 1 - 2 * (case // 2 % 2)
            cell = groups.setdefault((r["model"], r["family"]), {}).setdefault(case, {})
            assert r["branch"] not in cell
            cell[r["branch"]] = [float(r[k]) for k in VALUES]
    assert len(groups) == 4
    return groups


def summarize(cases):
    assert set(cases) == set(range(64))
    data = np.array([[cases[i][arm] for i in range(64)] for arm in ARMS])
    assert np.isfinite(data).all()
    assert (data[:, :, :3] == data[0, :, :3]).all()
    assert np.allclose(data[0], np.where(data[0, :, 1:2] > 0, data[2], data[4]), atol=1e-6)
    sign, hit, initial = data[0, :, :3].T
    correct = data[:, :, 3] * sign > 0
    before = sign * initial > 0
    rng = np.random.default_rng(2026)
    samples = rng.integers(8, size=(10000, 8))
    for arm, a, ok in zip(ARMS, data, correct, strict=True):
        diff = correct[0].astype(int) - ok.astype(int)
        lo, hi = np.quantile(diff.reshape(8, 8).mean(1)[samples].mean(1) * 100, [0.025, 0.975])
        yield [
            arm,
            int(hit.sum()),
            before.sum(),
            ok.sum(),
            (ok & before).sum(),
            (ok & ~before).sum(),
            (correct[0] & ~ok).sum(),
            (~correct[0] & ok).sum(),
            lo,
            hi,
            (sign * a[:, 3]).mean(),
            a[:, 4].mean(),
            a[:, 5].mean(),
            int(a[:, 6].sum()),
        ]


def main():
    with (ROOT / "T43-summary.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            "model family branch hits initial_correct correct retained recovered gained lost lo_pp hi_pp aligned slide onset jumps".split()
        )
        for key, cases in sorted(load().items()):
            for row in summarize(cases):
                w.writerow([*key, *row])
                print(*key, row[0], *np.round(row[1:], 3))


if __name__ == "__main__":
    main()
