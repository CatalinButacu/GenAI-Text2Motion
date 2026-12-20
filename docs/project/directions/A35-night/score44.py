import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
ARMS = ("retrieved", "neutral", "oracle", "opposite", "unrelated", "omit")


def load(task):
    with (ROOT / f"T{task}-cases.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    data = {(r["model"], r["family"], int(r["case"]), r["branch"]): r for r in rows}
    assert len(data) == len(rows) == 1536
    return data


def matrix(rows, model, family, branch):
    items = [rows[model, family, i, branch] for i in range(64)]
    fields = ("sign", "hit", "initial", "value", "slide", "onset", "internal", "jumps")
    a = np.array([[float(r[k]) for k in fields] for r in items])
    assert np.isfinite(a).all()
    return a


def summarize(first, second, model, family):
    base = {k: matrix(first, model, family, k) for k in ARMS}
    repeat = {k: matrix(second, model, family, k) for k in ARMS}
    assert np.allclose(base["omit"], repeat["omit"])
    rng = np.random.default_rng(2026)
    indices = rng.integers(8, size=(10000, 8))
    for label, group in [("once", base), ("four", repeat)]:
        sign, hit = group["retrieved"][:, :2].T
        assert np.allclose(
            group["retrieved"], np.where(hit[:, None] > 0, group["oracle"], group["unrelated"])
        )
        strict = ((sign * group["oracle"][:, 3] > 0) & (sign * group["opposite"][:, 3] < 0)).sum()
        for arm, a in group.items():
            ref = base[arm]
            assert np.allclose(a[:, :3], ref[:, :3])
            ok = sign * a[:, 3] > 0
            before = sign * ref[:, 3] > 0
            delta = ok.astype(int) - before.astype(int)
            lo, hi = np.quantile(delta.reshape(8, 8).mean(1)[indices].mean(1) * 100, [0.025, 0.975])
            yield [
                label,
                arm,
                ok.sum(),
                strict,
                (delta > 0).sum(),
                (delta < 0).sum(),
                lo,
                hi,
                a[:, 4].mean(),
                a[:, 5].mean(),
                a[:, 6].mean(),
                int(a[:, 7].sum()),
            ]


def main():
    first, second = load(43), load(44)
    with (ROOT / "T44-summary.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            "model family deliveries branch correct oracle_strict gained lost lo_pp hi_pp slide onset internal jumps".split()
        )
        for model in ("mamba", "transformer"):
            for family in ("hand", "walk"):
                for row in summarize(first, second, model, family):
                    w.writerow([model, family, *row])
                    if row[1] == "retrieved" or row[0] == "four" and row[1] == "neutral":
                        print(model, family, *row[:2], *np.round(row[2:], 4))


if __name__ == "__main__":
    main()
