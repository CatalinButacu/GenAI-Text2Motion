import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
FIELDS = ("value", "internal", "jerk", "slide", "jumps")


def load():
    with (ROOT / "T48-input.csv").open() as stream:
        r = list(csv.DictReader(stream))
    data = {(x["split"], x["model"], x["family"], int(x["case"])): x for x in r}
    assert len(data) == len(r)
    return data


def arrays(data, split, model):
    rows = [data[split, model, f, i] for f in ("hand", "walk") for i in range(64)]
    codes = np.array([[int(t) for t in r["prefix"].split()] for r in rows])
    assert codes.shape == (128, 80) and codes.min() >= 0 and codes.max() < 1024
    a = np.array(
        [[[float(r[k + "_" + field]) for field in FIELDS] for k in ("once", "four")] for r in rows]
    )
    assert np.isfinite(a).all()
    a[:, :, 0] = a[:, :, 0] * np.array([int(r["sign"]) for r in rows])[:, None] > 0
    return codes, a


def kernel(x, y):
    group = np.arange(128) // 64
    return (x[:, None, :] == y[None, :, :]).mean(2) + (group[:, None] == group[None, :])


def predict(train, values, test):
    gain = values[:, 1, 0] - values[:, 0, 0]
    weights = np.linalg.solve(kernel(train, train) + np.eye(128), gain - gain.mean())
    return gain.mean() + kernel(test, train) @ weights


def policies(a, choose):
    once, four = a[:, 0], a[:, 1]
    delta = four - once
    yield "once", once
    yield "four", four
    yield "gate", once + choose[:, None] * delta
    yield "random", once + choose.mean() * delta
    yield "hindsight", once + (delta[:, 0:1] > 0) * delta


def main():
    data = load()
    with (ROOT / "T48-summary.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow("split model family policy gate_count correct internal jerk slide jumps".split())
        for model in ("mamba", "transformer"):
            train, v = arrays(data, "fit", model)
            for split in ("check", "fresh"):
                if (split, model, "hand", 0) not in data:
                    assert split == "fresh"
                    continue
                x, a = arrays(data, split, model)
                prediction = predict(train, v, x)
                for i, f in enumerate(("hand", "walk")):
                    ix = slice(i * 64, i * 64 + 64)
                    choose = prediction[ix] > 0
                    counts = []
                    rank = np.argsort(-prediction[ix], kind="stable")
                    half = np.zeros(64, dtype=bool)
                    half[rank[:32]] = True
                    options: list[tuple[str, np.ndarray]] = list(policies(a[ix], choose))
                    options.extend(
                        ("half_" + label, y)
                        for label, y in policies(a[ix], half)
                        if label in ("gate", "random")
                    )
                    for label, y in options:
                        w.writerow(
                            [
                                split,
                                model,
                                f,
                                label,
                                32 if label.startswith("half") else choose.sum(),
                                y[:, 0].sum(),
                                *y[:, 1:4].mean(0),
                                y[:, 4].sum(),
                            ]
                        )
                        counts.append(y[:, 0].sum())
                    print(split, model, f, choose.sum(), np.round(counts, 3))


if __name__ == "__main__":
    main()
