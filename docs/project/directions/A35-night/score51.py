import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
ARMS = ("original", "opposite", "other", "neutral", "omit")
FIELDS = ("value", "end", "internal", "jerk", "slide", "jumps", "onset")
HEADS = ("off", "hidden")


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def load():
    rows = read(ROOT / "T51-cases.csv")
    data = {(x["split"], x["model"], x["family"], x["branch"], int(x["case"])): x for x in rows}
    assert len(data) == len(rows) == 5120
    return data


def matrix(data, key, head):
    ref = [data[*key, "off_original", i] for i in range(64)]
    sign = np.array([int(x["sign"]) for x in ref])
    assert (sign == 1 - 2 * (np.arange(64) // 2 % 2)).all()
    hit = np.array([int(x["hit"]) for x in ref], bool)
    result = {}
    for arm in ARMS:
        rows = [data[*key, head + "_" + arm, i] for i in range(64)]
        assert all(
            x[k] == r[k] for x, r in zip(rows, ref, strict=True) for k in ("initial", "hit", "sign")
        )
        z = np.array([[float(r[k]) for k in FIELDS] for r in rows])
        assert np.isfinite(z).all()
        z[:, :2] *= sign[:, None]
        result[arm] = z
    result["retrieved"] = np.where(hit[:, None], result["original"], result["other"])
    return result, hit, sign


def interval(change):
    idx = np.random.default_rng(2026).integers(8, size=(10000, 8))
    return np.quantile(change.reshape(8, 8).mean(1)[idx].mean(1) * 100, [0.025, 0.975])


def scores(arms, hit, sign):
    for name, z in arms.items():
        correct = z[:, 0] > 0
        yield [
            name,
            int(hit.sum()),
            int(correct.sum()),
            int(correct[sign > 0].sum()),
            int(correct[sign < 0].sum()),
            int((z[:, 1] > 0).sum()),
            z[:, 0].mean(),
            *z[:, 2:5].mean(0),
            int(z[:, 5].sum()),
            z[:, 6].mean(),
        ]


def delta(a, b):
    return (a[:, 0] > 0).astype(int) - (b[:, 0] > 0).astype(int)


def contrasts(arms):
    for first, second in [
        ("retrieved", "neutral"),
        ("retrieved", "omit"),
        ("original", "neutral"),
        ("original", "opposite"),
        ("original", "retrieved"),
    ]:
        a, b = arms[first], arms[second]
        diff = delta(a, b)
        yield [
            first,
            second,
            int((diff > 0).sum()),
            int((diff < 0).sum()),
            diff.mean() * 100,
            *interval(diff),
            *(a - b)[:, 2:5].mean(0),
        ]


def diagnostic(arms, hit):
    a = arms["original"][:, 0]
    b = arms["opposite"][:, 0]
    ret = arms["retrieved"]
    neutral = arms["neutral"]
    change = delta(ret, neutral)
    return [
        int(((a > 0) & (b < 0)).sum()),
        int(((a < 0) & (b > 0)).sum()),
        int((a > b).sum()),
        int(change[hit].sum()),
        int(change[~hit].sum()),
    ]


def main():
    data = load()
    tables: dict[str, list[Sequence[object]]] = {
        "summary": [
            "split model family head arm hits correct positive negative late signed internal jerk slide jumps onset".split()
        ],
        "contrasts": [
            "split model family head arm reference gained lost delta_pp lo_pp hi_pp internal_delta jerk_delta slide_delta".split()
        ],
        "control": ["split model family head strict reversed ordered hit_net miss_net".split()],
        "interaction": ["split model family off_net hidden_net delta_pp lo_pp hi_pp".split()],
    }
    for split in ("replay", "fresh"):
        for model in ("mamba", "transformer"):
            for family in ("hand", "walk"):
                key = (split, model, family)
                effect = []
                for head in HEADS:
                    arms, hit, sign = matrix(data, key, head)
                    effect.append(delta(arms["retrieved"], arms["neutral"]))
                    tables["summary"].extend([*key, head, *r] for r in scores(arms, hit, sign))
                    tables["contrasts"].extend([*key, head, *r] for r in contrasts(arms))
                    tables["control"].append([*key, head, *diagnostic(arms, hit)])
                diff = effect[1] - effect[0]
                tables["interaction"].append(
                    [*key, effect[0].sum(), effect[1].sum(), 100 * diff.mean(), *interval(diff)]
                )
    for name, rows in tables.items():
        with (ROOT / f"T51-{name}.csv").open("w", newline="") as stream:
            csv.writer(stream).writerows(rows)


if __name__ == "__main__":
    main()
