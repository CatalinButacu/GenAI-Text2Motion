import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
KEYS = ("model", "policy", "family", "switch")
FIELDS = ("value", "slide", "onset", "jumps", "first", "end", "speed")


def load():
    with (ROOT / "T42-pairs.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1152
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in KEYS)
        case = int(row["case"])
        assert row["family"] == ("hand", "walk")[(case + int(row["switch"]) - 1) % 2]
        assert int(row["carry"]) == (case // 4 + int(row["switch"]) - 1) % 2
        group = groups.setdefault(key, {}).setdefault(case, {})
        assert row["branch"] not in group
        group[row["branch"]] = [float(row[k]) for k in FIELDS]
    assert len(groups) == 24
    return groups


def values(group):
    assert len(group) == 16
    data = np.asarray(
        [[group[i][b] for b in ("positive", "negative", "omit")] for i in sorted(group)]
    )
    assert np.isfinite(data).all()
    return data


def summarize(data):
    pos, neg, omit = data[:, :, 0].T
    signed = np.stack([pos, -neg], 1)
    control = np.stack([omit, -omit], 1)
    gained = ((signed > 0) & (control <= 0)).sum()
    lost = ((signed <= 0) & (control > 0)).sum()
    assert gained - lost == (signed > 0).sum() - (control > 0).sum()
    return [
        len(pos),
        ((pos > 0) & (neg < 0)).sum(),
        ((pos > omit) & (omit > neg)).sum(),
        (signed > 0).sum(),
        (control > 0).sum(),
        gained,
        lost,
        (pos - neg).mean(),
        data[:, :2, 1].mean(),
        data[:, :2, 2].mean(),
        data[:, :2, 3].sum(),
        data[:, 2, 1].mean(),
        data[:, 2, 2].mean(),
        ((data[:, 0, 4] > 0) & (data[:, 1, 4] < 0)).sum(),
        ((data[:, 0, 5] > 0) & (data[:, 1, 5] < 0)).sum(),
    ]


def main():
    groups = load()
    with (ROOT / "T42-summary.csv").open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow(
            [
                *KEYS,
                *"pairs strict straddle correct omitted_correct gained lost gap slide onset jumps omit_slide omit_onset early late".split(),
            ]
        )
        for key, group in sorted(groups.items()):
            w.writerow([*key, *summarize(values(group))])
        for model in ("mamba", "transformer"):
            for family in ("hand", "walk"):
                for policy in ("full", "short"):
                    key = (model, policy, family)
                    data = np.concatenate([values(groups[(*key, str(i))]) for i in range(1, 4)])
                    row = summarize(data)
                    w.writerow([*key, "all", *row])
                    print(*key, *np.round(row[:11], 4))


if __name__ == "__main__":
    main()
