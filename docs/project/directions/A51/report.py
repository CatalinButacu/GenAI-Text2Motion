import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

OUT = Path("runs/outputs/A51")
ROOT = Path(__file__).parent
KEYS = ("both", "walk", "stand", "jerk", "skate", "common", "contacts")


def array(rows, key):
    return np.array([r[key] for r in rows])


def summarize(data):
    rows = []
    seeds = {}
    for name, run in data.items():
        for phase, n in (("screen", 32), ("hold", 64)):
            matched = np.all(
                [array(group, "contacts") > 0 for group in run[phase].values()], axis=0
            )
            for k, draws in run[phase].items():
                ids = tuple(array(draws, "seed"))
                assert len(set(ids)) == len(ids) == n and seeds.setdefault(phase, ids) == ids
                assert all(
                    r["context"] == int(k) and r["both"] == r["walk"] * r["stand"] for r in draws
                )
                row: dict[str, object] = dict(model=name, phase=phase, context=k, n=n)
                for key in KEYS:
                    values = array(draws, key)
                    if key == "common":
                        values = values[matched].astype(float)
                        row["matched_n"] = len(values)
                    assert values.size and np.isfinite(values).all()
                    row[key] = (
                        int(values.sum()) if key in KEYS[:3] else round(float(values.mean()), 6)
                    )
                rows.append(row)
    assert not set(seeds["hold"]).intersection(seeds["screen"])
    return rows


def compare(name, run, indices):
    hold = run["hold"]
    k = str(run["choice"])
    assert set(hold) == {"0", "16", k}
    for ref in ("0", "16"):
        for metric in ("both", "jerk", "skate", "common"):
            mask = (
                np.all([array(group, "contacts") > 0 for group in hold.values()], axis=0)
                if metric == "common"
                else np.ones(64, dtype=bool)
            )
            d = array(hold[k], metric)[mask].astype(float) - array(hold[ref], metric)[mask].astype(
                float
            )
            draws = (
                indices
                if len(d) == 64
                else np.random.default_rng(2026).integers(len(d), size=(20000, len(d)))
            )
            lo, hi = np.quantile(d[draws].mean(axis=1), [0.025, 0.975])
            wins = int((d > 0).sum())
            losses = int((d < 0).sum())
            p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
            yield dict(
                model=name,
                context=k,
                reference=ref,
                metric=metric,
                n=len(d),
                delta=round(float(d.mean()), 6),
                low=round(float(lo), 6),
                high=round(float(hi), 6),
                mcnemar_exact_p=round(float(p), 6) if metric == "both" else "",
            )


def write_table(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare_models(data, indices):
    left = data["mamba"]["hold"]
    right = data["transformer"]["hold"]
    for k in sorted(left.keys() & right.keys(), key=int):
        for metric in ("both", "jerk", "skate"):
            d = array(left[k], metric) - array(right[k], metric)
            lo, hi = np.quantile(d[indices].mean(axis=1), [0.025, 0.975])
            wins = int((d > 0).sum())
            changed = int((d != 0).sum())
            p = binomtest(wins, changed).pvalue if changed else 1.0
            yield dict(
                context=k,
                metric=metric,
                mamba_minus_transformer=round(float(d.mean()), 6),
                low=round(float(lo), 6),
                high=round(float(hi), 6),
                mcnemar_exact_p=round(float(p), 6) if metric == "both" else "",
            )


def main():
    data = json.loads((OUT / "study-result.json").read_text())
    assert set(data) == {"mamba", "transformer"}
    write_table("scores.csv", summarize(data))
    write_table(
        "trials.csv",
        [
            dict(model=name, phase=phase, **r)
            for name, run in data.items()
            for phase in ("screen", "hold")
            for draws in run[phase].values()
            for r in draws
        ],
    )
    indices = np.random.default_rng(2026).integers(64, size=(20000, 64))
    write_table("models.csv", list(compare_models(data, indices)))
    write_table(
        "contrasts.csv", [r for name, run in data.items() for r in compare(name, run, indices)]
    )
    write_table(
        "fits.csv",
        [
            dict(model=name, context=run["choice"], body=body, error_cm=note.split()[-2])
            for name, run in data.items()
            for body, note in run["fits"].items()
        ],
    )


if __name__ == "__main__":
    main()
