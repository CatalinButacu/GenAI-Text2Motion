import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).parent
OUT = Path("runs/outputs/A56")
VERSIONS = ("A34", "A55", "A56")
ACTIONS = ("turn", "walk", "stand")


def write(name, rows):
    with (ROOT / name).open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def validation():
    with (ROOT.parent / "A55/validation.csv").open() as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        row["version"] = "A34" if row["version"] == "parent" else "A55"
    for name, r in json.loads((OUT / "adapt-result.json").read_text()).items():
        assert r["clips"] == 670
        rows.append(
            dict(
                model=name,
                version="A56",
                fid=r["fid"],
                top1=r["r_top1"],
                skate=r["quality_20fps_foot_skate_m_per_s"],
                gate=r["gate"],
                val_ce=r["val_ce"],
                sha256=r["sha256"],
            )
        )
    write("validation.csv", rows)


def summary(rows):
    scores = []
    comparisons = []
    seeds = sorted({r["seed"] for r in rows})
    assert len(seeds) == 64 and len(rows) == 2304
    indices = np.random.default_rng(2026).integers(64, size=(20000, 64))
    for name in ("mamba", "transformer"):
        for neg in (0, 1):
            values = {}
            for version in VERSIONS:
                group = [
                    r
                    for r in rows
                    if (r["model"], r["negative"], r["version"]) == (name, neg, version)
                ]
                v = {}
                for a in ACTIONS:
                    action = sorted([r for r in group if r["action"] == a], key=lambda r: r["seed"])
                    assert [r["seed"] for r in action] == seeds
                    v[a] = np.array([r["hit"] for r in action])
                    v[a + "_degrees"] = np.abs([r["angle"] for r in action])
                v["both"] = v["walk"] * v["turn"]
                values[version] = v
                scores.append(
                    dict(
                        model=name,
                        negative=neg,
                        version=version,
                        n=64,
                        **{
                            k: round(float(x.mean()), 4) if k.endswith("degrees") else int(x.sum())
                            for k, x in v.items()
                        },
                    )
                )
            for ref in VERSIONS[:2]:
                for metric in ("both", "turn", "walk", "walk_degrees", "stand_degrees"):
                    delta = values["A56"][metric] - values[ref][metric]
                    lo, hi = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
                    n = int(np.count_nonzero(delta))
                    p = binomtest(int((delta > 0).sum()), n).pvalue if n else 1.0
                    comparisons.append(
                        dict(
                            model=name,
                            negative=neg,
                            reference=ref,
                            metric=metric,
                            change=delta.mean(),
                            low=lo,
                            high=hi,
                            exact_p="" if metric.endswith("degrees") else p,
                        )
                    )
    write("scores.csv", scores)
    write("paired.csv", comparisons)


def main():
    data = json.loads((OUT / "evaluate-result.json").read_text())
    rows = [r for group in data.values() for r in group["rows"]]
    fits = [r for group in data.values() for r in group["fits"]]
    assert len(fits) == 18
    summary(rows)
    write("trials.csv", rows)
    write("fits.csv", fits)
    validation()


if __name__ == "__main__":
    main()
