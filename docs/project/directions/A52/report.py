import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).parent
KEYS = (
    "direct",
    "direct_control",
    "start",
    "source",
    "target",
    "control",
    "response",
    "transition",
)


def write(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    summaries = []
    contrasts = []
    ids = sorted({r["seed"] for r in rows})
    assert len(ids) == 64 and len(rows) == 1920
    boot = np.random.default_rng(2026).integers(64, size=(20000, 64))
    for model in ("mamba", "transformer"):
        for action in ("stand", "walk", "run", "turn", "wave"):
            data = {}
            for k in (0, 1, 16):
                group = sorted(
                    [
                        r
                        for r in rows
                        if (r["model"], r["action"], r["context"]) == (model, action, k)
                    ],
                    key=lambda r: r["seed"],
                )
                assert [r["seed"] for r in group] == ids
                col = {
                    key: np.array([r[key] for r in group])
                    for key in (
                        *KEYS,
                        "jerk",
                        "skate",
                        "speed",
                        "forward",
                        "angle",
                        "raised",
                        "reversals",
                    )
                }
                assert np.array_equal(
                    col["transition"], col["source"] * col["target"] * (1 - col["control"])
                )
                assert np.array_equal(col["start"], col["direct"] * (1 - col["direct_control"]))
                data[k] = col
                assert np.array_equal(data[0]["start"], col["start"])
                row: dict[str, object] = dict(model=model, action=action, context=k, n=64)
                row.update({key: int(col[key].sum()) for key in KEYS})
                for key in ("jerk", "skate", "speed", "forward", "angle", "raised", "reversals"):
                    row["mean_" + key] = round(float(col[key].mean()), 5)
                row["median_forward"] = round(float(np.median(col["forward"])), 5)
                summaries.append(row)
            for key, ref in (("transition", 16), ("jerk", 0), ("skate", 0)):
                d = data[1][key] - data[ref][key]
                lo, hi = np.quantile(d[boot].mean(axis=1), [0.025, 0.975])
                changed = int(np.count_nonzero(d))
                p = binomtest(int((d > 0).sum()), changed).pvalue if changed else 1.0
                contrasts.append(
                    dict(
                        model=model,
                        action=action,
                        metric=key,
                        reference=ref,
                        delta=round(float(d.mean()), 6),
                        low=round(float(lo), 6),
                        high=round(float(hi), 6),
                        p=round(float(p), 7) if key == "transition" else "",
                    )
                )
    write("scores.csv", summaries)
    write("contrasts.csv", contrasts)


def main():
    data = json.loads(Path("runs/outputs/A52/study-result.json").read_text())
    rows = [dict(model=name, **r) for name, run in data.items() for r in run["rows"]]
    summarize(rows)
    write("trials.csv", rows)
    fits = [
        dict(model=name, action=action, body=g, cm=note.split()[-2])
        for name, run in data.items()
        for action, results in run["fits"].items()
        for g, note in results.items()
    ]
    assert len(fits) == 30
    write("fits.csv", fits)


if __name__ == "__main__":
    main()
