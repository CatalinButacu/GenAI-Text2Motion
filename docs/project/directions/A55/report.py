import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).parent
DEST = Path("runs/outputs/A55")
ACTIONS = ("turn", "walk", "stand")


def write(name, rows):
    with (ROOT / name).open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(rows):
    keys = sorted({r["seed"] for r in rows})
    assert len(keys) == 64 and len(rows) == 768
    stats = []
    deltas = []
    boot = np.random.default_rng(2026).integers(64, size=(20000, 64))
    for model in ("mamba", "transformer"):
        for action in ACTIONS:
            results = []
            for version in ("parent", "adapt"):
                group = sorted(
                    [
                        r
                        for r in rows
                        if (r["model"], r["action"], r["version"]) == (model, action, version)
                    ],
                    key=lambda r: r["seed"],
                )
                assert [r["seed"] for r in group] == keys
                score = np.array([r["hit"] for r in group])
                yaw = np.abs([r["angle"] for r in group])
                assert np.isfinite(yaw).all()
                stats.append(
                    dict(
                        model=model,
                        action=action,
                        version=version,
                        hits=int(score.sum()),
                        n=len(keys),
                        mean_abs_yaw=float(yaw.mean()),
                        median_abs_yaw=float(np.median(yaw)),
                    )
                )
                results.append(score if action == "turn" else yaw)
            delta = results[1] - results[0]
            lo, hi = np.quantile(delta[boot].mean(axis=1), [0.025, 0.975])
            n = int(np.count_nonzero(delta))
            p = binomtest(int((delta > 0).sum()), n).pvalue if n else 1.0
            deltas.append(
                dict(
                    model=model,
                    action=action,
                    metric="turn_rate" if action == "turn" else "drift_degrees",
                    change=delta.mean(),
                    low=lo,
                    high=hi,
                    exact_p=p if action == "turn" else "",
                )
            )
    by_prompt = []
    for row in stats:
        for i in (0, 1):
            values = [
                r
                for r in rows
                if r["variant"] == i and all(r[k] == row[k] for k in ("model", "action", "version"))
            ]
            assert len(values) == 32
            by_prompt.append(
                dict(
                    model=row["model"],
                    action=row["action"],
                    version=row["version"],
                    variant=i,
                    hits=sum(r["hit"] for r in values),
                    mean_abs_yaw=np.mean([abs(r["angle"]) for r in values]),
                )
            )
    write("variants.csv", by_prompt)
    write("scores.csv", stats)
    write("paired.csv", deltas)


def main():
    data = json.loads((DEST / "evaluate-result.json").read_text())
    new = json.loads((DEST / "adapt-result.json").read_text())
    runs = [v for v in data.values() if "rows" in v]
    rows = [r for run in runs for r in run["rows"]]
    fits = [r for run in runs for r in run["fits"]]
    assert len(fits) == 18
    summarize(rows)
    write("trials.csv", rows)
    write("fits.csv", fits)
    stats = []
    for name in ("mamba", "transformer"):
        for v, r in (("parent", data[name]), ("adapt", new[name])):
            assert r["clips"] == 670
            stats.append(
                dict(
                    model=name,
                    version=v,
                    fid=r["fid"],
                    top1=r["r_top1"],
                    skate=r["quality_20fps_foot_skate_m_per_s"],
                    gate=r.get("gate"),
                    val_ce=r.get("val_ce"),
                    sha256=r.get("sha256"),
                )
            )
    write("validation.csv", stats)
    samples = json.loads((DEST / "windows.json").read_text())
    write(
        "samples.csv",
        [
            dict(
                clip=k,
                frame=s,
                group="turn"
                if i < 64
                else "walk"
                if i < 128
                else "stand"
                if i < 160
                else "replay"
                if i < 256
                else "validation",
            )
            for i, (k, s, _) in enumerate(samples)
        ],
    )


if __name__ == "__main__":
    main()
