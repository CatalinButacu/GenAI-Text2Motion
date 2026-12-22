import csv
import json
from collections import defaultdict
from pathlib import Path

from scipy.stats import binomtest


def summarize(rows):
    groups = defaultdict(dict)
    for r in rows:
        key = (r["model"], r["version"], r["action"])
        if r["seed"] in groups[key]:
            raise ValueError(f"duplicate seed in {key}")
        groups[key][r["seed"]] = r

    for key, g in groups.items():
        if len(g) != 64:
            raise ValueError(f"{key} has {len(g)} seeds, expected 64")

    result = []
    index = {}
    for key in sorted(groups):
        vals = list(groups[key].values())
        n = len(vals)
        row = {
            "model": key[0],
            "version": key[1],
            "action": key[2],
            "n": n,
            "check_count": sum(v["check"] for v in vals) if vals[0]["check"] is not None else None,
            "start_count": sum(v["start"] for v in vals),
            "transition_count": sum(v["transition"] for v in vals),
            "jerk_mean": sum(v["jerk"] for v in vals) / n,
            "skate_mean": sum(v["skate"] for v in vals) / n,
            "mcnemar_p": None,
            "discordant_parent_only": None,
            "discordant_adapt_only": None,
        }
        index[key] = row
        result.append(row)

    pairs = {(m, a) for m, _, a in groups}
    for model, action in sorted(pairs):
        p = groups.get((model, "parent", action))
        d = groups.get((model, "adapt", action))
        if p is None or d is None:
            raise ValueError("unpaired group")
        if p.keys() != d.keys():
            raise ValueError(f"seed mismatch for {model}/{action}")

        b = sum(1 for s in p if p[s]["transition"] == 1 and d[s]["transition"] == 0)
        c = sum(1 for s in p if p[s]["transition"] == 0 and d[s]["transition"] == 1)
        pval = binomtest(b, b + c, 0.5).pvalue if (b + c) else 1.0

        target = index[(model, "adapt", action)]
        target["mcnemar_p"] = pval
        target["discordant_parent_only"] = b
        target["discordant_adapt_only"] = c

    return result


ROOT = Path(__file__).parent
OUT = Path("runs/outputs/A53")


def write(name, rows):
    with (ROOT / name).open("w", newline="") as file:
        w = csv.DictWriter(
            file, fieldnames=list(rows[0]), lineterminator="\n", extrasaction="raise"
        )
        w.writeheader()
        w.writerows(rows)


def main():
    data = json.loads((OUT / "evaluate-result.json").read_text())
    rows = [{"check": None} | r for run in data for r in run["rows"]]
    assert len(rows) == 1024 and all(r["context"] == 1 for r in rows)
    stats = summarize(rows)
    assert len(stats) == 16
    write("scores.csv", stats)
    write("trials.csv", rows)
    fits = [
        dict(model=run["rows"][0]["model"], action=a, body=g, cm=note.split()[-2])
        for run in data
        for a, items in run["fits"].items()
        for g, note in items.items()
    ]
    assert len(fits) == 24
    write("fits.csv", fits)
    old = json.loads((OUT.parent / "A50/confirm-result.json").read_text())
    new = json.loads((OUT / "adapt-result.json").read_text())
    validation = []
    for name in new:
        for version, v in (("parent", old["pilot-" + name]), ("adapt", new[name])):
            assert v["clips"] == 670
            validation.append(
                dict(
                    model=name,
                    version=version,
                    fid=v["fid"],
                    top1=v["r_top1"],
                    skate=v["quality_20fps_foot_skate_m_per_s"],
                    gate=v.get("gate"),
                    val_ce=v.get("val_ce"),
                    sha256=v.get("sha256"),
                )
            )
    write("validation.csv", validation)


if __name__ == "__main__":
    main()
