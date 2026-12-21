import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).parent
OUT = Path("runs/outputs/A40")
NAMES = ("mamba", "transformer")


def summarize(rows, model, weights, k):
    chosen = [r for r in rows if int(r["context"]) == k]
    assert len(chosen) == 64
    passed = []
    seeds = []
    for action in (0, 1):
        subset = [r for r in chosen if int(r["walk"]) == action]
        seeds.append({r["seed"] for r in subset})
        assert len(seeds[-1]) == 32
        passed.append({r["seed"] for r in subset if (float(r["forward"]) > .5 if action else float(r["speed"]) < .3)})
    assert seeds[0] == seeds[1]
    return dict(model=model, weights=weights, context=k, stand=len(passed[0]), walk=len(passed[1]),
                both=len(passed[0] & passed[1]), jerk=mean(float(r["jerk"]) for r in chosen),
                skate=mean(float(r["skate"]) for r in chosen))


def eligible(base, row, fid):
    return (fid["after"] < fid["before"] and row["both"] > base["both"]
            and row["stand"] >= base["stand"] and row["walk"] > base["walk"]
            and row["jerk"] <= base["jerk"] and row["skate"] <= base["skate"])


def write(name, rows):
    with (ROOT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sweep_table():
    report = json.loads((OUT / "sweep-result.json").read_text())
    rows = []
    for model in NAMES:
        for label in ("", "-pilot"):
            with (OUT / f"{model}{label}.csv").open() as file:
                source = list(csv.DictReader(file))
            for k in (16, 8, 4, 2):
                row = summarize(source, model, "A39" if label else "original", k)
                for key, value in report[model+label][str(k)].items():
                    assert abs(row[key] - value) < 1e-8
                rows.append(row)
    write("sweep.csv", rows)


def held_table():
    fid = json.loads((OUT / "adapt-result.json").read_text())
    with (OUT / "held.csv").open() as file:
        source = list(csv.DictReader(file))
    rows = []
    for model in NAMES:
        group = [r for r in source if r["model"] == model]
        original = [r for r in group if r["weights"] == "original"]
        base = summarize(original, model, "original", 16)
        for label in ("original", "adapted"):
            subset = [r for r in group if r["weights"] == label]
            assert {r["seed"] for r in subset} == {r["seed"] for r in original}
            for k in (16, 8, 4, 2):
                row = summarize(subset, model, label, k)
                row["promote"] = label == "adapted" and eligible(base, row, fid[model])
                rows.append(row)
    write("held.csv", rows)


if __name__ == "__main__":
    sweep_table()
    held_table()
