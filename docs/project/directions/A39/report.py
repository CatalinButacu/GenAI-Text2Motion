import csv
import json
from pathlib import Path
from statistics import mean

OUT = Path("runs/outputs/A39")
DEST = Path(__file__).with_name("results.csv")


def measure(name, context, expected):
    with (OUT / f"{name}.csv").open() as file:
        group = [r for r in csv.DictReader(file) if int(r["context"]) == context]
    assert len(group) == 64
    successes = []
    for action, key in enumerate(("stand", "walk")):
        rows = [r for r in group if int(r["walk"]) == action]
        assert len({r["seed"] for r in rows}) == 32
        passed = {r["seed"] for r in rows if (float(r["forward"]) > .5 if action else float(r["speed"]) < .3)}
        assert len(passed) == expected[key]
        successes.append(passed)
    for k in ("jerk", "skate"):
        assert abs(mean(float(r[k]) for r in group)-expected[k]) < 1e-8
    return dict(model=name, context=context, both=len(set.intersection(*successes)), **expected)


def main():
    report = json.loads((OUT / "evaluate-result.json").read_text())
    assert len(report) == 4
    rows = [measure(name, int(context), stats) for name, result in report.items()
            for context, stats in result.items()]
    with DEST.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
