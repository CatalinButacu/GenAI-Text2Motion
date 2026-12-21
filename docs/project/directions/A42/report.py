import csv
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent
OUT = Path("runs/outputs/A42")


def load_rows():
    with (OUT/"measures.csv").open() as file:
        rows = list(csv.DictReader(file))
    with (ROOT/"starts.csv").open() as file:
        ids = {r["clip"] for r in csv.DictReader(file)}
    assert len(rows) == 370 and len(ids) == 37
    groups = {}
    for r in rows:
        key = (r["model"], int(r["supplied"]), r["action"])
        group = groups.setdefault(key, {})
        assert r["clip"] not in group
        group[r["clip"]] = tuple(float(r[k]) for k in ("onset","forward","speed"))
    assert len(groups) == 10 and all(set(g) == ids for g in groups.values())
    return groups


def passed(group, index):
    return {i for i, values in group.items() if values[index] > .50}


def summarize(groups, model, supplied):
    walk = groups[model, supplied, "walk"]
    stand = groups.get((model, supplied, "stand"))
    starts = passed(walk, 0)
    late = passed(walk, 1)
    control = {i for i,v in stand.items() if v[2] < .30} if stand else set()
    return dict(model=model, supplied=supplied, n=len(walk), onset=len(starts) if not supplied else None,
                later=len(late), both_windows=len(starts & late) if not supplied else None,
                median_forward=median(v[1] for v in walk.values()),
                stand=len(control) if stand else None,
                walk_under_stand=len(passed(stand, 1)) if stand else None,
                both_prompts=len(control & late) if stand else None)


def main():
    groups = load_rows()
    report = [summarize(groups, m, s) for m,s,a in groups if a == "walk"]
    for m in ("mamba","transformer"):
        start, given = (passed(groups[m,s,"walk"],1) for s in (0,16))
        print(m, "gained", len(given-start), "lost", len(start-given))
    with (ROOT/"summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)


if __name__ == "__main__":
    main()
