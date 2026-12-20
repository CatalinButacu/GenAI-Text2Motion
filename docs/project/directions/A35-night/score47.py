import csv
from pathlib import Path

import numpy as np
from score46 import compare, measure

ROOT = Path(__file__).parent
ARMS = ("once", "mid", "mix10", "mix25", "mix50", "generic25")


def read_cases():
    with (ROOT / "T47-cases.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    data = {(r["model"], r["family"], r["branch"], int(r["case"])): r for r in rows}
    assert len(data) == len(rows) == 1536
    return data


def main():
    data = read_cases()
    with (ROOT / "T47-summary.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            "model family arm reference correct late gains losses lo_pp hi_pp jerk onset internal j1 j2 j3 slide jumps j2_lo j2_hi j2_higher".split()
        )
        for model in ("mamba", "transformer"):
            for family in ("hand", "walk"):
                key = (model, family)
                for reference in ("once", "mid", "generic25"):
                    base = measure(data, key, reference)
                    for arm in ARMS:
                        row = compare(measure(data, key, arm), base)
                        w.writerow([*key, arm, reference, *row])
                        if reference == "once":
                            print(
                                *key,
                                arm,
                                *np.round([row[i] for i in [0, 1, 10, 12, 13, 14, 15, 16]], 3),
                            )


if __name__ == "__main__":
    main()
