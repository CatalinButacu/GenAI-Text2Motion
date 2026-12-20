import csv
from pathlib import Path

import numpy as np
from score51 import HEADS, load, matrix, read

ROOT = Path(__file__).parent


def main():
    data = load()
    fit = read(ROOT / "T51-fit.csv")
    with (ROOT / "T51-strength.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            "split model family head arm target n median_signed correct at_005 at_010 at_020 at_fit_q1 fit_q1".split()
        )
        for split in ("replay", "fresh"):
            for model in ("mamba", "transformer"):
                for family in ("hand", "walk"):
                    key = (split, model, family)
                    ref = [abs(float(r["value"])) for r in fit if r["family"] == family]
                    assert len(ref) == 16
                    q1 = np.quantile(ref, 0.25)
                    for head in HEADS:
                        arms, _, sign = matrix(data, key, head)
                        for arm, a in arms.items():
                            for target in (0, 1, -1):
                                x = a[:, 0] if not target else a[sign == target, 0]
                                w.writerow(
                                    [
                                        *key,
                                        head,
                                        arm,
                                        target,
                                        len(x),
                                        np.median(x),
                                        *(int((x > v).sum()) for v in (0, 0.05, 0.10, 0.20, q1)),
                                        q1,
                                    ]
                                )


if __name__ == "__main__":
    main()
