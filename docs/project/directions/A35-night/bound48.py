import csv

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from score48 import ROOT, arrays, load


def ceiling(a, walking):
    delta = a[:, 1] - a[:, 0]
    costs = delta[:, [1, 2, 3, 4] if walking else [1, 2, 4]].T
    result = milp(
        -delta[:, 0],
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(costs, -np.inf, 0),
        options={"mip_rel_gap": 0.0},
    )
    assert result.success
    choice = np.rint(result.x).astype(int)
    assert (costs @ choice <= 1e-7).all()
    assert abs(delta[:, 0] @ choice + result.fun) < 1e-7
    selected = a[np.arange(len(a)), choice]
    return [
        int(a[:, 0, 0].sum()),
        int(a[:, :, 0].max(1).sum()),
        int(selected[:, 0].sum()),
        int((delta[:, 1] > 0).sum()),
        int(((delta[:, 0] > 0) & (costs <= 0).all(axis=0)).sum()),
        *list((selected - a[:, 0]).mean(0)[1:]),
    ]


def main():
    data = load()
    with (ROOT / "T48-ceiling.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            "split model family once unlimited constrained higher_internal individual_gains internal_delta jerk_delta slide_delta jumps_delta".split()
        )
        for split in ("fit", "check", "fresh"):
            for model in ("mamba", "transformer"):
                _, a = arrays(data, split, model)
                for i, f in enumerate(("hand", "walk")):
                    result = ceiling(a[i * 64 : i * 64 + 64], i == 1)
                    print(split, model, f, *result[:4])
                    w.writerow([split, model, f, *result])


if __name__ == "__main__":
    main()
