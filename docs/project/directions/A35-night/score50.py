import csv
from pathlib import Path

import numpy as np
from score46 import compare
from score49 import FIELDS, load

ROOT = Path(__file__).parent


def cases():
    data = load()
    with (ROOT / "T50-cases.csv").open() as stream:
        r = list(csv.DictReader(stream))
    assert len(r) == 512
    seen = set()
    for x in r:
        m, f, i = x["model"], x["family"], int(x["case"])
        key = (m, f, x["branch"], i)
        assert key not in seen
        seen.add(key)
        ref = data[m, f, "off", i]
        assert all(x[k] == ref[k] for k in ("initial", "hit", "sign"))
        if x["branch"] == "off":
            assert x == ref
        else:
            assert x["branch"] == "hidden"
            data[key] = x
    return data


def scores(data, m, f, arm):
    rows = [data[m, f, arm, i] for i in range(64)]
    a = np.array([[float(r[k]) for k in FIELDS] for r in rows])
    assert np.isfinite(a).all() and np.allclose(a[:, 3], a[:, 4:7].mean(1))
    sign = np.array([int(r["sign"]) for r in rows])
    for j in (0, -1):
        a[:, j] = a[:, j] * sign > 0
    return a


def main():
    data = cases()
    with (ROOT / "T50-summary.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            "model family reference ref_correct hidden_correct late gains losses lo_pp hi_pp jerk onset internal j1 j2 j3 slide jumps delta_jerk delta_internal delta_slide".split()
        )
        for m in ["mamba", "transformer"]:
            for f in ["hand", "walk"]:
                a = scores(data, m, f, "hidden")
                for arm in ["off", "generic", "retrieved"]:
                    b = scores(data, m, f, arm)
                    row = compare(a, b)
                    delta = (a - b).mean(0)[[1, 3, 7]]
                    w.writerow([m, f, arm, int(b[:, 0].sum()), *row[:14], *delta])
                    print(m, f, arm, int(b[:, 0].sum()), *row[:6], np.round(delta, 4))


if __name__ == "__main__":
    main()
