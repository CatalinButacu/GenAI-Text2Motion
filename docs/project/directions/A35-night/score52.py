import csv
from pathlib import Path

import numpy as np
from score51 import interval, read

ROOT = Path(__file__).parent


def array(rows, refs):
    assert [int(r["case"]) for r in rows] == list(range(64))
    m = np.array(
        [
            [float(r[k]) for k in ("value", "separate", "onset", "jerk", "slide", "jumps", "sign")]
            for r in rows
        ]
    )
    assert np.isfinite(m).all()
    assert (m[:, 6] == 1 - 2 * (np.arange(64) // 2 % 2)).all()
    m[:, :2] *= m[:, 6:7]
    original = np.repeat([int(r["sign"]) for r in refs], 8) == m[:, 6]
    assert original.sum() == 32
    return m, original


def statistics(a, original):
    z = a[:, 0]
    return [
        int((z > 0).sum()),
        int((z > 0.1).sum()),
        np.median(z),
        int((a[:, 1] > 0).sum()),
        int((a[:, 1] > 0.1).sum()),
        int((z[original] > 0.1).sum()),
        *a[:, 2:5].mean(0),
        int(a[:, 5].sum()),
    ]


def source_stats(ref):
    for f in ("hand", "walk"):
        a, b = np.array(
            [[float(x[k]) for k in ("source", "reconstructed")] for x in ref if x["family"] == f]
        ).T
        assert len(a) == 16
        yield [
            f,
            int((a > 0).sum()),
            int((b > 0).sum()),
            int((a > 0.1).sum()),
            int((b > 0.1).sum()),
            np.median(a),
            np.median(b),
            np.median(abs(a - b)),
        ]


def main():
    data = read(ROOT / "T52-cases.csv")
    refs = read(ROOT / "T52-reconstruction.csv")
    assert len(data) == 2048 and len(refs) == 32
    summary = [
        "split model family arm correct above_010 median separate_correct separate_010 native_010 onset jerk slide jumps".split()
    ]
    paired = [
        "split model family head sign_pp sign_lo sign_hi strength_pp strength_lo strength_hi onset_delta jerk_delta slide_delta".split()
    ]
    for split in ("replay", "fresh"):
        for family in ("hand", "walk"):
            ref = [r for r in refs if r["split"] == split and r["family"] == family]
            assert [int(x["caption"]) for x in ref] == list(range(8))
            for model in ("mamba", "transformer"):
                key = (split, model, family)
                case = [r for r in data if (r["split"], r["model"], r["family"]) == key]
                for head in ("off", "hidden"):
                    arms = []
                    for mode in ("replay", "clear"):
                        name = head + "_" + mode
                        rows = [r for r in case if r["branch"] == name]
                        a, original = array(rows, ref)
                        arms.append(a)
                        summary.append([*key, name, *statistics(a, original)])
                    old, new = arms
                    changes = []
                    for threshold in (0, 0.1):
                        z = (new[:, 0] > threshold).astype(int) - (old[:, 0] > threshold).astype(
                            int
                        )
                        changes.extend([100 * z.mean(), *interval(z)])
                    paired.append([*key, head, *changes, *(new - old)[:, 2:5].mean(0)])
    for name, rows in [
        ("summary", summary),
        ("paired", paired),
        (
            "reference",
            [
                "family source_sign decoded_sign source_010 decoded_010 source_median decoded_median median_abs_error".split(),
                *source_stats(refs),
            ],
        ),
    ]:
        with (ROOT / f"T52-{name}.csv").open("w", newline="") as stream:
            csv.writer(stream).writerows(rows)


if __name__ == "__main__":
    main()
