import csv

from score51 import ROOT, interval, read
from score52 import array, statistics

ARMS = ("base", "one", "brief", "prior", "motion4", "motion1", "clear")


def main():
    data = read(ROOT / "T53-cases.csv")
    refs = read(ROOT / "T52-reconstruction.csv")
    assert len(data) == 3584 and len(refs) == 32
    with (ROOT / "T53-summary.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            "split model family arm correct above_010 median separate_correct separate_010 native_010 onset jerk slide jumps sign_lo sign_hi strength_lo strength_hi".split()
        )
        for split in ("replay", "fresh"):
            for family in ("hand", "walk"):
                ref = [r for r in refs if r["split"] == split and r["family"] == family]
                for model in ("mamba", "transformer"):
                    key = (split, model, family)
                    rows = [r for r in data if (r["split"], r["model"], r["family"]) == key]
                    base, _ = array([r for r in rows if r["branch"] == "base"], ref)
                    for arm in ARMS:
                        a, original = array([r for r in rows if r["branch"] == arm], ref)
                        bounds = []
                        for cutoff in (0, 0.1):
                            delta = (a[:, 0] > cutoff).astype(int) - (base[:, 0] > cutoff).astype(
                                int
                            )
                            bounds.extend(interval(delta))
                        w.writerow([*key, arm, *statistics(a, original), *bounds])


if __name__ == "__main__":
    main()
