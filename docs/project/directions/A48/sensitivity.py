import numpy as np
from analyze import OUT, ROOT, read, write


def main():
    ref = read(ROOT / "reference.csv")
    limit = float(np.percentile([float(r["skate"]) for r in ref], 90))
    measures = read(OUT / "measures.csv")
    results = []
    for group in read(ROOT / "summary.csv"):
        rows = [r for r in measures if r["model"] == group["model"] and r["arm"] == group["arm"]]
        stopped = {r["clip"] for r in rows if r["walk"] == "0" and float(r["speed"]) < 0.30}
        moving = [
            r
            for r in rows
            if r["walk"] == "1" and float(r["forward"]) > 0.50 and int(r["alternations"]) >= 2
        ]
        assert len(rows) == 64
        valid = {r["clip"] for r in moving if float(r["skate"]) <= limit}
        results.append(
            dict(
                model=group["model"],
                arm=group["arm"],
                limit=limit,
                speed_and_alternation=len(moving),
                reference_slide_pass=len(valid),
                paired_reference_pass=len(valid & stopped),
            )
        )
    write(ROOT / "sensitivity.csv", results)


if __name__ == "__main__":
    main()
