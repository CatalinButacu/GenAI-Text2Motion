import csv
from pathlib import Path
from statistics import mean

import numpy as np
from contact import score, solve, translate

ROOT = Path(__file__).parent
OUT = Path("runs/outputs/A48")


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(name, arm, rows):
    go = [r for r in rows if r["walk"]]
    halt = [r for r in rows if not r["walk"]]
    assert len(go) == len(halt) == 32
    stopped = {r["clip"] for r in halt if r["speed"] < 0.30}
    walked = {r["clip"] for r in go if r["forward"] > 0.50}
    gait = {r["clip"] for r in go if r["gait"]}
    return dict(
        model=name,
        arm=arm,
        walk=len(walked),
        stand=len(stopped),
        paired=len(stopped & walked),
        starts=sum(r["clip"] in walked and not r["move"] for r in go),
        stops=sum(r["clip"] in stopped and r["move"] for r in halt),
        alternating=sum(r["alternations"] >= 2 for r in go),
        gait=len(gait),
        paired_gait=len(stopped & gait),
        forward=mean(r["forward"] for r in go),
        walk_slide=mean(r["skate"] for r in go),
        worst_slide=max(r["skate"] for r in go),
        stand_slide=mean(r["skate"] for r in halt),
        jerk=mean(r["jerk"] for r in rows),
    )


def main():
    fresh = read(ROOT / "fresh.csv")
    summary = []
    measures = []
    for name in ("mamba", "transformer"):
        for arm in ("original", "constant", "planned", "path", "contact"):
            source = arm if arm in ("original", "constant") else "planned"
            raw = np.load(OUT / f"{name}-{source}.npy")
            rows = []
            for b, batch in enumerate(raw):
                with np.load(OUT / f"plan-{8 * b}.npz") as f:
                    paths = f["paths"]
                for i, (j, p) in enumerate(zip(batch, paths, strict=True)):
                    r = fresh[8 * b + i % 8]
                    if arm in ("path", "contact"):
                        new = translate(j, p if arm == "path" else solve(j, p))
                        assert np.array_equal(new[:32], j[:32])
                        np.testing.assert_allclose(new - new[:, 0:1], j - j[:, 0:1], atol=1e-6)
                        j = new
                    rows.append(
                        dict(
                            model=name,
                            arm=arm,
                            clip=r["clip"],
                            move=int(r["from_move"]),
                            walk=int(i >= 8),
                            **score(j),
                        )
                    )
            summary.append(summarize(name, arm, rows))
            measures.extend(rows)
    write(OUT / "measures.csv", measures)
    write(ROOT / "summary.csv", summary)


if __name__ == "__main__":
    main()
