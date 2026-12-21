import numpy as np
from analyze import summarize
from contact import score
from library import OUT, ROOT, read, write
from retrieval import Bank, blend


def main():
    bank = Bank()
    rng = np.random.default_rng(2026)
    with np.load(OUT / "motions.npz") as f:
        baseline = f["retrieval"]
    comparisons = []
    for repeat in range(10):
        rows = []
        for i, r in enumerate(read(ROOT.parent / "A48/fresh.csv")):
            past = baseline[i * 2, :32]
            for walk in (0, 1):
                matched = bank.retrieve(past, walk)
                options = np.flatnonzero((bank.move == bank.move[matched]) & (bank.walk == walk))
                j = int(rng.choice(options))
                x = blend(past, bank.windows[j])
                rows.append(dict(clip=r["clip"], walk=walk, move=int(r["from_move"]), **score(x)))
        comparisons.append(summarize("random", repeat, rows))
    write(ROOT / "random.csv", comparisons)
    for k in ("paired_gait", "jerk", "walk_slide"):
        a = [r[k] for r in comparisons]
        print(k, np.mean(a), min(a), max(a))
    records = []
    for i in range(32):
        past = baseline[i * 2, :32]
        for k, walk in enumerate((1, 1, 0, 0, 1, 0, 1, 0)):
            x, donor, _ = bank.run(past, walk)
            assert np.isfinite(x).all()
            records.append(dict(case=i, segment=k, walk=walk, donor=donor["clip"], **score(x)))
            past = x[-32:]
    write(OUT / "chain.csv", records)
    for w in (0, 1):
        a = [r for r in records if r["walk"] == w]
        print(
            w,
            len(a),
            sum(r["gait"] if w else r["speed"] < 0.3 for r in a),
            np.mean([r["jerk"] for r in a]),
        )


if __name__ == "__main__":
    main()
