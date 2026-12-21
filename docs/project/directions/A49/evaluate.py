import numpy as np
from analyze import summarize
from contact import score
from library import OUT, ROOT, read, write
from retrieval import Bank, local


def main():
    bank = Bank()
    ids = read(ROOT.parent / "A48/fresh.csv")
    sources = {
        m: np.load(OUT.parent / "A48" / (m + "-constant.npy")) for m in ("mamba", "transformer")
    }
    saved = {}
    summary = []
    allrows = []
    for arm in ("retrieval", "mamba", "transformer"):
        rows = []
        motions = []
        for i, row in enumerate(ids):
            past = sources["mamba"][i // 8, i % 8, :32].astype(float)
            for walk in (0, 1):
                for raw in sources.values():
                    assert np.array_equal(past, raw[i // 8, i % 8 + walk * 8, :32])
                gen = None if arm == "retrieval" else sources[arm][i // 8, i % 8 + walk * 8, 32:]
                joints, donor, ms = bank.run(past, walk, gen)
                assert np.array_equal(past, joints[:32]) and np.isfinite(joints).all()
                assert np.ptp(np.linalg.norm(local(joints[32:]), axis=-1), axis=0).max() < 1e-6
                if gen is not None:
                    np.testing.assert_array_equal(
                        joints[:, :18], saved["retrieval"][i * 2 + walk, :, :18]
                    )
                arm_jerk = (
                    np.linalg.norm(np.diff(joints[32:, 18:], n=3, axis=0), axis=-1).mean() * 100
                )
                rows.append(
                    dict(
                        model=arm,
                        clip=row["clip"],
                        donor=donor["clip"],
                        cut=donor["cut"],
                        walk=walk,
                        move=int(row["from_move"]),
                        ms=ms,
                        arm_jerk=arm_jerk,
                        **score(joints),
                    )
                )
                motions.append(joints)
        saved[arm] = np.stack(motions)
        s: dict = summarize(arm, "retrieved", rows)
        s.update(
            donors=len({r["donor"] for r in rows}),
            arm_jerk=np.mean([r["arm_jerk"] for r in rows]),
            p95_ms=np.percentile([r["ms"] for r in rows], 95),
        )
        summary.append(s)
        allrows.extend(rows)
    write(ROOT / "summary.csv", summary)
    write(OUT / "measures.csv", allrows)
    np.savez(OUT / "motions.npz", **saved)


if __name__ == "__main__":
    main()
