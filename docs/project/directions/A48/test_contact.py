import numpy as np
from analyze import OUT, ROOT, read
from contact import alternations, score, solve, translate


def test_drag():
    j = np.zeros((112, 22, 3))
    j[:, 17, 0] = -1
    v = np.tile([0.0, 1.0], (80, 1))
    moved = translate(j, v)
    assert score(moved)["speed"] > 0.99
    assert score(moved)["skate"] > 0.99
    assert not score(moved)["gait"]
    corrected = solve(j, v)
    assert np.linalg.norm(corrected, axis=1).max() < 0.15
    assert np.array_equal(translate(j, corrected)[:32], j[:32])


def test_plan():
    for k in range(0, 32, 8):
        with np.load(OUT / f"plan-{k}.npz") as f:
            speeds = np.linalg.norm(f["paths"], axis=-1)
            assert np.max(np.abs(np.diff(speeds, axis=1))) <= 0.075001
            np.testing.assert_allclose(speeds.reshape(16, 5, 16).mean(2), f["speeds"], atol=1e-6)
            np.testing.assert_allclose(speeds[:8, -1], 0, atol=1e-6)
            np.testing.assert_allclose(speeds[8:, -1], 1, atol=1e-6)
            for name in ("mamba", "transformer"):
                batch = np.load(OUT / f"{name}-planned.npy")[k // 8]
                for joints, path in zip(batch, f["paths"], strict=True):
                    corrected = translate(joints, solve(joints, path))
                    assert alternations(corrected[48:]) == alternations(joints[48:])


def test_separation():
    fresh = read(ROOT / "fresh.csv")
    ids = {r["clip"] for r in fresh}
    assert len(ids) == len(fresh) == 32 and sum(int(r["from_move"]) for r in fresh) == 16
    for name in ("A39/windows", "A42/starts", "A45/training", "A45/validation", "A47/fresh"):
        assert ids.isdisjoint(
            r["clip"].removeprefix("M") for r in read(ROOT.parent / (name + ".csv"))
        )
