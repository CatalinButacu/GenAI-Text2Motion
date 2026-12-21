import numpy as np
from demo import MODES, Player
from library import OUT, ROOT, legal, read
from retrieval import local


def test_library():
    rows = read(ROOT / "library.csv")
    allowed = set(legal())
    assert len(rows) == 256
    assert all(r["clip"] in allowed for r in rows)
    for move in ("0", "1"):
        for walk in ("0", "1"):
            assert sum(r["move"] == move and r["walk"] == walk for r in rows) == 64


def test_replay():
    with np.load(OUT / "motions.npz") as f:
        pure = f["retrieval"]
        for m in ("mamba", "transformer"):
            hybrid = f[m]
            np.testing.assert_array_equal(pure[:, :, :18], hybrid[:, :, :18])
            assert not np.array_equal(pure[:, 32:, 18:], hybrid[:, 32:, 18:])
    for joints in pure:
        assert np.isfinite(joints).all()
        assert joints[32:, (7, 8, 10, 11), 1].min() >= -1e-8
        assert np.ptp(np.linalg.norm(local(joints[32:]), axis=-1), axis=0).max() < 1e-6


def test_commands():
    p = Player()
    for i in range(32):
        p.case = i
        p.reset()
        for walk, n in ((True, 18), (False, 24), (True, 86), (False, 104)):
            previous = p.past.copy()
            p.request(walk)
            np.testing.assert_array_equal(previous, p.past)
            for _ in range(n):
                p.advance()
            assert np.isfinite(p.past).all()
    for mode in range(1, len(MODES)):
        p.mode = mode
        p.reset()
        for _ in range(113):
            p.advance()
        assert p.index == 1
