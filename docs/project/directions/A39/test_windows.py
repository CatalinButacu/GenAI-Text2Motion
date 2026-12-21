import csv
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
VIEW = Path("data/views/HumanML3D_120fps_to_20fps_stride")


def test_windows():
    with (ROOT / "windows.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len({row["clip"] for row in rows}) == 224
    for split, source, count in (("train", "train_legal", 48), ("val", "val", 8)):
        ids = set((VIEW / f"{source}.txt").read_text().splitlines())
        group = [r for r in rows if r["split"] == split]
        counts = Counter((r["from_move"], r["to_walk"]) for r in group)
        assert counts == {(a, b): count for a in "01" for b in "01"}
        for row in group:
            assert row["clip"] in ids
            cut = int(row["boundary"])
            features = np.load(VIEW / "new_joint_vecs" / (row["clip"] + ".npy"))
            window = features[cut-32:cut+32]
            assert window.shape == (64, 263) and np.isfinite(window).all()
            speed = np.linalg.norm(window[32:48, 1:3], axis=1).mean() * 20
            assert np.isclose(speed, float(row["after"]))
            assert speed >= .60 if int(row["to_walk"]) else speed <= .12
