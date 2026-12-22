# .\.venv\Scripts\python.exe docs/paper/audit/realtime_score.py
import itertools
from pathlib import Path

import numpy as np

OUT = Path("runs/outputs/realtime")
BUDGET_MS = 400


def minutes(name):
    with np.load(OUT / f"{name}.npz") as f:
        chunks, rows = f["chunks"] / 1e6, f["rows"]
    per = chunks.reshape(18, 150)
    over = np.flatnonzero(chunks > BUDGET_MS)
    peaks = rows[:, 1].reshape(18, 600).max(axis=1)
    return per, over, peaks


def main():
    for name in ("mamba-continuous", "transformer-continuous"):
        per, over, peaks = minutes(name)
        med = np.median(per, axis=1)
        print(name, "median ms per minute", med.round(1).tolist())
        print(name, "max ms per minute", per.max(axis=1).round(1).tolist())
        print(
            name,
            "chunks over 400 ms",
            len(over),
            "first at chunk",
            over[:5].tolist(),
            "minutes",
            sorted({int(i // 150) + 1 for i in over}),
        )
        print(
            name,
            "memory steps per minute",
            sorted({int(b - a) for a, b in itertools.pairwise(peaks)}),
        )
        crossing = int(np.argmax(med > BUDGET_MS)) + 1 if (med > BUDGET_MS).any() else None
        print(name, "first minute with median over 400 ms", crossing)


if __name__ == "__main__":
    main()
