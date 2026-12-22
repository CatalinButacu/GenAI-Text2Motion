# .\.venv\Scripts\python.exe docs/paper/audit/memory_law.py
import csv
import itertools
from pathlib import Path

MINUTES = Path("docs/paper/pics/a34_minutes.csv")
FLOAT32 = 4
LAYERS, INNER, STATE = 15, 640, 16
CONV_COLUMNS = {"mamba-continuous": 4, "mamba-reset": 4, "mamba-window": 3}
KV_PER_TOKEN = 2 * 8 * 320 * FLOAT32
TOKENS_PER_MINUTE = 600 + 2


def main():
    rows = list(csv.DictReader(MINUTES.read_text(encoding="utf-8").splitlines()))
    for cell, columns in CONV_COLUMNS.items():
        expected = LAYERS * INNER * (STATE + columns) * FLOAT32
        seen = {int(r["core_peak_B"]) for r in rows if r["cell"] == cell}
        assert seen == {expected}, (cell, seen, expected)
        print(f"{cell}: core state {expected} B in all 10 minutes")
    growth = [int(r["state_peak_B"]) for r in rows if r["cell"] == "transformer-continuous"]
    steps = {b - a for a, b in itertools.pairwise(growth)}
    assert steps == {KV_PER_TOKEN * TOKENS_PER_MINUTE}, steps
    print(
        f"transformer-continuous: cache grows {KV_PER_TOKEN * TOKENS_PER_MINUTE} B per minute in all 9 steps"
    )


if __name__ == "__main__":
    main()
