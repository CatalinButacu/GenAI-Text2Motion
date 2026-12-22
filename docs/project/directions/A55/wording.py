import gc
import json

import torch
from adapt import DEST, begin, entries
from evaluate import run, stream_seeds
from report import write

CONTROL = (
    (
        "a person walks directly ahead",
        "a person walks directly ahead without turning",
        "a person walks directly ahead in a straight line",
    ),
)

if __name__ == "__main__":
    begin()
    models = entries()
    seeds = stream_seeds(270032)[-32:]
    assert len(set(seeds)) == 32 and not set(seeds).intersection(stream_seeds(270000))
    rows = []
    for name in ("mamba", "transformer"):
        for v in ("parent", "adapt"):
            observations = run(
                models["a34-" + name], v, seeds, CONTROL, ("plain", "negative", "positive")
            )["rows"]
            for seed in seeds:
                draws = [row for row in observations if row["seed"] == seed]
                assert [r["action"] for r in draws] == ["plain", "negative", "positive"]
                rows.append(
                    dict(
                        model=name,
                        version=v,
                        seed=seed,
                        plain=abs(float(draws[0]["angle"])),
                        negative=abs(float(draws[1]["angle"])),
                        positive=abs(float(draws[2]["angle"])),
                    )
                )
            gc.collect()
            torch.cuda.empty_cache()
    write("wording.csv", rows)
    (DEST / "wording-result.json").write_text(json.dumps(rows))
