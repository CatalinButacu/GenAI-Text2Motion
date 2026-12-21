import gc
import json
from dataclasses import replace

import numpy as np
import torch
from avatars import paired, stream_seeds
from baseline import OUT, SamplingConfig, begin, entries, guard, seed_everything, setup


def summarize(rows):
    return dict(
        walk=sum(r["walk"] * r["success"] for r in rows),
        stand=sum((1 - r["walk"]) * r["success"] for r in rows),
        jerk=np.mean([r["jerk"] for r in rows]),
        skate=np.mean([r["skate"] for r in rows]),
    )


@torch.no_grad()
def measure(entry, key):
    guard()
    app, pipe, evaluator = setup(entry)
    scaler = app.create_motion_repository().load_scaler()
    seeds = stream_seeds(210032)[-32:]
    rows = {16: [], 0: []}
    for i in range(0, 32, 8):
        guard()
        regular, a = paired(pipe, scaler, seeds[i : i + 8], 16)
        reset, b = paired(pipe, scaler, seeds[i : i + 8], 0)
        assert np.array_equal(a[:, :40], b[:, :40])
        rows[16].extend(regular)
        rows[0].extend(reset)
    results = {k: summarize(v) for k, v in rows.items()}
    print(key, results, flush=True)
    (OUT / (key + "-contexts.json")).write_text(json.dumps(rows, default=int))
    guard()
    seed_everything(2026, deterministic=True)
    stats = evaluator.evaluate_checkpoint_selection_metrics(
        pipe, max_clips=595, sampling=SamplingConfig(), batch_size=16
    )
    assert np.isfinite(stats["fid"]) and stats["clips"] >= 500
    print(key, stats["clips"], stats["fid"], stats["r_top1"], flush=True)
    result = dict(stats, contexts=results)
    (OUT / (key + "-full.json")).write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    begin()
    models = entries()
    result = {}
    for name in ("mamba", "transformer"):
        entry = models["a34-" + name]
        for version in ("a34", "pilot"):
            key = version + "-" + name
            current = (
                entry if version == "a34" else replace(entry, ckpt=str(OUT / (name + "-pilot.pt")))
            )
            result[key] = measure(current, key)
            gc.collect()
            torch.cuda.empty_cache()
    assert len({r["clips"] for r in result.values()}) == 1
    (OUT / "confirm-result.json").write_text(json.dumps(result, indent=2))
