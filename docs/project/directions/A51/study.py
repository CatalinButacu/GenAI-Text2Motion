import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from avatars import decoded_streams, fit, paired, recover_skeleton, stream_seeds
from baseline import OUT, ApplicationBootstrap, entries, guard, seed_everything

from text2motion.app.requests.serve import StudioRequest
from text2motion.app.stages.serve import (
    load_inference_pipeline,
    load_studio_config,
    prepare_studio_request,
)
from text2motion.evaluation.metrics import FEET

DEST = Path("runs/outputs/A51")
GRID = (0, 1, 2, 4, 8, 12, 16)


def summarize(rows):
    return {
        k: float(np.mean([r[k] for r in rows]))
        for k in ("both", "walk", "stand", "jerk", "skate", "contacts")
    }


def eligible(s, z, b):
    return s["both"] > b["both"] and s["jerk"] < z["jerk"] and s["skate"] < z["skate"]


def select(stats):
    partial = GRID[1:-1]
    return max(
        partial,
        key=lambda k: (
            eligible(stats[k], stats[0], stats[16]),
            stats[k]["both"],
            -stats[k]["jerk"],
            -stats[k]["skate"],
        ),
    )


def collect(pipe, scaler, seeds, grid):
    rows = {k: [] for k in grid}
    samples = {}
    for start in range(0, len(seeds), 8):
        batch = seeds[start : start + 8]
        reference = None
        for k in grid:
            guard()
            scores, tokens = paired(pipe, scaler, batch, k)
            if reference is None:
                reference = tokens[:, :40]
            assert np.array_equal(reference, tokens[:, :40])
            clips = decoded_streams(pipe, scaler, torch.as_tensor(tokens[8:], device="cuda"))
            for i, clip in enumerate(clips):
                stand, walk = scores[i], scores[i + 8]
                assert stand["seed"] == walk["seed"] == batch[i]
                joints = recover_skeleton(clip)
                if start == 0 and i == 0:
                    samples[k] = joints
                floor = np.percentile(joints[20:60, FEET, 1].min(axis=1), 5)
                contact = joints[81:, FEET, 1] < floor + 0.05
                speed = (
                    np.linalg.norm(np.diff(joints[80:, FEET], axis=0)[..., [0, 2]], axis=-1) * 20
                )

                rows[k].append(
                    dict(
                        seed=int(batch[i]),
                        context=k,
                        walk=walk["success"],
                        stand=stand["success"],
                        both=walk["success"] * stand["success"],
                        jerk=walk["jerk"],
                        skate=walk["skate"],
                        common=float(speed[contact].mean()) if contact.any() else None,
                        contacts=int(contact.sum()),
                        floor=float(floor),
                    )
                )
        assert all(
            np.ptp([rows[k][i]["floor"] for k in grid]) < 1e-5 for i in range(start, start + 8)
        )
        print("paired", start + 8, flush=True)
    return rows, samples


@torch.no_grad()
def run(entry, seeds):
    name = entry.name
    args = StudioRequest(config=entry.config, model=entry.key)
    studio = load_studio_config(args)
    app = prepare_studio_request(
        ApplicationBootstrap.from_config(entry.config, device="cuda"), args, studio
    )
    args.ckpt = OUT / (name + "-pilot.pt")
    with Path("docs/project/directions/A50/results.csv").open() as f:
        digest = next(r["sha256"] for r in csv.DictReader(f) if r["system"] == "pilot-" + name)
    assert args.ckpt is not None
    assert hashlib.sha256(args.ckpt.read_bytes()).hexdigest() == digest
    pipeline = load_inference_pipeline(app, args)
    assert (pipeline.anchor_every, pipeline.anchor_context) == (8, 16)
    scaler = app.create_motion_repository().load_scaler()
    seed_everything(2026, deterministic=True)
    screen, _ = collect(pipeline.generator, scaler, seeds[:32], GRID)
    stats = {k: summarize(v) for k, v in screen.items()}
    choice = select(stats)
    print(name, "selected", choice, flush=True)
    (DEST / (name + "-selection.json")).write_text(json.dumps(dict(choice=choice, stats=stats)))
    hold, samples = collect(pipeline.generator, scaler, seeds[32:], (0, choice, 16))
    fits = {
        g: fit(args, studio, pipeline, samples[choice][76:84], g)
        for g in ("neutral", "male", "female")
    }
    result = dict(choice=choice, fits=fits, screen=screen, hold=hold)
    (DEST / (name + ".json")).write_text(json.dumps(result))
    print(name, fits, flush=True)
    return result


if __name__ == "__main__":
    (DEST / (os.environ["A51_TAG"] + ".pid")).write_text(str(os.getpid()))
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.74)
    guard()
    seeds = stream_seeds(220096)[-96:]
    assert len(set(seeds)) == 96 and not set(seeds).intersection(stream_seeds(220000))
    models = entries()
    result = {name: run(models["a34-" + name], seeds) for name in ("mamba", "transformer")}
    (DEST / "study-result.json").write_text(json.dumps(result))
