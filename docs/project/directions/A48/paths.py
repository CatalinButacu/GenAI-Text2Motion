import json
import os
from pathlib import Path

import numpy as np
import torch
from choose import ROOT
from control import command
from diagnose import prefix
from probe import chunk
from replay import restore
from scripts.evaluation.recall_probe import (
    decoded_streams,
    facing_direction_np,
    recover_skeleton,
    seeded_sampling_uniforms,
    stream_seeds,
)
from train import CAPTIONS, guard, load
from trial import encode, inputs
from windows import read

from text2motion.motion.contracts import Split

OUT = Path("runs/outputs/A48")


def plan(joints, target):
    assert len(joints) == 32
    across = joints[-5:, 17] - joints[-5:, 16]
    heading = facing_direction_np(across, sigma_frames=0.0).mean(0)[[0, 2]]
    assert np.linalg.norm(heading) > 0.1
    heading /= np.linalg.norm(heading)
    v = np.diff(joints[-5:, 0], axis=0).mean(0)[[0, 2]] * 20
    initial = np.clip(v @ heading, 0.0, 1.6)
    speeds = initial + np.clip(
        target - initial, -np.arange(1, 81) * 0.075, np.arange(1, 81) * 0.075
    )
    return speeds[:, None] * heading, speeds.reshape(5, 16).mean(1)


def generate(pipe, scaler, history, draws, commands, arm):
    model = pipe.token_generator
    enc = pipe.text_encoder(list(CAPTIONS)).repeat_interleave(8, 0)
    tokens = history
    for b in range(5):
        guard()
        text = enc if arm == "original" else command(enc, commands[:, b].tolist())
        nxt = chunk(model, tokens[:, -16:], text, draws[:, 8 * b : 8 * b + 8])
        tokens = torch.cat((tokens, nxt), 1)
    clips = decoded_streams(pipe, scaler, tokens)
    return np.stack([recover_skeleton(x) for x in clips])


@torch.inference_mode()
def main():
    (OUT / (os.environ["A37_TAG"] + ".pid")).write_text(str(os.getpid()))
    torch.set_num_threads(2)
    app, entries, pipes = load()
    scaler = app.create_motion_repository().load_scaler()
    rows = read(ROOT / "fresh.csv")
    ids = {r["clip"] for r in rows}
    assert len(rows) == len(ids) == 32
    evaluator = app.create_humanml3d_generation_evaluator()
    excluded = {i.removeprefix("M") for i in evaluator.resources.clip_ids(Split.VALIDATION)[:128]}
    assert not ids.intersection(excluded)
    del evaluator
    base = pipes["mamba"]
    h = encode(base.tokenizer.network, prefix(inputs(rows), 32))
    assert h.shape == (32, 16, 8)
    seeds = stream_seeds(200032)[-32:]
    for i in range(0, 32, 8):
        past = [recover_skeleton(c) for c in decoded_streams(base, scaler, h[i : i + 8])]
        paths, speeds = zip(*(plan(j, t) for t in (0.0, 1.0) for j in past))
        np.savez(OUT / f"plan-{i}.npz", paths=np.stack(paths), speeds=np.stack(speeds))
    for entry in entries:
        name = entry.name
        pipe = pipes[name]
        for arm in ("original", "constant", "planned"):
            if arm == "constant":
                restore(pipe, entry)
            batches = []
            for i in range(0, 32, 8):
                history = h[i : i + 8].repeat(2, 1, 1)
                u = seeded_sampling_uniforms(
                    seeds[i : i + 8], 40, pipe.token_generator.cfg.num_codebooks, h.device
                )
                draws = u.repeat(2, 1, 1, 1)
                with np.load(OUT / f"plan-{i}.npz") as f:
                    commands = (
                        f["speeds"]
                        if arm == "planned"
                        else np.repeat([0.0, 1.0], 8)[:, None].repeat(5, 1)
                    )
                batches.append(generate(pipe, scaler, history, draws, commands, arm))
            array = np.stack(batches)
            assert array.shape == (4, 16, 112, 22, 3) and np.isfinite(array).all()
            np.save(OUT / f"{name}-{arm}.npy", array)
            print(name, arm, flush=True)
    (OUT / "paths-result.json").write_text(json.dumps(dict(seeds=seeds, clips=384)))


if __name__ == "__main__":
    main()
