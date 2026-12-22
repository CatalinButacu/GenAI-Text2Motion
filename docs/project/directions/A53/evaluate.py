import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from actions import NAMES
from adapt import begin, parent
from avatars import decoded_streams, fit, recover_skeleton, seeded_sampling_uniforms, stream_seeds
from baseline import ApplicationBootstrap, entries, guard, seed_everything
from study import record

from text2motion.app.requests.serve import StudioRequest
from text2motion.app.stages.serve import (
    load_inference_pipeline,
    load_studio_config,
    prepare_studio_request,
)
from text2motion.generation.contracts import SamplingConfig, StreamAnchors

DEST = Path("runs/outputs/A53")
SOURCE = (1, 0, 0, 0, 0, 0, 1)
TARGET = (0, 1, 2, 3, 4, 0, 1)
GRID = (1,)


def generate(pipe, scaler, seeds, prompts):
    model = pipe.token_generator
    text = pipe.text_encoder(list(prompts))
    first = text[list(SOURCE)].repeat_interleave(len(seeds), dim=0)
    target = text[list(TARGET)].repeat_interleave(len(seeds), dim=0)
    draws = seeded_sampling_uniforms(seeds, 80, model.cfg.num_codebooks, first.device)
    shared = torch.cat([draws] * len(SOURCE))
    direct = torch.stack(
        list(
            model.stream_token_indices(
                target, 40, SamplingConfig(), shared[:, 40:], StreamAnchors(every=8, context=16)
            )
        ),
        dim=1,
    )
    start = [recover_skeleton(x) for x in decoded_streams(pipe, scaler, direct)]
    reference = None
    for keep in GRID:
        guard()
        policy = StreamAnchors(
            every=8,
            context=16,
            text_at=lambda i: first if i < 40 else target,
            context_at=lambda i: keep if i == 40 else 16,
        )
        tokens = torch.stack(
            list(model.stream_token_indices(first, 80, SamplingConfig(), shared, policy)), dim=1
        )
        if reference is None:
            reference = tokens[:, :40].clone()
        assert torch.equal(reference, tokens[:, :40])
        for i in range(5):
            n = len(seeds)
            ctrl = 5 + SOURCE[i]
            assert torch.equal(reference[i * n : (i + 1) * n], reference[ctrl * n : (ctrl + 1) * n])
        joints = [recover_skeleton(x) for x in decoded_streams(pipe, scaler, tokens)]
        yield keep, start, joints


VARIANTS = (
    (
        "the person remains motionless",
        "someone walks straight ahead",
        "someone runs straight ahead",
        "a person pivots to face the opposite way",
        "someone waves hello with the right hand",
    ),
    (
        "someone stands still without moving",
        "a human walks forwards",
        "a human runs forwards",
        "someone makes a half turn on the spot",
        "the person repeatedly waves their right arm",
    ),
)


def independent(x, i):
    if i == 3:
        across = x[:, 2] - x[:, 1]
        heading = np.unwrap(np.arctan2(across[:, 2], across[:, 0]))
        return abs(np.degrees(heading[-8:].mean() - heading[:8].mean())) >= 90
    wrist = x[:, 21] - x[:, 0]
    return (
        np.count_nonzero(x[:, 21, 1] > x[:, 17, 1]) >= 12
        and np.linalg.norm(np.diff(wrist, axis=0), axis=1).sum() > 1.0
    )


@torch.no_grad()
def run(entry, version, seeds):
    name = entry.name
    args = StudioRequest(config=entry.config, model=entry.key)
    studio = load_studio_config(args)
    app = prepare_studio_request(
        ApplicationBootstrap.from_config(entry.config, device="cuda"), args, studio
    )
    path = Path(parent(entry).ckpt)
    if version == "adapt":
        path = DEST / (name + ".pt")
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == json.loads((DEST / "adapt-result.json").read_text())[name]["sha256"]
        )
    args.ckpt = path
    pipeline = load_inference_pipeline(app, args)
    assert (pipeline.anchor_every, pipeline.anchor_context) == (8, 16)
    scaler = app.create_motion_repository().load_scaler()
    seed_everything(2026, deterministic=True)
    rows = []
    samples = {}
    for offset in range(0, 64, 4):
        batch = seeds[offset : offset + 4]
        variant = offset // 32
        for keep, start, joints in generate(pipeline.generator, scaler, batch, VARIANTS[variant]):
            for i in (0, 1, 3, 4):
                if offset == 0 and version == "adapt":
                    samples[NAMES[i]] = joints[i * 4][76:84].copy()
                for j, seed in enumerate(batch):
                    row = record(start, joints, i, j, 4, seed, keep)
                    if i >= 3:
                        row["check"] = int(
                            independent(joints[i * 4 + j][80:], i)
                            and not independent(joints[20 + j][80:], i)
                        )
                    rows.append(dict(model=name, version=version, variant=variant, **row))
        if offset % 16 == 12:
            print(name, version, offset + 4, flush=True)
    fits = {
        a: {g: fit(args, studio, pipeline, x, g) for g in ("neutral", "male", "female")}
        for a, x in samples.items()
    }
    result = dict(rows=rows, fits=fits)
    (DEST / (name + "-" + version + ".json")).write_text(json.dumps(result))
    return result


if __name__ == "__main__":
    begin()
    models = entries()
    seeds = stream_seeds(240064)[-64:]
    assert len(set(seeds)) == 64 and not set(seeds).intersection(stream_seeds(240000))
    result = [
        run(models["a34-" + n], v, seeds)
        for n in ("mamba", "transformer")
        for v in ("parent", "adapt")
    ]
    (DEST / "evaluate-result.json").write_text(json.dumps(result))
