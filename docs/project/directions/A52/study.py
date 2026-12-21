import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from actions import NAMES, PROMPTS, features, hits
from avatars import decoded_streams, fit, recover_skeleton, seeded_sampling_uniforms, stream_seeds
from baseline import OUT, ApplicationBootstrap, entries, guard, seed_everything

from text2motion.app.requests.serve import StudioRequest
from text2motion.app.stages.serve import (
    load_inference_pipeline,
    load_studio_config,
    prepare_studio_request,
)
from text2motion.evaluation.metrics import motion_quality_metrics
from text2motion.generation.contracts import SamplingConfig, StreamAnchors

DEST = Path("runs/outputs/A52")
SOURCE = (1, 0, 0, 0, 0, 0, 1)
TARGET = (0, 1, 2, 3, 4, 0, 1)
GRID = (0, 1, 16)


def generate(pipe, scaler, seeds):
    model = pipe.token_generator
    text = pipe.text_encoder(list(PROMPTS))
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


def record(start, joints, i, j, n, seed, keep):
    idx = i * n + j
    ctrl = (5 + SOURCE[i]) * n + j
    x = joints[idx]
    direct = hits(features(start[idx]))[i]
    direct_control = hits(features(start[ctrl]))[i]
    target = features(x[80:])
    switched = hits(target)[i]
    unchanged = hits(features(joints[ctrl][80:]))[i]
    source = hits(features(x[:80]))[SOURCE[i]]
    jerk = np.linalg.norm(np.diff(x, n=3, axis=0), axis=-1)[77:80].mean() * 100
    skate = motion_quality_metrics(x[80:], 20)["foot_skate_m_per_s"]
    return dict(
        seed=int(seed),
        action=NAMES[i],
        context=keep,
        direct=int(direct),
        direct_control=int(direct_control),
        start=int(direct and not direct_control),
        source=int(source),
        target=int(switched),
        control=int(unchanged),
        response=int(switched and not unchanged),
        transition=int(source and switched and not unchanged),
        jerk=float(jerk),
        skate=float(skate),
        **target,
    )


@torch.no_grad()
def run(entry, seeds):
    name = entry.name
    args = StudioRequest(config=entry.config, model=entry.key)
    studio = load_studio_config(args)
    app = prepare_studio_request(
        ApplicationBootstrap.from_config(entry.config, device="cuda"), args, studio
    )
    path = OUT / (name + "-pilot.pt")
    args.ckpt = path
    with Path("docs/project/directions/A50/results.csv").open() as f:
        digest = next(r["sha256"] for r in csv.DictReader(f) if r["system"] == "pilot-" + name)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    pipeline = load_inference_pipeline(app, args)
    assert (pipeline.anchor_every, pipeline.anchor_context) == (8, 16)
    scaler = app.create_motion_repository().load_scaler()
    seed_everything(2026, deterministic=True)
    rows = []
    samples = {}
    for offset in range(0, len(seeds), 4):
        batch = seeds[offset : offset + 4]
        for keep, start, joints in generate(pipeline.generator, scaler, batch):
            for i, action in enumerate(NAMES):
                if keep == 1 and offset == 0:
                    samples[action] = joints[i * len(batch)][76:84].copy()
                for j, seed in enumerate(batch):
                    rows.append(record(start, joints, i, j, len(batch), seed, keep))
        print(name, offset + len(batch), flush=True)
    fits = {
        a: {g: fit(args, studio, pipeline, x, g) for g in ("neutral", "male", "female")}
        for a, x in samples.items()
    }
    result = dict(rows=rows, fits=fits)
    (DEST / (name + ".json")).write_text(json.dumps(result))
    return result


if __name__ == "__main__":
    (DEST / (os.environ["A52_TAG"] + ".pid")).write_text(str(os.getpid()))
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.74)
    guard()
    seeds = stream_seeds(230064)[-64:]
    assert len(set(seeds)) == 64 and not set(seeds).intersection(stream_seeds(230000))
    models = entries()
    result = {name: run(models["a34-" + name], seeds) for name in ("mamba", "transformer")}
    (DEST / "study-result.json").write_text(json.dumps(result))
