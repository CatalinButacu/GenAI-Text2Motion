import gc
import hashlib
import json

import numpy as np
import torch
from actions import features, hits
from adapt import DEST, begin
from avatars import fit, recover_skeleton, seeded_sampling_uniforms, stream_seeds
from baseline import ApplicationBootstrap, entries, guard, seed_everything
from probe import yaw

from text2motion.app.requests.serve import StudioRequest
from text2motion.app.stages.serve import (
    load_inference_pipeline,
    load_studio_config,
    prepare_studio_request,
)
from text2motion.generation.contracts import SamplingConfig, StreamAnchors

ACTIONS = ("turn", "walk", "stand")
PROMPTS = (
    (
        "someone pivots on the spot to face the other way",
        "someone walks straight ahead along a line",
        "someone stays motionless facing forward",
        "someone turns around without walking",
        "someone walks straight ahead without turning",
        "someone stands still without changing direction",
    ),
    (
        "the person rotates half a circle in place",
        "the person walks directly ahead on a straight path",
        "the person holds a stationary pose",
        "the person turns to face backwards without taking steps forward",
        "the person walks ahead without changing direction",
        "the person stays in place without rotating",
    ),
)


def score(joints, action):
    f = features(joints)
    target = hits(f)[(3, 1, 0)[action]]
    return dict(angle=yaw(joints), hit=int(target), speed=f["speed"], forward=f["forward"])


@torch.no_grad()
def run(entry, version, seeds):
    guard()
    args = StudioRequest(config=entry.config, model=entry.name + ":a34-heading")
    studio = load_studio_config(args)
    app = prepare_studio_request(
        ApplicationBootstrap.from_config(entry.config, device="cuda"), args, studio
    )

    if version != "A34":
        out = DEST.parent / version
        path = out / (entry.name + ".pt")
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == json.loads((out / "adapt-result.json").read_text())[entry.name]["sha256"]
        )
        args.ckpt = path
    else:
        assert args.ckpt is not None and args.ckpt.samefile(entry.ckpt)
    pipeline = load_inference_pipeline(app, args)
    assert pipeline.decoder.correct_heading
    model = pipeline.generator.token_generator
    seed_everything(2026, deterministic=True)
    rows = []
    samples = {}
    for offset in range(0, len(seeds), 4):
        guard()
        variant = offset // 32
        text = pipeline.generator.text_encoder(list(PROMPTS[variant])).repeat_interleave(4, dim=0)
        draws = seeded_sampling_uniforms(
            seeds[offset : offset + 4], 40, model.cfg.num_codebooks, text.device
        )
        tokens = model.stream_token_indices(
            text, 40, SamplingConfig(), torch.cat([draws] * 6), StreamAnchors(every=8, context=16)
        )
        clips = torch.cat(list(pipeline.decoder.stream_tokens(tokens)), dim=1).cpu().numpy()
        assert len(clips) == 24
        for i, clip in enumerate(clips):
            joints = recover_skeleton(clip)
            action = (i // 4) % 3
            if version == "A56" and offset == 0 and i in (12, 16, 20):
                samples[ACTIONS[action]] = joints[36:44].copy()
            rows.append(
                dict(
                    model=entry.name,
                    version=version,
                    seed=int(seeds[offset + i % 4]),
                    variant=variant,
                    negative=int(i >= 12),
                    action=ACTIONS[action],
                    **score(joints, action),
                )
            )
    fits = [
        dict(model=entry.name, action=a, body=g, cm=fit(args, studio, pipeline, x, g).split()[-2])
        for a, x in samples.items()
        for g in ("neutral", "male", "female")
    ]
    print(
        entry.name,
        version,
        [
            (
                sum(r["hit"] for r in rows if r["negative"] and r["action"] == a),
                round(
                    float(
                        np.mean(
                            [abs(r["angle"]) for r in rows if r["negative"] and r["action"] == a]
                        )
                    ),
                    2,
                ),
            )
            for a in ACTIONS
        ],
        flush=True,
    )
    return dict(rows=rows, fits=fits)


if __name__ == "__main__":
    begin()
    models = entries()
    result = {}
    seeds = stream_seeds(280064)[-64:]
    assert len(set(seeds)) == 64 and not set(seeds).intersection(stream_seeds(280000))
    for name in ("mamba", "transformer"):
        for version in ("A34", "A55", "A56"):
            key = name + "-" + version
            result[key] = run(models["a34-" + name], version, seeds)
            (DEST / (key + ".json")).write_text(json.dumps(result[key]))
            gc.collect()
            torch.cuda.empty_cache()
    (DEST / "evaluate-result.json").write_text(json.dumps(result))
