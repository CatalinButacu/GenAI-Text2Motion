import gc
import hashlib
import json

import numpy as np
import torch
from actions import features, hits
from adapt import DEST, begin, validate
from avatars import fit, recover_skeleton, seeded_sampling_uniforms, stream_seeds
from baseline import ApplicationBootstrap, entries, guard, seed_everything, setup
from probe import yaw

from text2motion.app.requests.serve import StudioRequest
from text2motion.app.stages.serve import (
    load_inference_pipeline,
    load_studio_config,
    prepare_studio_request,
)
from text2motion.generation.contracts import SamplingConfig, StreamAnchors

PROMPTS = (
    (
        "the person pivots in place to face the opposite direction",
        "someone walks forward along a straight path",
        "the person stands still without turning",
    ),
    (
        "someone turns halfway around while staying on the same spot",
        "a person walks directly ahead without turning",
        "someone stands motionless facing forward",
    ),
)


def score(joints, action):
    f = features(joints)
    target = hits(f)[(3, 1, 0)[action]]
    return dict(angle=yaw(joints), hit=int(target), speed=f["speed"], forward=f["forward"])


@torch.no_grad()
def run(entry, version, seeds, prompts=PROMPTS, names=("turn", "walk", "stand")):
    guard()
    args = StudioRequest(config=entry.config, model=entry.name + ":a34-heading")
    studio = load_studio_config(args)
    app = prepare_studio_request(
        ApplicationBootstrap.from_config(entry.config, device="cuda"), args, studio
    )
    if version == "adapt":
        path = DEST / (entry.name + ".pt")
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == json.loads((DEST / "adapt-result.json").read_text())[entry.name]["sha256"]
        )
        args.ckpt = path
    else:
        assert args.ckpt is not None and args.ckpt.samefile(entry.ckpt)
    pipeline = load_inference_pipeline(app, args)
    assert pipeline.decoder.correct_heading
    model = pipeline.generator.token_generator
    seed_everything(2026, deterministic=True)
    rows = []
    samples = []
    for offset in range(0, len(seeds), 4):
        guard()
        variant = offset // 32
        text = pipeline.generator.text_encoder(list(prompts[variant])).repeat_interleave(4, dim=0)
        draws = seeded_sampling_uniforms(
            seeds[offset : offset + 4], 40, model.cfg.num_codebooks, text.device
        )
        tokens = model.stream_token_indices(
            text, 40, SamplingConfig(), torch.cat([draws] * 3), StreamAnchors(every=8, context=16)
        )
        clips = torch.cat(list(pipeline.decoder.stream_tokens(tokens)), dim=1).cpu().numpy()
        assert len(clips) == 12
        for i, clip in enumerate(clips):
            joints = recover_skeleton(clip)
            action = i // 4
            if prompts is PROMPTS and version == "adapt" and offset == 0 and i % 4 == 0:
                samples.append(joints[36:44].copy())
            rows.append(
                dict(
                    model=entry.name,
                    version=version,
                    seed=int(seeds[offset + i % 4]),
                    variant=variant,
                    action=names[action],
                    **score(joints, action if prompts is PROMPTS else 1),
                )
            )
    fits = [
        dict(model=entry.name, action=a, body=g, cm=fit(args, studio, pipeline, x, g).split()[-2])
        for a, x in zip(("turn", "walk", "stand") if samples else (), samples, strict=True)
        for g in ("neutral", "male", "female")
    ]
    print(
        entry.name,
        version,
        [
            (
                sum(r["hit"] for r in rows if r["action"] == a),
                round(np.mean([abs(r["angle"]) for r in rows if r["action"] == a]), 2),
            )
            for a in names
        ],
        flush=True,
    )
    return dict(rows=rows, fits=fits)


def parent_validation(entry):
    _, pipe, evaluator = setup(entry)
    return validate(pipe, evaluator)


if __name__ == "__main__":
    begin()
    models = entries()
    result = {}
    seeds = stream_seeds(260064)[-64:]
    assert len(set(seeds)) == 64 and not set(seeds).intersection(stream_seeds(260000))
    for name in ("mamba", "transformer"):
        entry = models["a34-" + name]
        for version in ("parent", "adapt"):
            key = name + "-" + version
            result[key] = run(entry, version, seeds)
            (DEST / (key + ".json")).write_text(json.dumps(result[key]))
            gc.collect()
            torch.cuda.empty_cache()
    for name in ("mamba", "transformer"):
        result[name] = parent_validation(models["a34-" + name])
        (DEST / (name + "-parent-validation.json")).write_text(json.dumps(result[name]))
        gc.collect()
        torch.cuda.empty_cache()
    (DEST / "evaluate-result.json").write_text(json.dumps(result))
