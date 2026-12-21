import gc
import json
import time
from types import SimpleNamespace
from typing import cast

import numpy as np
import torch
from baseline import OUT, ApplicationBootstrap, begin, entries, guard, seed_everything
from paired import CAPTIONS
from scripts.evaluation.recall_probe import (
    decoded_streams,
    forward_velocity,
    recover_skeleton,
    seeded_sampling_uniforms,
    stream_seeds,
)

from text2motion.app.requests.serve import StudioRequest
from text2motion.app.service.stream import StreamRun, start_stream
from text2motion.app.stages.serve import (
    load_inference_pipeline,
    load_studio_config,
    prepare_studio_request,
)
from text2motion.evaluation.metrics import motion_quality_metrics
from text2motion.generation.contracts import SamplingConfig, StreamAnchors
from text2motion.studio.avatar import SmplxAvatarController
from text2motion.studio.contracts import MotionInferenceClientPort, ViewerHost
from text2motion.studio.live.request_setup import request_settings, reset_fit_buffers
from text2motion.studio.session.state import StudioSession


def score(clip, walk):
    joints = recover_skeleton(clip)
    tail = joints[80:]
    assert len(tail) == 80 and np.isfinite(joints).all()
    velocity = forward_velocity(tail[10:70], 20)
    speed = np.linalg.norm(np.diff(tail[10:70, 0][:, [0, 2]], axis=0), axis=1).mean() * 20
    jerk = np.linalg.norm(np.diff(joints, n=3, axis=0), axis=-1)[77:80].mean() * 100
    skate = motion_quality_metrics(tail, 20)["foot_skate_m_per_s"]
    return dict(
        speed=float(speed),
        forward=float(velocity),
        jerk=float(jerk),
        skate=float(skate),
        success=int(velocity > 0.50 if walk else speed < 0.30),
    )


def paired(pipe, scaler, seeds, context):
    size = len(seeds)
    model = pipe.token_generator
    text = pipe.text_encoder(list(CAPTIONS)).repeat_interleave(size, dim=0)
    first = text[:1].expand_as(text)
    draws = seeded_sampling_uniforms(seeds, 80, model.cfg.num_codebooks, first.device)
    anchors = StreamAnchors(
        every=8,
        context=16,
        text_at=lambda i: first if i < 40 else text,
        context_at=lambda i: context if i == 40 else 16,
    )
    tokens = torch.stack(
        list(
            model.stream_token_indices(
                first, 80, SamplingConfig(), torch.cat((draws, draws)), anchors
            )
        ),
        dim=1,
    )
    assert torch.equal(tokens[:size, :40], tokens[size:, :40])
    clips = decoded_streams(pipe, scaler, tokens)
    rows = [
        dict(seed=seeds[i % size], walk=int(i >= size), **score(clip, i >= size))
        for i, clip in enumerate(clips)
    ]
    return rows, tokens.cpu().numpy()


def fit(args, studio, pipeline, joints, gender):
    state = StudioSession(
        cast(MotionInferenceClientPort, SimpleNamespace(hello=pipeline.hello())),
        studio.fit.model_dir,
        "cpu",
        args,
        None,
        studio,
    )
    state.gender_idx = studio.genders.index(gender)
    state.generating = True
    reset_fit_buffers(state)
    assert request_settings(state, "walk", True) == (0, 1.0, True)
    avatar = SmplxAvatarController(
        cast(ViewerHost, SimpleNamespace(playback_fps=20 * state.upsample)), state
    )
    avatar.fitted_chunk(joints.copy(), len(joints), state.upsample, state.stream_buffers.take)
    vertices, _ = state.stream_buffers.pending_body_chunks[0]
    assert vertices.shape[1:] == (10475, 3) and np.isfinite(vertices).all()
    assert np.max(abs(vertices[-1] - vertices[0])) > 1e-5
    return state.status


def stream(pipeline):
    run = StreamRun(pipeline, True, time.perf_counter())
    steering, tokens = start_stream(
        pipeline,
        run,
        dict(
            prompt="a person waves their right hand",
            steps=0,
            temperature=1.0,
            top_p=0.9,
            cfg_scale=1.0,
        ),
    )

    def limited():
        seq = iter(tokens)
        for i in range(640):
            if i % 80 == 0:
                guard()
                if i:
                    prompt = CAPTIONS[(i // 80) % 2]
                    steering.request(prompt, pipeline.generator.text_encoder([prompt]), i)
            yield next(seq)

    joints = np.concatenate(
        [
            run.recovery(chunk.squeeze(0).cpu().numpy())
            for chunk in pipeline.decoder.stream_tokens(limited())
        ]
    )
    assert len(joints) == 1280 and np.isfinite(joints).all()
    return joints


@torch.no_grad()
def check(entry, pilot, label):
    args = StudioRequest(config=entry.config, model=entry.key)
    studio = load_studio_config(args)
    app = prepare_studio_request(
        ApplicationBootstrap.from_config(entry.config, device="cuda"), args, studio
    )
    assert args.ckpt is not None and args.ckpt.samefile(entry.ckpt)
    if pilot:
        args.ckpt = OUT / (entry.name + "-pilot.pt")
    pipeline = load_inference_pipeline(app, args)
    assert (pipeline.anchor_every, pipeline.anchor_context) == (8, 16)
    seed_everything(2026, deterministic=True)
    joints = stream(pipeline)
    print(label, len(joints), flush=True)
    fits = {
        g: fit(args, studio, pipeline, joints[210:218], g) for g in ("neutral", "male", "female")
    }
    print(label, fits, flush=True)
    scaler = app.create_motion_repository().load_scaler()
    seeds = stream_seeds(210032)[-32:]
    rows = []
    for i in range(0, 32, 8):
        guard()
        rows.extend(paired(pipeline.generator, scaler, seeds[i : i + 8], 16)[0])
    result = dict(
        fits=fits,
        frames=len(joints),
        walk=sum(r["walk"] * r["success"] for r in rows),
        stand=sum((1 - r["walk"]) * r["success"] for r in rows),
    )
    (OUT / (label + "-switch.json")).write_text(json.dumps(rows, default=int))
    print(label, result, flush=True)
    return result


if __name__ == "__main__":
    begin()
    models = entries()
    results = {}
    for version in ("a34", "pilot", "a1"):
        for name in ("mamba", "transformer"):
            key = version + "-" + name
            results[key] = check(models[key.replace("pilot", "a34")], version == "pilot", key)
            gc.collect()
            torch.cuda.empty_cache()
    (OUT / "avatars-result.json").write_text(json.dumps(results, indent=2))
