import time

import torch
from train import CAPTIONS

from text2motion.app.requests.serve import StudioRequest
from text2motion.app.service.stream import StreamRun, start_stream
from text2motion.app.stages.inference_pipeline import (
    build_decoder,
    build_loaded_pipeline,
    resolve_max_steps,
)
from text2motion.app.stages.serve import load_studio_config, prepare_studio_request
from text2motion.studio.session.model_registry import live_step_budget, resolve_step_budget


def smoke(app, entry, pipe):
    args = StudioRequest(config=entry.config, model=entry.name)
    studio = load_studio_config(args)
    app = prepare_studio_request(app, args, studio)
    assert args.ckpt is not None and args.tokenizer_ckpt is not None
    assert args.ckpt.samefile(entry.ckpt) and args.tokenizer_ckpt.samefile(entry.tokenizer_ckpt)
    decoder = build_decoder(app, pipe.tokenizer)
    pipeline = build_loaded_pipeline(app, args, pipe, decoder, resolve_max_steps(app, pipe))
    steps = live_step_budget(resolve_step_budget(args, pipeline.downsample, pipeline.max_steps), studio.live.steps)
    assert (steps, pipeline.anchor_every, pipeline.anchor_context, pipeline.downsample) == (0, 8, 16, 2)
    run = StreamRun(pipeline, True, time.perf_counter())
    request = dict(prompt=CAPTIONS[0], steps=steps, temperature=1., top_p=.9, cfg_scale=1.)
    steering, tokens = start_stream(pipeline, run, request)
    seq = iter(tokens)
    samples = [next(seq) for _ in range(21)]
    response = steering.request(CAPTIONS[1], pipe.text_encoder([CAPTIONS[1]]), 21)
    assert response["switch_token"] == 24
    samples.extend(next(seq) for _ in range(11))
    motion = pipe.tokenizer.network.decode(torch.stack(samples, dim=1))
    assert motion.shape[1] == 64 and torch.isfinite(motion).all()
    print("studio", entry.name, response, motion.shape, flush=True)
