import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from scripts.evaluation.recall_probe import (
    decoded_streams,
    forward_velocity,
    recover_skeleton,
    seeded_sampling_uniforms,
    stream_seeds,
)
from train import CAPTIONS, guard, load

from text2motion.evaluation.metrics import motion_quality_metrics
from text2motion.generation.contracts import SamplingConfig, StreamAnchors
from text2motion.generation.model.streaming.decoding import sample_step
from text2motion.generation.model.streaming.loop import ReanchorWindow

OUT = Path("runs/outputs/A41/complete")
SETS = (16, 4)


def chunk(model, history, text, draws):
    anchors = StreamAnchors(every=8, context=16)
    window = ReanchorWindow(anchors)
    for token in history.unbind(1):
        window.record(token)
    logits, step = window.restart(model, 40, anchors, text, False, len(text))
    generated = []
    for i in range(draws.size(1)):
        token = sample_step(model, logits, SamplingConfig(), draws, i)
        generated.append(token)
        if i+1 == draws.size(1):
            break
        if window.record(token):
            logits, step = window.restart(model, i+41, anchors, text, False, len(text))
        else:
            logits = step(token)
    return torch.stack(generated, 1)


def features(clip, cut):
    joints = recover_skeleton(clip)
    tail = joints[cut:]
    velocity = np.diff(tail[:, 0][:, [0, 2]], axis=0)
    speed = np.linalg.norm(velocity, axis=1).mean() * 20
    jerk = np.linalg.norm(np.diff(joints, n=3, axis=0), axis=-1)[cut-3:cut].mean() * 100
    skate = motion_quality_metrics(tail, 20)["foot_skate_m_per_s"]
    return joints, float(speed), float(jerk), float(skate)


def rank(pipe, scaler, history, proposals, actions):
    inputs = torch.cat((history[:, -8:], proposals[:, :8]), 1)
    scores = []
    for clip, walk in zip(decoded_streams(pipe, scaler, inputs), actions, strict=True):
        joints, speed, jerk, skate = features(clip, 16)
        response = min(.8, forward_velocity(joints[16:], 20)) if walk else -speed
        scores.append(response - .35 * jerk - .5 * skate)
    assert np.isfinite(scores).all()
    return np.array(scores).reshape(-1, 4)


def outcome(clip, walk):
    joints, _, jerk, skate = features(clip, 80)
    tail = joints[96:]
    assert len(tail) == 64 and np.isfinite(joints).all()
    speed = np.linalg.norm(np.diff(tail[:, 0][:, [0, 2]], axis=0), axis=1).mean() * 20
    forward = forward_velocity(tail, 20)
    return dict(speed=float(speed), forward=float(forward), jerk=jerk, skate=skate,
                success=int(forward > .50 if walk else speed < .30))


def timing(pipe, scaler, history, text, draws, keep):
    times = []
    for i in range(13):
        guard()
        h, t, u = history[:4], text[:4], draws[:4]
        torch.cuda.synchronize()
        start = time.perf_counter()
        proposed = chunk(pipe.token_generator, h[:, -keep:], t, u[:, :8])
        rank(pipe, scaler, h, proposed, [True]*4).argmax(1)
        torch.cuda.synchronize()
        if i:
            times.append((time.perf_counter()-start)*1000)
    return times


def batch(pipe, scaler, name, seeds, offset, times):
    model = pipe.token_generator
    enc = pipe.text_encoder(list(CAPTIONS))
    first = enc[:1].expand(len(seeds), -1, -1)
    u = seeded_sampling_uniforms(seeds, 80, model.cfg.num_codebooks, first.device)
    history = torch.stack(list(model.stream_token_indices(
        first, 40, SamplingConfig(), u[:, :40], StreamAnchors(every=8, context=16)
    )), 1)
    ids = [seed for seed in seeds for _ in range(4)]
    others = [(seed + 100003 * (i % 4)) % (2**32) for i, seed in enumerate(ids)]
    draws = seeded_sampling_uniforms(others, 80, model.cfg.num_codebooks, first.device)[:, 40:48]
    draws = draws.repeat(2, 1, 1, 1)
    suffix = u[:, 48:].repeat_interleave(4, 0).repeat(2, 1, 1, 1)
    h = history.repeat_interleave(4, 0).repeat(2, 1, 1)
    text = enc.repeat_interleave(len(ids), 0)
    actions = [0]*len(ids) + [1]*len(ids)
    rows = []
    for keep in SETS:
        guard()
        if offset == 0:
            times[str(keep)] = timing(pipe, scaler, h, text[len(ids):], draws, keep)
        proposal = chunk(model, h[:, -keep:], text, draws)
        scores = rank(pipe, scaler, h, proposal, actions)
        winners = scores.argmax(1).copy()
        tag = OUT / f"{name}-{keep}-{offset}"
        np.save(str(tag)+"-choice.npy", winners)
        context = torch.cat((h[:, -keep:], proposal), 1)[:, -16:]
        tail = chunk(model, context, text, suffix)
        continuation = torch.cat((proposal, tail), 1)
        if offset == 0:
            shuffled = torch.cat((proposal, tail.flip(0)), 1)
            np.testing.assert_array_equal(scores, rank(pipe, scaler, h, shuffled, actions))
        tokens = torch.cat((h, continuation), 1)
        np.save(str(tag)+"-tokens.npy", tokens.cpu().numpy())
        for i, clip in enumerate(decoded_streams(pipe, scaler, tokens)):
            rows.append(dict(model=name, keep=keep, seed=ids[i % len(ids)], walk=actions[i],
                             candidate=i%4, chosen=int(winners[i//4] == i%4),
                             rank=float(scores.flat[i]), **outcome(clip, actions[i])))
    return rows


@torch.inference_mode()
def main():
    (OUT / (os.environ["A37_TAG"] + ".pid")).write_text(str(os.getpid()))
    torch.set_num_threads(2)
    app, entries, pipes = load()
    scaler = app.create_motion_repository().load_scaler()
    seeds = stream_seeds(150032)[-32:]
    times = {}
    for entry in entries:
        name = entry.name
        times[name] = {}
        rows = []
        for i in range(0, 32, 2):
            rows.extend(batch(pipes[name], scaler, name, seeds[i:i+2], i, times[name]))
            print(name, i+2, flush=True)
        assert len(rows) == 512
        with (OUT / f"{name}.csv").open("x", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (OUT / "probe-result.json").write_text(json.dumps(times, indent=2))


if __name__ == "__main__":
    main()
