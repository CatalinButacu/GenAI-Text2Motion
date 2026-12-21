import csv
import json
import os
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
from text2motion.generation.contracts import Backbone, SamplingConfig, StreamAnchors

OUT = Path("runs/outputs/A40")


def score(clip, walk):
    joints = recover_skeleton(clip)
    tail = joints[80:]
    assert len(tail) == 80 and np.isfinite(joints).all()
    velocity = forward_velocity(tail[10:70], 20)
    speed = np.linalg.norm(np.diff(tail[10:70, 0][:, [0, 2]], axis=0), axis=1).mean() * 20
    jerk = np.linalg.norm(np.diff(joints, n=3, axis=0), axis=-1)[77:80].mean() * 100
    skate = motion_quality_metrics(tail, 20)["foot_skate_m_per_s"]
    return dict(speed=float(speed), forward=float(velocity), jerk=float(jerk), skate=float(skate),
                success=int(velocity > .50 if walk else speed < .30))


def paired(pipe, scaler, seeds, context):
    size = len(seeds)
    model = pipe.token_generator
    text = pipe.text_encoder(list(CAPTIONS)).repeat_interleave(size, dim=0)
    first = text[:1].expand_as(text)
    draws = seeded_sampling_uniforms(seeds, 80, model.cfg.num_codebooks, first.device)
    anchors = StreamAnchors(every=8, context=16, text_at=lambda i: first if i < 40 else text,
                            context_at=lambda i: context if i == 40 else 16)
    tokens = torch.stack(list(model.stream_token_indices(
        first, 80, SamplingConfig(), torch.cat((draws, draws)), anchors
    )), dim=1)
    assert torch.equal(tokens[:size, :40], tokens[size:, :40])
    clips = decoded_streams(pipe, scaler, tokens)
    rows = [dict(seed=seeds[i % size], walk=int(i >= size), **score(clip, i >= size))
            for i, clip in enumerate(clips)]
    return rows, tokens.cpu().numpy()


def compare(pipe, scaler, name):
    seeds = stream_seeds(130032)[-32:]
    summaries = {}
    all_rows = []
    histories = {}
    for context in (16, 8, 4, 2):
        rows = []
        for offset in range(0, len(seeds), 8):
            guard()
            batch, tokens = paired(pipe, scaler, seeds[offset:offset+8], context)
            if context == 16:
                histories[offset] = tokens[:, :40]
            else:
                np.testing.assert_array_equal(histories[offset], tokens[:, :40])
            np.save(OUT / f"{name}-{context}-{offset}.npy", tokens)
            rows.extend(dict(context=context, **row) for row in batch)
        stats = {k:float(np.mean([r[k] for r in rows])) for k in ("jerk","skate")}
        for walk, action in enumerate(("stand","walk")):
            stats[action] = sum(r["success"] for r in rows if r["walk"] == walk)
        summaries[context] = stats
        print(name, context, stats, flush=True)
        all_rows.extend(rows)
    with (OUT / f"{name}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    return summaries


@torch.inference_mode()
def main():
    (OUT / (os.environ["A37_TAG"] + ".pid")).write_text(str(os.getpid()))
    torch.set_num_threads(2)
    app, entries, pipes = load()
    scaler = app.create_motion_repository().load_scaler()
    results = {}
    for entry in entries:
        name = entry.name
        pipe = pipes.pop(name)

        results[name] = compare(pipe, scaler, name)
        pilot = app.models.load_text_to_motion_generator(
            Backbone(name), OUT.with_name("A39") / f"{name}-pilot.pt", pipe.tokenizer, Path(entry.tokenizer_ckpt)
        ).eval()
        results[name+"-pilot"] = compare(pilot, scaler, name+"-pilot")
        del pipe, pilot
    (OUT / "sweep-result.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
