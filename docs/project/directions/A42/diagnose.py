import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from probe import chunk
from scripts.evaluation.recall_probe import (
    decoded_streams,
    forward_velocity,
    recover_skeleton,
    seeded_sampling_uniforms,
    stream_seeds,
)
from starts import ROOT
from train import CAPTIONS, guard, load

from data import VIEW

OUT = Path("runs/outputs/A42")


def prefix(x, stop):
    observed = x[:, :stop].clone()
    observed[:, -1] = observed[:, -2]
    return observed


def measurements(clip):
    joints = recover_skeleton(clip)
    assert len(joints) == 112 and np.isfinite(joints).all()
    tail = joints[48:]
    speed = np.linalg.norm(np.diff(tail[:, 0][:, [0, 2]], axis=0), axis=1).mean()*20
    return dict(onset=forward_velocity(joints[32:48], 20), forward=forward_velocity(tail, 20), speed=float(speed))


def read_batch(rows):
    raw = []
    for r in rows:
        k = int(r["cut"])
        x = np.load(VIEW / "new_joint_vecs" / (r["clip"]+".npy"))
        raw.append(x[k-32:k+80])
    norm = (np.stack(raw)-np.load(VIEW/"Mean.npy"))/np.load(VIEW/"Std.npy")
    return raw, torch.tensor(norm, device="cuda", dtype=torch.float32)


def histories(net, x):
    result = {}
    for stop in (32, 48):
        tokens = net.encode(prefix(x, stop)).long()
        changed = x.clone()
        changed[:, stop-1:] = 0
        assert torch.equal(tokens, net.encode(prefix(changed, stop)).long())
        assert tokens.shape[1] == stop//2
        result[stop] = tokens
    return result


def generate(pipe, scaler, source, seeds, name, rows, result):
    model = pipe.token_generator
    count = len(rows)
    text = pipe.text_encoder(list(CAPTIONS)).repeat_interleave(count, 0)
    draws = seeded_sampling_uniforms(seeds, 40, model.cfg.num_codebooks, text.device).repeat(2, 1, 1, 1)
    for stop, history in source.items():
        guard()
        h = history.repeat(2, 1, 1)
        new = chunk(model, h[:, -16:], text, draws[:, (stop-32)//2:])
        assert new.shape[1] == (112-stop)//2
        tokens = torch.cat((h, new), 1)
        clips = decoded_streams(pipe, scaler, tokens)
        for i, clip in enumerate(clips):
            result.append(dict(clip=rows[i%count]["clip"], model=name, supplied=stop-32,
                               action="walk" if i >= count else "stand", **measurements(clip)))


@torch.inference_mode()
def main():
    (OUT / (os.environ["A37_TAG"] + ".pid")).write_text(str(os.getpid()))
    torch.set_num_threads(2)
    app, entries, pipes = load()
    scaler = app.create_motion_repository().load_scaler()
    pipe = pipes[entries[0].name]
    net = pipe.tokenizer.network
    with (ROOT / "starts.csv").open() as file:
        starts = list(csv.DictReader(file))
    assert len(starts) == len({r["clip"] for r in starts}) == 37
    seeds = stream_seeds(160000+len(starts))[160000:]
    result = []
    for offset in range(0, len(starts), 6):
        rows = starts[offset:offset+6]
        raw, x = read_batch(rows)
        full = net.encode(x).long()
        assert full.shape[1] == 56
        decoded = decoded_streams(pipe, scaler, full)
        source = histories(net, x)
        for i, row in enumerate(rows):
            for label, clip in (("raw",raw[i]), ("reconstructed",decoded[i])):
                stats = measurements(clip)
                if label == "raw":
                    assert abs(stats["forward"]-float(row["later"])) < 1e-5
                result.append(dict(clip=row["clip"], model=label, supplied=0, action="walk", **stats))
        for name, generator in pipes.items():
            generate(generator, scaler, source, seeds[offset:offset+6], name, rows, result)
        print("completed", offset+len(rows), flush=True)
    assert len(result) == 370
    with (OUT/"measures.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    (OUT/"diagnose-result.json").write_text(json.dumps(dict(rows=len(result), seeds=seeds)))


if __name__ == "__main__":
    main()
