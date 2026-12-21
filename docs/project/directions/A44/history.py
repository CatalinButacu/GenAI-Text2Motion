import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from diagnose import measurements, prefix, read_batch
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

OUT = Path("runs/outputs/A44")


def predict(model, real, text, draws):
    active = {}
    for block in range(5):
        guard()
        u = draws[:, block*8:(block+1)*8]
        history = real[block]
        new = chunk(model, history, text, u)
        yield block, "refreshed", history, new
        for arm, start in (("free", 0), ("onset", 1)):
            if block < start:
                continue
            h = history if block == start else active[arm]
            proposal = new if block == start else chunk(model, h, text, u)
            active[arm] = torch.cat((h, proposal), 1)[:, -16:]
            yield block, arm, h, proposal


def encode(net, x):
    source = {}
    for block in range(5):
        stop = 32 + 16*block
        tokens = net.encode(prefix(x, stop)).long()
        altered = x.clone()
        altered[:, stop-1:] = 0
        assert torch.equal(tokens, net.encode(prefix(altered, stop)).long())
        assert tokens.size(1) == stop//2
        source[block] = tokens.repeat(2, 1, 1)
    return source


def compare(name, pipe, scaler, source, seeds, rows, raw, baseline):
    n = len(rows)
    model = pipe.token_generator
    text = pipe.text_encoder(list(CAPTIONS)).repeat_interleave(n, 0)
    draws = seeded_sampling_uniforms(seeds, 40, model.cfg.num_codebooks, text.device).repeat(2, 1, 1, 1)
    real = {b:t[:, -16:] for b,t in source.items()}
    recorded = [recover_skeleton(x) for x in raw]
    replay = {"free":source[0], "onset":source[1]}
    for block, arm, h, new in predict(model, real, text, draws):
        assert h.shape[1] == 16 and new.shape[1] == 8
        if arm in replay:
            assert torch.equal(h, replay[arm][:, -16:])
            replay[arm] = torch.cat((replay[arm], new), 1)
        clips = decoded_streams(pipe, scaler, torch.cat((h, new), 1))
        k = 32+block*16
        for i, clip in enumerate(clips):
            tail = recover_skeleton(clip)[32:]
            assert len(tail) == 16 and np.isfinite(tail).all()
            speed = np.linalg.norm(np.diff(tail[:, 0][:, [0,2]], axis=0), axis=1).mean()*20
            yield dict(clip=rows[i%n]["clip"], model=name, block=block, arm=arm,
                       action="walk" if i>=n else "stand", forward=forward_velocity(tail,20),
                       speed=float(speed), actual=forward_velocity(recorded[i%n][k:k+16],20))
    for arm, tokens in replay.items():
        for i, clip in enumerate(decoded_streams(pipe, scaler, tokens)):
            key = rows[i%n]["clip"], name, "0" if arm=="free" else "16", "walk" if i>=n else "stand"
            for metric, value in measurements(clip).items():
                assert abs(float(baseline[key][metric])-value)<1e-5, (key,metric,value)


@torch.inference_mode()
def main():
    (OUT / (os.environ["A37_TAG"] + ".pid")).write_text(str(os.getpid()))
    torch.set_num_threads(2)
    app, entries, pipes = load()
    scaler = app.create_motion_repository().load_scaler()
    net = pipes[entries[0].name].tokenizer.network
    with (ROOT / "starts.csv").open() as file:
        starts = list(csv.DictReader(file))
    with (OUT.with_name("A43")/"measures.csv").open() as file:
        baseline = {(r["clip"],r["model"],r["supplied"],r["action"]):r for r in csv.DictReader(file) if r["mode"]=="rebuild"}
    assert len(baseline)==296 and len(starts)==37
    seeds = stream_seeds(160037)[160000:]
    assert seeds == json.loads((OUT.with_name("A43")/"compare-result.json").read_text())["seeds"]
    result = []
    for offset in range(0, len(starts), 6):
        rows = starts[offset:offset+6]
        raw, x = read_batch(rows)
        source = encode(net, x)
        for name, generator in pipes.items():
            result.extend(compare(name, generator, scaler, source, seeds[offset:offset+6], rows, raw, baseline))
        print("replayed", offset+len(rows), flush=True)
    assert len(result) == 2072
    with (OUT/"measures.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    (OUT/"history-result.json").write_text(json.dumps(dict(rows=len(result), seeds=seeds)))


if __name__ == "__main__":
    main()
