import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from diagnose import histories, measurements, read_batch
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

from text2motion.generation.contracts import SamplingConfig, StreamAnchors
from text2motion.generation.model.streaming.decoding import sample_step
from text2motion.generation.model.streaming.loop import ReanchorWindow

OUT = Path("runs/outputs/A43")


def continuous(model, history, text, draws):
    anchors = StreamAnchors(every=8, context=16)
    window = ReanchorWindow(anchors)
    for token in history.unbind(1):
        window.record(token)
    logits, step = window.restart(model, 40, anchors, text, False, len(text))
    generated = []
    for i in range(draws.size(1)):
        token = sample_step(model, logits, SamplingConfig(), draws, i)
        generated.append(token)
        if i + 1 == draws.size(1):
            break
        logits = step(token)
    return torch.stack(generated, 1)


def blocks(clip, stop):
    joints = recover_skeleton(clip)
    return {f"v{i}": forward_velocity(joints[k:k+16], 20) if k >= stop else None
            for i,k in enumerate(range(32,112,16))}


def compare(pipe, scaler, source, seeds, name, rows):
    model = pipe.token_generator
    count = len(rows)
    text = pipe.text_encoder(list(CAPTIONS)).repeat_interleave(count, 0)
    draws = seeded_sampling_uniforms(seeds, 40, model.cfg.num_codebooks, text.device).repeat(2, 1, 1, 1)
    for stop, history in source.items():
        guard()
        h = history.repeat(2, 1, 1)
        args = model, h[:, -16:], text, draws[:, (stop-32)//2:]
        a = chunk(*args)
        b = continuous(*args)
        assert torch.equal(a[:, :8], b[:, :8])
        different = (a != b).any(-1).cpu().numpy()
        for mode, new in (("rebuild", a), ("continuous", b)):
            clips = decoded_streams(pipe, scaler, torch.cat((h, new), 1))
            for i, clip in enumerate(clips):
                changed = np.flatnonzero(different[i])
                yield dict(clip=rows[i%count]["clip"], model=name, supplied=stop-32,
                           action="walk" if i >= count else "stand", mode=mode,
                           first_diff=int(changed[0]) if len(changed) else -1,
                           **measurements(clip), **blocks(clip, stop))


@torch.inference_mode()
def main():
    (OUT / (os.environ["A37_TAG"] + ".pid")).write_text(str(os.getpid()))
    torch.set_num_threads(2)
    app, entries, pipes = load()
    scaler = app.create_motion_repository().load_scaler()
    net = pipes[entries[0].name].tokenizer.network
    with (ROOT / "starts.csv").open() as file:
        starts = list(csv.DictReader(file))
    assert len(starts) == len({r["clip"] for r in starts}) == 37
    seeds = stream_seeds(160000+len(starts))[160000:]
    assert seeds == json.loads((OUT.with_name("A42")/"diagnose-result.json").read_text())["seeds"]
    result = []
    for offset in range(0, len(starts), 6):
        rows = starts[offset:offset+6]
        _, x = read_batch(rows)
        source = histories(net, x)
        for name, generator in pipes.items():
            result.extend(compare(generator, scaler, source, seeds[offset:offset+6], name, rows))
        print("completed", offset+len(rows), flush=True)
    assert len(result) == 592
    with (OUT/"measures.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    (OUT/"compare-result.json").write_text(json.dumps(dict(rows=len(result), seeds=seeds)))


if __name__ == "__main__":
    main()
