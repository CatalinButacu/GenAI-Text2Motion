import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from scripts.evaluation.recall_probe import decoded_streams, seeded_sampling_uniforms, stream_seeds
from sweep import OUT, score
from train import CAPTIONS, guard, load

from text2motion.generation.contracts import Backbone, SamplingConfig, StreamAnchors
from text2motion.generation.model.streaming.decoding import sample_step
from text2motion.generation.model.streaming.loop import ReanchorWindow


def respond(pipe, history, text, draws, keep):
    model = pipe.token_generator
    anchors = StreamAnchors(every=8, context=16, context_at=lambda i: keep if i == 40 else 16)
    window = ReanchorWindow(anchors)
    for token in history.unbind(1):
        window.record(token)
    logits, step = window.restart(model, 40, anchors, text, False, len(text))
    generated = []
    for index in range(40, 80):
        token = sample_step(model, logits, SamplingConfig(), draws, index)
        generated.append(token)
        if index == 79:
            break
        if window.record(token):
            logits, step = window.restart(model, index+1, anchors, text, False, len(text))
        else:
            logits = step(token)
    return torch.cat((history, torch.stack(generated, dim=1)), dim=1)


def paired(original, pilot, scaler, seeds, name, offset):
    model = original.token_generator
    size = len(seeds)
    text = original.text_encoder(list(CAPTIONS)).repeat_interleave(size, dim=0)
    torch.testing.assert_close(text, pilot.text_encoder(list(CAPTIONS)).repeat_interleave(size, dim=0))
    draws = seeded_sampling_uniforms(seeds, 80, model.cfg.num_codebooks, text.device).repeat(2, 1, 1, 1)
    first = text[:1].expand_as(text)
    anchors = StreamAnchors(every=8, context=16, text_at=lambda i: first if i < 40 else text)
    reference = torch.stack(list(model.stream_token_indices(first, 80, SamplingConfig(), draws, anchors)), 1)
    history = reference[:, :40].contiguous()
    assert torch.equal(history[:size], history[size:])
    rows = []
    for label, pipe in (("original", original), ("adapted", pilot)):
        for keep in (16, 8, 4, 2):
            guard()
            tokens = respond(pipe, history, text, draws, keep)
            if label == "original" and keep == 16:
                assert torch.equal(tokens, reference)
            np.save(OUT / f"held-{name}-{label}-{keep}-{offset}.npy", tokens.cpu().numpy())
            for i, clip in enumerate(decoded_streams(pipe, scaler, tokens)):
                rows.append(dict(model=name, weights=label, context=keep, seed=seeds[i % size],
                                 walk=int(i >= size), **score(clip, i >= size)))
    return rows


@torch.inference_mode()
def main():
    (OUT / (os.environ["A37_TAG"] + ".pid")).write_text(str(os.getpid()))
    torch.set_num_threads(2)
    app, entries, pipes = load()
    scaler = app.create_motion_repository().load_scaler()
    seeds = stream_seeds(140032)[-32:]
    rows = []
    for entry in entries:
        name = entry.name
        pipe = pipes.pop(name)
        pilot = app.models.load_text_to_motion_generator(
            Backbone(name), OUT / f"{name}-pilot.pt", pipe.tokenizer, Path(entry.tokenizer_ckpt)
        ).eval()
        for start in range(0, 32, 8):
            rows.extend(paired(pipe, pilot, scaler, seeds[start:start+8], name, start))
            print(name, start+8, flush=True)
        del pipe, pilot
    assert len(rows) == 1024
    with (OUT / "held.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "verify-result.json").write_text(json.dumps({"rows":len(rows)}))


if __name__ == "__main__":
    main()
