import json

import numpy as np
import q4_v2 as probe
import torch
from switch import CUE, OUT, quality

LENGTHS = (0, 2, 4, 8, 16, 40)
ORDERS = ("both", "last", "first")


def respond(model, old, motion, new, draws, length, order):
    backbone = model.backbone
    if not length and order != "both":
        return probe.standalone(model, new, draws)[0]
    if order == "last":
        hidden = None
        state = backbone.init_state(len(new), new.device)
    else:
        prefix = old if order == "both" else new
        hidden, state = probe.live.inject(backbone, None, prefix, prefix[:, :0])
    for token in motion[:, motion.size(1) - length:].unbind(1):
        hidden, state = backbone.step(token, state)
    if order != "first":
        hidden, state = probe.live.inject(backbone, state, new, None)
    assert hidden is not None
    return probe.generate(model, hidden, state, draws)[0]


def measure(pipe, resources, batch):
    model = pipe.token_generator
    seeds = batch["seeds"].tolist()
    history = torch.as_tensor(batch["history"], device="cuda")
    draws = probe.live.seeded_sampling_uniforms(seeds, 80, model.cfg.num_codebooks, "cuda")
    old = probe.prefixes(pipe, [probe.live.FILLER] * len(seeds))
    motion = model.embed_motion_tokens(history)
    texts = [probe.prefixes(pipe, [caption] * len(seeds)) for caption in (CUE.a, CUE.b)]
    rows, outputs = [], []
    for order in ORDERS:
        for length in LENGTHS:
            probe.guard()
            tokens = [respond(model, old, motion, text, draws[:, 40:], length, order) for text in texts]
            array = torch.stack(tokens, 1).cpu().numpy()
            if order == "both" and length == 40:
                np.testing.assert_array_equal(array, batch["tokens"][:, (0, 2)])
            if order != "both" and length == 0:
                np.testing.assert_array_equal(array, batch["tokens"][:, (1, 3)])
            rows.append(np.stack([quality(pipe, resources, history, t) for t in tokens], axis=1))
            outputs.append(array)
    return np.stack(rows), np.stack(outputs)


@torch.no_grad()
def main():
    assert not list(OUT.glob("history-*.npz"))
    resources, pipes = probe.load()
    results = {}
    for name in probe.MODELS:
        scores = []
        for start in range(0, 32, 8):
            with np.load(OUT / f"{name}-frozen-{start}.npz") as batch:
                rows, outputs = measure(pipes[name], resources, batch)
                assert np.isfinite(rows).all()
                with (OUT / f"history-{name}-{start}.npz").open("xb") as file:
                    np.savez_compressed(file, seeds=batch["seeds"], orders=ORDERS, lengths=LENGTHS,
                                        scores=rows, tokens=outputs)
            scores.append(rows)
            probe.log(name, start + 8)
        values = np.concatenate(scores, axis=1)
        results[name] = probe.strict(values[..., 0], CUE).sum(1).reshape(3, 6).tolist()
    with (OUT / "history-result.json").open("x") as file:
        json.dump(results, file, indent=2)
    probe.log("complete", results)


if __name__ == "__main__":
    main()
