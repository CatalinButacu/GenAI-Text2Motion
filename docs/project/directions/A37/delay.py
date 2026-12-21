import hashlib
import json
from pathlib import Path

import numpy as np
import q4_v2 as probe
import torch
from late import answer

DELAYS = (4, 10, 30, 60, 120, 300, 594, 600)
CONDITIONS = ("standing", "mixed")


def build_motif(opening, neutral, condition):
    motif = neutral.clone()
    if condition == "mixed":
        for start in (0, 20):
            walk = opening[::2, start:start + 12]
            motif[:, start:start + 12] = walk.repeat_interleave(2, 0)
    assert torch.equal(motif[::2], motif[1::2])
    return motif


def trace(pipe, resources, seeds, condition, previous, late):
    cue = probe.DESIGNS[0]
    opening, _, state, neutral, filler, _, draws = probe.group_inputs(pipe, cue, seeds)
    np.testing.assert_array_equal(opening.cpu().numpy(), previous["opening"])
    np.testing.assert_array_equal(neutral.cpu().numpy(), previous["motif"])
    motif = build_motif(opening, neutral, condition)
    model = pipe.token_generator
    direct = probe.prefixes(pipe, [cue.a, cue.b] * len(seeds))
    fresh = probe.standalone(model, direct, draws)[0]
    baseline = probe.score(pipe, resources, cue, neutral[:, :0], fresh)
    _, state = probe.live.inject(model.backbone, state, filler, None)
    embedded = model.embed_motion_tokens(motif)
    scores, tokens = [], []
    for step in range(1, DELAYS[-1] * 10 + 1):
        if step % 100 == 0:
            probe.guard()
        _, state = model.backbone.step(embedded[:, (step - 1) % probe.OPEN], state)
        if step % 10 or step // 10 not in DELAYS:
            continue
        end = (step - 1) % probe.OPEN + 1
        context = motif[:, end - 8:end]
        assert torch.equal(context, neutral[:, end - 8:end])
        response = answer(pipe, state, direct, draws)
        if step == 5940 and condition == "standing":
            np.testing.assert_array_equal(response.cpu().numpy(), late["tokens"][:, 0])
        scores.append(probe.score(pipe, resources, cue, context, response))
        tokens.append(response.cpu().numpy())
    return dict(seeds=seeds, delays=DELAYS, scores=np.stack(scores), tokens=np.stack(tokens),
                baseline=baseline, fresh=fresh.cpu().numpy(), motif=motif.cpu().numpy())


def evaluate(name, pipe, resources, seeds, condition):
    rows = []
    for start in range(0, 16, 4):
        batch = seeds[start:start + 4]
        with np.load(probe.OUT / f"conditional-{name}-{start}.npz") as previous, np.load(
            probe.OUT / f"late-{name}-{start}.npz"
        ) as late:
            np.testing.assert_array_equal(batch, late["seeds"])
            np.testing.assert_array_equal(batch, previous["seeds"])
            result = trace(pipe, resources, batch, condition, previous, late)
        with (probe.OUT / f"delay-{name}-{condition}-{start}.npz").open("xb") as file:
            np.savez_compressed(file, seeds=batch, delays=DELAYS, scores=result["scores"],
                                tokens=result["tokens"], baseline=result["baseline"],
                                fresh=result["fresh"], motif=result["motif"])
        rows.append(result["scores"])
        probe.log(name, condition, start + 4)
    return probe.strict(np.concatenate(rows, axis=1), probe.DESIGNS[0]).sum(1).astype(int).tolist()


@torch.no_grad()
def main():
    plan = json.loads(Path(__file__).with_name("conditional-plan.json").read_text())
    for name, digest in plan["hashes"].items():
        assert hashlib.sha256((probe.OUT / name).read_bytes()).hexdigest() == digest
    seeds = probe.live.read(probe.OUT / "conditional-result.json")["selected"]
    assert len(set(seeds)) == len(seeds) == 16 and set(seeds) <= set(plan["seeds"])
    assert not list(probe.OUT.glob("delay-*.npz"))
    resources, pipes = probe.load()
    results = {}
    for name in probe.MODELS:
        pipe = pipes.pop(name)
        for condition in CONDITIONS:
            results[f"{name}-{condition}"] = evaluate(name, pipe, resources, seeds, condition)
        del pipe
        torch.cuda.empty_cache()
    with (probe.OUT / "delay-result.json").open("x") as file:
        json.dump(dict(results=results, delays=DELAYS, seeds=seeds), file, indent=2)
    probe.log("complete", results)


if __name__ == "__main__":
    main()
