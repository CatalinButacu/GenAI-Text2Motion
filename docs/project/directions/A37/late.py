import hashlib
import json
from pathlib import Path

import numpy as np
import q4_v2 as probe
import torch

REFERENCE = "the person repeats the very first action from the beginning of the sequence"
BRANCHES = ("direct", "first", "same")


def answer(pipe, state, prefix, draws):
    model = pipe.token_generator
    hidden, branch = probe.live.inject(model.backbone, state.copy(), prefix, None)
    return probe.generate(model, hidden, branch, draws)[0]


def measure(pipe, resources, seeds, old):
    cue = probe.DESIGNS[0]
    opening, hidden, state, motif, filler, same, draws = probe.group_inputs(pipe, cue, seeds)
    np.testing.assert_array_equal(opening.cpu().numpy(), old["opening"])
    np.testing.assert_array_equal(motif.cpu().numpy(), old["motif"])
    phase = (torch.arange(probe.FORK - 8, probe.FORK, device=motif.device) - cue.cue_tokens) % probe.OPEN
    context = motif[:, phase]
    _, state = probe.replay(pipe.token_generator, cue, motif, filler, hidden, state)
    direct = probe.prefixes(pipe, [cue.a, cue.b] * len(seeds))
    first = probe.prefixes(pipe, [REFERENCE] * len(opening))
    tokens = [answer(pipe, state, prefix, draws) for prefix in (direct, first, same)]
    np.testing.assert_array_equal(tokens[-1].cpu().numpy(), old["continuous"][:, 0])
    scores = np.stack([probe.score(pipe, resources, cue, context, t) for t in tokens], axis=1)
    np.testing.assert_allclose(scores[:, 2], old["scores"][:, 1], atol=1e-6)
    return scores, torch.stack(tokens, 1).cpu().numpy()


def evaluate(name, pipe, resources, seeds):
    rows = []
    for start in range(0, 16, 4):
        batch = seeds[start:start + 4]
        with np.load(probe.OUT / f"conditional-{name}-{start}.npz") as old:
            np.testing.assert_array_equal(batch, old["seeds"])
            scores, tokens = measure(pipe, resources, batch, old)
        with (probe.OUT / f"late-{name}-{start}.npz").open("xb") as file:
            np.savez_compressed(file, seeds=batch, scores=scores, tokens=tokens)
        rows.append(scores)
        probe.log(name, start + 4)
    hits = probe.strict(np.concatenate(rows), probe.DESIGNS[0])
    return dict(zip(BRANCHES, hits.sum(0).astype(int).tolist(), strict=True))


@torch.no_grad()
def main():
    plan = json.loads(Path(__file__).with_name("conditional-plan.json").read_text())
    for name, digest in plan["hashes"].items():
        assert hashlib.sha256((probe.OUT / name).read_bytes()).hexdigest() == digest
    seeds = probe.live.read(probe.OUT / "conditional-result.json")["selected"]
    assert len(set(seeds)) == len(seeds) == 16 and set(seeds) <= set(plan["seeds"])
    assert not list(probe.OUT.glob("late-*.npz"))
    resources, pipes = probe.load()
    results = {}
    for name in probe.MODELS:
        results[name] = evaluate(name, pipes.pop(name), resources, seeds)
        torch.cuda.empty_cache()
    with (probe.OUT / "late-result.json").open("x") as file:
        json.dump(dict(results=results, reference=REFERENCE, seeds=seeds), file, indent=2)
    probe.log("complete", results)


if __name__ == "__main__":
    main()
