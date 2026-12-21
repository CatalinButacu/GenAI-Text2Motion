import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import q4_v2 as probe
import torch
from scipy.stats import beta


def write(name, result):
    with (probe.OUT / f"conditional-{name}.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


def compare(values):
    wins = int(sum(values > 0))
    losses = int(sum(values < 0))
    n = len(values)
    tail = 0.05 / 8
    low = float(beta.ppf(tail, wins, n - wins + 1)) if wins else 0.0
    high = float(beta.ppf(1 - tail, losses + 1, n - losses)) if losses < n else 1.0
    gain = (wins - losses) / n
    return dict(n=n, wins=wins, losses=losses, gain=gain, lower=low - high, passed=gain >= 0.25 and low > high)


def screen(pipes, resources, cue, seeds):
    eligible = np.ones(64, dtype=bool)
    results = {}
    for model, pipe in pipes.items():
        rows = []
        for start in range(0, 64, 4):
            probe.guard()
            rows.append(probe.calibration_group(pipe, resources, cue, seeds[start:start + 4]))
        results[model] = probe.calibration_summary(cue, rows)
        del results[model]["passed"]
        eligible &= probe.strict(np.asarray(results[model]["explicit"]), cue).astype(bool)
        probe.log(model, results[model]["explicit_count"])
    joint = np.asarray(seeds)[eligible].tolist()
    write("screen", dict(seeds=seeds, models=results, joint=joint))
    return joint[:16]


def delayed(model, pipe, resources, cue, selected):
    rows = []
    swapped = replace(cue, a=cue.b, b=cue.a)
    for start in range(0, 16, 4):
        batch = selected[start:start + 4]
        reverse = probe.calibration_group(pipe, resources, swapped, batch)[0]
        scores, tokens = probe.evaluate_group(pipe, resources, cue, batch)
        np.testing.assert_allclose(scores[:, 0], reverse[:, ::-1], atol=1e-5)
        np.testing.assert_array_equal(tokens[1][::2], tokens[1][1::2])
        assert probe.strict(scores[:, 0], cue).all()
        with (probe.OUT / f"conditional-{model}-{start}.npz").open("xb") as file:
            np.savez_compressed(file, seeds=batch, scores=scores, reverse=reverse, opening=tokens[0],
                                motif=tokens[1], continuous=tokens[2], reset=tokens[3])
        rows.append(scores)
        probe.log(model, start + 4)
    hits = probe.strict(np.concatenate(rows), cue).astype(int)
    controls = {probe.NAMES[i]: compare(hits[:, 1] - hits[:, i]) for i in (2, 3)}
    return dict(counts=dict(zip(probe.NAMES, hits.sum(0).tolist(), strict=True)), controls=controls,
                passed=all(value["passed"] for value in controls.values()))


@torch.no_grad()
def main():
    plan = json.loads(Path(__file__).with_name("conditional-plan.json").read_text())
    for name, digest in plan["hashes"].items():
        assert hashlib.sha256((probe.OUT / name).read_bytes()).hexdigest() == digest
    assert plan["seeds"] == probe.live.stream_seeds(100064)[100000:]
    cue = probe.DESIGNS[0]
    assert (cue.name, cue.center, cue.margin, cue.window) == ("walk", 0.4, 0.1, (10, 70))
    resources, pipes = probe.load()
    selected = screen(pipes, resources, cue, plan["seeds"])
    results = {}
    if len(selected) == 16:
        for model in probe.MODELS:
            results[model] = delayed(model, pipes.pop(model), resources, cue, selected)
            torch.cuda.empty_cache()
    write("result", dict(selected=selected, models=results, testable=bool(results)))
    probe.log("complete", results)


if __name__ == "__main__":
    main()
