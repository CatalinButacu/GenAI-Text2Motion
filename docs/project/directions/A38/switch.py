import hashlib
import json
from pathlib import Path

import numpy as np
import q4_v2 as probe
import torch
from torch.nn import functional as F

from text2motion.evaluation.metrics import motion_quality_metrics

ROOT = Path(__file__).parent
VIEW = Path("runs/outputs/A34/view")
OUT = Path("runs/outputs/A38")
ARMS = ("independent", "timed")
CUE = probe.DESIGNS[0]


def load_motion():
    rows = json.loads((ROOT / "data.json").read_text())
    allowed = set((VIEW / "fit_ids.txt").read_text().splitlines())
    assert len({r["clip"] for r in rows}) == len(rows) == 32
    clips = []
    for i, row in enumerate(rows):
        assert row["clip"] in allowed and row["kind"] == ("walk", "hold")[i % 2]
        path = VIEW / "new_joint_vecs" / (row["clip"] + ".npy")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        clips.append(np.load(path)[row["start"]:row["start"] + 160])
    return (np.stack(clips) - np.load(VIEW / "Mean.npy")) / np.load(VIEW / "Std.npy")


def predict(model, tokens, text, arm):
    n = len(tokens)
    prefixes = model.project_text_prefix(text.flatten(0, 1))
    encoded = model.embed_motion_tokens(tokens.reshape(n * 2, 40, -1))
    blocks = torch.cat((prefixes, encoded), 1)
    if arm == "independent":
        inputs = blocks[:, :-1]
    else:
        assert arm == "timed"
        inputs = blocks.reshape(n, 82, -1)[:, :-1]
    hidden = model.backbone(model.emb_drop(inputs))
    if arm == "timed":
        hidden = torch.cat((hidden[:, :40], hidden[:, 41:81]), 1)
    return model.predict_token_logits(hidden.reshape(n, 80, -1))


def update(model, opt, tokens, text, arm):
    probe.guard()
    opt.zero_grad(set_to_none=True)
    logits = predict(model, tokens, text, arm)
    loss = F.cross_entropy(logits.flatten(0, 2), tokens.flatten())
    acc = (logits.detach().argmax(-1) == tokens).float().mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
    opt.step()
    return loss.item(), acc.item()


def restore(model, init):
    model.load_state_dict(init)
    model.requires_grad_(True).train()
    probe.live.seed_everything(2026, deterministic=True)


def gate(model, init, tokens, text, arm):
    restore(model, init)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    for step in range(250):
        loss, acc = update(model, opt, tokens[:1], text[:1], arm)
        if loss < 0.05 and acc >= 0.99:
            probe.log(arm, "gate", step + 1, loss, acc)
            return
    raise RuntimeError(f"Gate failed for {arm}")


def fit(model, init, tokens, text, arm):
    restore(model, init)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00002)
    rng = np.random.default_rng(2026)
    for epoch in range(4):
        metrics = [update(model, opt, tokens[batch], text[batch], arm)
                   for batch in np.split(rng.permutation(len(tokens)), 4)]
        probe.log(arm, epoch + 1, np.mean(metrics, axis=0).tolist())
    model.eval()


def quality(pipe, resources, history, answer):
    clips = probe.live.decoded_streams(pipe, resources, torch.cat([history[:, -8:], answer], 1))
    rows = []
    for clip in clips:
        joints = probe.live.recover_skeleton(clip)
        tail = joints[16:]
        quality = motion_quality_metrics(tail, 20)
        jerk = np.linalg.norm(np.diff(joints, n=3, axis=0), axis=-1).mean(1) * 100
        steps = np.linalg.norm(np.diff(joints[15:, 0][:, [0, 2]], axis=0), axis=1)
        rows.append([CUE.feature(tail[10:70], 20), jerk[13:16].mean(),
                     quality["foot_skate_m_per_s"], (steps > 0.25).sum()])
    return np.asarray(rows)


@torch.no_grad()
def trial(pipe, resources, seeds, history):
    model = pipe.token_generator
    draws = probe.live.seeded_sampling_uniforms(seeds, 80, model.cfg.num_codebooks, "cuda")
    start = probe.prefixes(pipe, [probe.live.FILLER] * len(seeds))
    if history is None:
        history = probe.standalone(model, start, draws[:, :40])[0]
    hidden, state = probe.live.inject(model.backbone, None, start, start[:, :0])
    for step in model.embed_motion_tokens(history).unbind(1):
        hidden, state = model.backbone.step(step, state)
    rows, tokens = [], []
    for caption in (CUE.a, CUE.b):
        prefix = probe.prefixes(pipe, [caption] * len(seeds))
        h, branch = probe.live.inject(model.backbone, state.copy(), prefix, None)
        tokens.append(probe.generate(model, h, branch, draws[:, 40:])[0])
        tokens.append(probe.standalone(model, prefix, draws[:, 40:])[0])
    tokens.append(probe.generate(model, hidden, state, draws[:, 40:])[0])
    for answer in tokens:
        rows.append(quality(pipe, resources, history, answer))
    return history, np.stack(rows, 1), torch.stack(tokens, 1).cpu().numpy()


def evaluate(name, arm, pipe, resources, seeds, histories):
    rows = []
    for start in range(0, 32, 8):
        probe.guard()
        history, scores, tokens = trial(pipe, resources, seeds[start:start + 8], histories.get(start))
        histories[start] = history
        assert scores.shape == (8, 5, 4) and np.isfinite(scores).all()
        with (OUT / f"{name}-{arm}-{start}.npz").open("xb") as file:
            np.savez_compressed(file, seeds=seeds[start:start + 8], history=history.cpu().numpy(),
                                scores=scores, tokens=tokens)
        rows.append(scores)
    values = np.concatenate(rows)
    walk, reset, stand, rest, idle = values[:, :, 0].T
    result = dict(walk=int(sum(walk > .50)), stand=int(sum(stand < .30)),
                  paired=int(sum((walk > .50) & (stand < .30))),
                  reset=int(sum((reset > .50) & (rest < .30))), spontaneous=int(sum(idle > .50)),
                  quality=values[:, 0, 1:].mean(0).tolist())
    probe.log(name, arm, result)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    assert not list(OUT.glob("*.npz"))
    seeds = probe.live.stream_seeds(110032)[110000:]
    resources, pipes = probe.load()
    results = {}
    histories = {name: {} for name in probe.MODELS}
    for name in probe.MODELS:
        results[name] = dict(frozen=evaluate(name, "frozen", pipes[name], resources, seeds, histories[name]))
    with (OUT / "baseline.json").open("x") as file:
        json.dump(results, file, indent=2)
    raw = torch.tensor(load_motion(), dtype=torch.float32, device="cuda")
    batches = {}
    for name, pipe in pipes.items():
        with torch.no_grad():
            tokens = pipe.tokenizer.network.encode(raw).long()
            assert tokens.shape == (32, 80, 8)
            text = pipe.text_encoder([probe.live.FILLER, CUE.a, probe.live.FILLER, CUE.b] * 16)
            text = text.reshape(32, 2, *text.shape[1:]).detach().clone()
        model = pipe.token_generator
        init = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        batches[name] = (init, tokens, text)
        probe.log("gating", name)
        for arm in ARMS:
            gate(model, init, tokens, text, arm)
    assert torch.equal(batches["mamba"][1], batches["transformer"][1])
    for name, pipe in pipes.items():
        for arm in ARMS:
            init, tokens, text = batches[name]
            fit(pipe.token_generator, init, tokens, text, arm)
            results[name][arm] = evaluate(name, arm, pipe, resources, seeds, histories[name])
    with (OUT / "switch-result.json").open("x") as file:
        json.dump(results, file, indent=2)


if __name__ == "__main__":
    main()
