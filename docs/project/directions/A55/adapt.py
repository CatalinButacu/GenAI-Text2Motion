import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from baseline import SamplingConfig, entries, guard, seed_everything, setup
from paired import GeneratorBundle, load_generator_checkpoint
from torch.nn import functional as F

from text2motion.generation.losses import codebook_tables

DEST = Path("runs/outputs/A55")
ROOT = Path(__file__).parent


def begin():
    (DEST / (os.environ["A55_TAG"] + ".pid")).write_text(str(os.getpid()))
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.74)
    guard()


def save(entry, pipe, fid):
    _, _, original = load_generator_checkpoint(entry.ckpt)
    path = DEST / (entry.name + ".pt")
    assert not path.exists()
    if original is None:
        torch.save(pipe.token_generator.state_dict(), path)
    else:
        GeneratorBundle.capture(
            pipe.token_generator,
            pipe.text_encoder,
            backbone=entry.name,
            tokenizer_ckpt=entry.tokenizer_ckpt,
            resolved_generator_config=original.resolved_generator_config,
            epoch=5,
            validation_fid=fid,
        ).save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def prepare(pipe, view):
    raw = json.loads((DEST / "windows.json").read_text())
    x = np.stack(
        [np.load(view / "new_joint_vecs" / (key + ".npy"))[s : s + 80] for key, s, _ in raw]
    )
    assert x.shape == (288, 80, 263)
    std = np.load(view / "Std.npy")
    x = torch.tensor((x - np.load(view / "Mean.npy")) / std, device="cuda", dtype=torch.float32)
    tokens = torch.cat([pipe.tokenizer.network.encode(chunk).long() for chunk in x.split(8)])
    text = torch.cat(
        [pipe.text_encoder([r[2] for r in raw[i : i + 16]]) for i in range(0, len(raw), 16)]
    )
    return tokens, text, x[..., 0], float(std[0])


def objective(model, net, tables, batch, ids):
    tokens, text, target, std = batch
    y = tokens[ids]
    logits = model(y, text[ids])
    ce = F.cross_entropy(logits.flatten(0, -2), y.flatten())
    codes = [logits[..., i, : len(table)].softmax(-1) @ table for i, table in enumerate(tables)]
    latent = net.post_q(net.quantizer_stack().combine_code_vectors(codes))
    predicted = net.correct_heading(net.decoder(latent), latent)[..., 0]
    error = (predicted - target[ids])[:, :-1].cumsum(1) * (2 * std)
    yaw = F.smooth_l1_loss(error, torch.zeros_like(error), beta=0.25)
    return (
        ce + 0.1 * yaw,
        ce.detach(),
        yaw.detach(),
        (logits.detach().argmax(-1) == y).float().mean(),
    )


def update(opt, model, net, tables, batch, ids):
    guard()
    opt.zero_grad(set_to_none=True)
    total, ce, yaw, acc = objective(model, net, tables, batch, ids)
    total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
    opt.step()
    return ce.item(), yaw.item(), acc.item()


def gate(model, net, tables, batch):
    seed_everything(2026, deterministic=True)
    original = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    for i in range(250):
        ce, yaw, acc = update(opt, model, net, tables, batch, torch.tensor([0], device="cuda"))
        if ce < 0.05 and acc >= 0.99:
            model.load_state_dict(original)
            print("gate", i + 1, ce, yaw, acc, flush=True)
            return i + 1
    raise RuntimeError("overfit gate failed")


@torch.no_grad()
def validate(pipe, evaluator):
    guard()
    pipe.eval()
    seed_everything(2026, deterministic=True)
    net = pipe.tokenizer.network
    with patch.object(net, "decode", side_effect=net.decode_with_heading) as decoder:
        stats = evaluator.evaluate_checkpoint_selection_metrics(
            pipe, max_clips=595, sampling=SamplingConfig(), batch_size=16
        )
        assert decoder.called
    assert stats["clips"] == 670 and np.isfinite(stats["fid"])
    print("validation", stats["fid"], stats["r_top1"], flush=True)
    return stats


def run(entry):
    app, pipe, evaluator = setup(entry)
    net = pipe.tokenizer.network.eval().requires_grad_(False)
    model = pipe.token_generator.requires_grad_(True).train()
    batch = prepare(pipe, app.config.paths.hml3d_out_dir)
    tables = codebook_tables(net, batch[0].device)
    steps = gate(model, net, tables, batch)
    seed_everything(2026, deterministic=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-6)
    rng = np.random.default_rng(2026)
    history = []
    for epoch in range(5):
        losses = [
            update(opt, model, net, tables, batch, torch.as_tensor(b, device="cuda"))
            for b in rng.permutation(256).reshape(-1, 16)
        ]
        history.append(np.mean(losses, axis=0).tolist())
        print(entry.name, epoch + 1, history[-1], flush=True)
    model.eval()
    with torch.no_grad():
        ce = float(
            np.mean(
                [
                    objective(model, net, tables, batch, b)[1].item()
                    for b in torch.arange(256, 288, device="cuda").split(16)
                ]
            )
        )
    stats = validate(pipe, evaluator)
    digest = save(entry, pipe, stats["fid"])
    result = dict(stats, gate=steps, history=history, val_ce=ce, sha256=digest)
    (DEST / (entry.name + "-validation.json")).write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    begin()
    models = entries()
    result = {}
    for name in ("mamba", "transformer"):
        entry = models["a34-" + name]
        result[name] = run(entry)
        torch.cuda.empty_cache()
    (DEST / "adapt-result.json").write_text(json.dumps(result, indent=2))
