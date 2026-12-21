import csv
import json
import os

import numpy as np
import torch
from sweep import OUT
from torch.nn import functional as F
from train import EPOCHS, ROOT, gate, guard, load, prepare, validation

from text2motion.app.runtime.checkpoint import GeneratorBundle, load_generator_checkpoint
from text2motion.app.runtime.environment import seed_everything
from text2motion.generation.model.streaming.decoding import project_text, start_decoding

CONTEXTS = (2, 4, 8, 16)


def alternatives(text):
    with (ROOT / "windows.csv").open() as file:
        labels = [int(row["to_walk"]) for row in csv.DictReader(file)]
    opposite = [labels.index(1-y, 0 if i < 192 else 192, 192 if i < 192 else 224)
                for i, y in enumerate(labels)]
    wrong = text[opposite]
    assert (text != wrong).flatten(1).any(1).all()
    return wrong


def paired_losses(model, tokens, correct, wrong, keep):
    x = tokens[:, 16-keep:24]
    inputs = torch.cat((x, x))
    logits = model(inputs, torch.cat((correct, wrong)))[:, keep:]
    labels = inputs[:, keep:]
    loss = F.cross_entropy(logits.flatten(0, -2), labels.flatten(), reduction="none")
    return loss.reshape(len(inputs), -1).mean(1).chunk(2)


@torch.no_grad()
def alignment(model, tokens, text):
    model.eval()
    prefix, vector = project_text(model, text, False)
    for k in CONTEXTS:
        x = tokens[:, 16-k:24]
        full = model(x, text)[:, k:]
        first, step = start_decoding(model, list(x[:, :k].unbind(1)), prefix, vector, len(x), x.device)
        pieces = [first.clone()]
        for token in x[:, k:-1].unbind(1):
            pieces.append(step(token.contiguous()).clone())
        logits = torch.stack(pieces, 1).reshape_as(full)
        error = (logits - full).abs()
        print("alignment", k, error.mean().item(), error.max().item(), flush=True)
        assert torch.isfinite(error).all() and error.mean() < .05


@torch.no_grad()
def assess(model, tokens, text, wrong):
    pairs = [paired_losses(model, tokens[192:], text[192:], wrong[192:], k) for k in CONTEXTS]
    pos, neg = (torch.cat(group) for group in zip(*pairs))
    return dict(val_ce=pos.mean().item(), margin=(neg-pos).mean().item(), correct=int((pos < neg).sum()))


def adapt(model, tokens, text, name):
    seed_everything(2026, deterministic=True)
    model.eval()
    wrong = alternatives(text)
    rng = np.random.default_rng(2026)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-6)
    history = [assess(model, tokens, text, wrong)]
    for epoch in range(EPOCHS):
        losses = []
        for batch, idx in enumerate(np.split(rng.permutation(192), 12)):
            guard()
            opt.zero_grad(set_to_none=True)
            pos, neg = paired_losses(model, tokens[idx], text[idx], wrong[idx], CONTEXTS[batch % 4])
            loss = pos.mean() + 2 * F.relu(.12 + pos - neg).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            losses.append(pos.detach().mean().item())
        row = dict(epoch=epoch+1, train_ce=float(np.mean(losses)), **assess(model, tokens, text, wrong))
        print(name, row, flush=True)
        history.append(row)
    (OUT / f"{name}-metrics.json").write_text(json.dumps(history, indent=2))


def save(entry, pipe, fid):
    _, _, original = load_generator_checkpoint(entry.ckpt)
    assert original is not None
    path = OUT / f"{entry.name}-pilot.pt"
    assert not path.exists()
    GeneratorBundle.capture(
        pipe.token_generator, pipe.text_encoder, backbone=entry.name,
        tokenizer_ckpt=entry.tokenizer_ckpt, resolved_generator_config=original.resolved_generator_config,
        epoch=EPOCHS, validation_fid=fid,
    ).save(path)


def main():
    (OUT / (os.environ["A37_TAG"] + ".pid")).write_text(str(os.getpid()))
    assert not list(OUT.glob("*-pilot.pt"))
    torch.set_num_threads(2)
    app, entries, pipes = load()
    tokens, texts = prepare(pipes)
    for name, pipe in pipes.items():
        print("overfit", name, flush=True)
        model = pipe.token_generator
        init = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        gate(model, tokens, texts[name])
        model.load_state_dict(init)
        del init
        alignment(model, tokens[:2], texts[name][:2])
    evaluator = app.create_humanml3d_generation_evaluator()
    results = {}
    for entry in entries:
        name = entry.name
        pipe = pipes[name]
        before = validation(evaluator, pipe)
        adapt(pipe.token_generator, tokens, texts[name], name)
        after = validation(evaluator, pipe)
        save(entry, pipe, after)
        results[name] = dict(before=before, after=after, selected="pilot" if after < before else "original")
    with (OUT / "adapt-result.json").open("x") as file:
        json.dump(results, file, indent=2)
    print(results, flush=True)


if __name__ == "__main__":
    main()
