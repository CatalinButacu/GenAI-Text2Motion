import csv
import json
from pathlib import Path

import numpy as np
import torch
from baseline import OUT, ROOT, begin, entries, guard, seed_everything, setup, validate
from torch.nn import functional as F

from text2motion.app.runtime.checkpoint import GeneratorBundle, load_generator_checkpoint

CAPTIONS = ("a person stands completely still", "a person walks forward in a straight line")


def windows(view):
    train = set((view / "train_legal.txt").read_text().splitlines())
    val = sorted(
        i for i in (view / "val_strict.txt").read_text().splitlines() if i and not i.startswith("M")
    )
    with (ROOT.parent / "A45/training.csv").open() as f:
        rows = list(csv.DictReader(f))
    examples = [(r["clip"], int(r["boundary"]) - 32, CAPTIONS[int(r["to_walk"])]) for r in rows]
    used = {i for i, _, _ in examples}
    assert used <= train and len(used) == 128
    rng = np.random.default_rng(2026)
    for ids, end in [(sorted(train - used), 256), (val[128:], 288)]:
        rng.shuffle(ids)
        for i in ids:
            if not i or i.startswith("M"):
                continue
            lines = (
                (Path("data/HumanML3D_120fps/texts") / (i + ".txt"))
                .read_text(encoding="utf8")
                .splitlines()
            )
            caps = [line.split("#")[0] for line in lines if line.endswith("#0.0#0.0")]
            if caps and 64 <= len(np.load(view / "new_joint_vecs" / (i + ".npy"))) <= 120:
                examples.append((i, 0, caps[0]))
            if len(examples) == end:
                break
        assert len(examples) == end
    x = np.stack(
        [np.load(view / "new_joint_vecs" / (i + ".npy"))[s : s + 64] for i, s, _ in examples]
    )
    (OUT / "windows.json").write_text(json.dumps(examples))
    return (x - np.load(view / "Mean.npy")) / np.load(view / "Std.npy"), [c for _, _, c in examples]


@torch.no_grad()
def prepare(pipe, view):
    raw, caps = windows(view)
    x = torch.tensor(raw, device="cuda", dtype=torch.float32)
    tokens = torch.cat([pipe.tokenizer.network.encode(chunk).long() for chunk in x.split(16)])[
        :, :24
    ]
    assert tokens.shape[:2] == (288, 24)
    return tokens, torch.cat([pipe.text_encoder(caps[i : i + 16]) for i in range(0, 288, 16)])


def objective(model, tokens, text, ids):
    logits = model(tokens[ids], text[ids])
    target = tokens[ids]
    loss = F.cross_entropy(logits.flatten(0, -2), target.flatten(), reduction="none").reshape_as(
        target
    )
    return torch.where(
        ids < 128, loss[:, 16:].flatten(1).mean(1), loss.flatten(1).mean(1)
    ).mean(), (logits[:, 16:].detach().argmax(-1) == target[:, 16:]).float().mean()


def update(opt, model, tokens, text, ids):
    guard()
    opt.zero_grad(set_to_none=True)
    loss, acc = objective(model, tokens, text, ids)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
    opt.step()
    return loss.item(), acc.item()


def gate(model, tokens, text):
    initial = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.requires_grad_(True).train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    for step in range(250):
        loss, acc = update(opt, model, tokens, text, torch.tensor([0], device="cuda"))
        if loss < 0.05 and acc >= 0.99:
            model.load_state_dict(initial)
            print("gate", step + 1, loss, acc, flush=True)
            return step + 1
    raise RuntimeError("overfit failed")


def run(entry):
    app, pipe, evaluator = setup(entry)
    model = pipe.token_generator
    tokens, text = prepare(pipe, app.config.paths.hml3d_out_dir)
    seed_everything(2026, deterministic=True)
    steps = gate(model, tokens, text)
    seed_everything(2026, deterministic=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-6)
    rng = np.random.default_rng(2026)
    for epoch in range(5):
        losses = [
            update(opt, model, tokens, text, torch.as_tensor(batch, device="cuda"))[0]
            for batch in rng.permutation(256).reshape(-1, 16)
        ]
        print(entry.name, epoch + 1, np.mean(losses), flush=True)
    model.eval()
    with torch.no_grad():
        ce = np.mean(
            [
                objective(model, tokens, text, b)[0].item()
                for b in torch.arange(256, 288, device="cuda").split(16)
            ]
        )
    stats = validate(evaluator, pipe, "pilot-" + entry.name)
    _, _, original = load_generator_checkpoint(entry.ckpt)
    path = OUT / (entry.name + "-pilot.pt")
    assert not path.exists()
    if original is None:
        torch.save(model.state_dict(), path)
    else:
        GeneratorBundle.capture(
            model,
            pipe.text_encoder,
            backbone=entry.name,
            tokenizer_ckpt=entry.tokenizer_ckpt,
            resolved_generator_config=original.resolved_generator_config,
            epoch=5,
            validation_fid=stats["fid"],
        ).save(path)
    return dict(stats, gate=steps, val_ce=ce)


if __name__ == "__main__":
    begin()
    models = entries()
    result = {name: run(models["a34-" + name]) for name in ("mamba", "transformer")}
    (OUT / "paired-result.json").write_text(json.dumps(result, indent=2))
