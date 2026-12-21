import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import ROOT, VIEW
from text2motion.app.runtime.checkpoint import GeneratorBundle, load_generator_checkpoint
from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.app.runtime.environment import seed_everything
from text2motion.generation.contracts import Backbone, SamplingConfig
from text2motion.studio.session.model_registry import load_model_registry

OUT = Path("runs/outputs/A39")
CAPTIONS = ("a person stands completely still", "a person walks forward in a straight line")
EPOCHS = 5
PATIENCE = 10
VAL_CE_PATIENCE = 0


def guard():
    if Path("runs/logs/epic_runner/STOP").exists():
        raise RuntimeError("Repository stop requested")


def load():
    entries, _ = load_model_registry(None, Path("configs/studio_models.yaml"))
    assert [entry.name for entry in entries] == ["mamba", "transformer"]
    app = ApplicationBootstrap.from_config(entries[0].config, device="cuda")
    assert app.config.paths.hml3d_out_dir == VIEW
    torch.cuda.set_per_process_memory_fraction(.74)
    assert torch.backends.cuda.matmul.allow_tf32
    tokenizer = app.models.load_tokenizer(Path(entries[0].tokenizer_ckpt))
    pipes = {}
    for entry in entries:
        assert entry.tokenizer_ckpt == entries[0].tokenizer_ckpt and entry.config == entries[0].config
        pipes[entry.name] = app.models.load_text_to_motion_generator(
            Backbone(entry.name), Path(entry.ckpt), tokenizer, Path(entry.tokenizer_ckpt)
        ).eval()
        assert pipes[entry.name].token_generator.cfg.per_step_text
    return app, entries, pipes


def windows():
    with (ROOT / "windows.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len({r["clip"] for r in rows}) == len(rows) == 224
    raw = []
    for row in rows:
        cut = int(row["boundary"])
        clip = np.load(VIEW / "new_joint_vecs" / (row["clip"] + ".npy"))
        raw.append(clip[cut - 32:cut + 32])
    assert [r["split"] for r in rows] == ["train"] * 192 + ["val"] * 32
    x = (np.stack(raw) - np.load(VIEW / "Mean.npy")) / np.load(VIEW / "Std.npy")
    return x, [CAPTIONS[int(row["to_walk"])] for row in rows]


@torch.no_grad()
def prepare(pipes):
    raw, captions = windows()
    pipe = pipes["mamba"]
    x = torch.tensor(raw, device="cuda", dtype=torch.float32)
    tok = torch.cat([pipe.tokenizer.network.encode(chunk).long() for chunk in x.split(16)])[:, :24]
    assert tok.shape == (224, 24, 8)
    texts = {}
    for name, g in pipes.items():
        texts[name] = torch.cat([g.text_encoder(captions[i:i + 16]) for i in range(0, 224, 16)]).clone()
    return tok, texts


def objective(model, tokens, text):
    logits = model(tokens, text)[:, 16:24]
    target = tokens[:, 16:24]
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1))
    return loss, (logits.detach().argmax(-1) == target).float().mean()


def update(model, opt, tokens, text):
    guard()
    opt.zero_grad(set_to_none=True)
    loss, acc = objective(model, tokens, text)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
    opt.step()
    return loss.item(), acc.item()


def gate(model, tokens, text):
    seed_everything(2026, deterministic=True)
    model.requires_grad_(True).train()
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    for i in range(250):
        ce, acc = update(model, opt, tokens[:1], text[:1])
        if ce < .05 and acc >= .99:
            print("gate", i + 1, ce, acc, flush=True)
            return
    raise RuntimeError("Failed overfit gate")


@torch.no_grad()
def validation(evaluator, pipe):
    guard()
    seed_everything(2026, deterministic=True)
    pipe.eval()
    result = evaluator.evaluate_checkpoint_selection_metrics(
        pipe, max_clips=128, sampling=SamplingConfig(), batch_size=16
    )
    assert np.isfinite(result["fid"]) and result["clips"] >= 32
    print("validation", result, flush=True)
    return float(result["fid"])


def fit(entry, pipe, tok, text, evaluator):
    model = pipe.token_generator
    seed_everything(2026, deterministic=True)
    opt = torch.optim.AdamW(model.parameters(), lr=.00002)
    rng = np.random.default_rng(2026)
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        stats = [update(model, opt, tok[idx], text[idx]) for idx in np.split(rng.permutation(192), 12)]
        model.eval()
        with torch.no_grad():
            val_ce = objective(model, tok[192:], text[192:])[0].item()
        row = dict(epoch=epoch, train_ce=float(np.mean(stats, axis=0)[0]), val_ce=val_ce)
        history.append(row)
        print(entry.name, row, flush=True)
    with (OUT / f"{entry.name}-metrics.json").open("x") as file:
        json.dump(history, file, indent=2)
    return validation(evaluator, pipe)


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
    OUT.mkdir(exist_ok=True)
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
        model.eval()
        del init
    evaluator = app.create_humanml3d_generation_evaluator()
    results = {}
    for entry in entries:
        name = entry.name
        pipe = pipes[name]
        print("baseline", name, flush=True)
        before = validation(evaluator, pipe)
        after = fit(entry, pipe, tokens, texts[name], evaluator)
        save(entry, pipe, after)
        results[name] = dict(before=before, after=after, selected="pilot" if after < before else "original")
    with (OUT / "train-result.json").open("x") as file:
        json.dump(results, file, indent=2)
    print(results, flush=True)


if __name__ == "__main__":
    main()
