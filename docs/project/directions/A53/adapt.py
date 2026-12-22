import csv
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from baseline import OUT, SamplingConfig, entries, guard, seed_everything, setup
from paired import GeneratorBundle, gate, load_generator_checkpoint, objective, update

DEST = Path("runs/outputs/A53")
ROOT = Path(__file__).parent
EXCLUDE = ("004527", "007386", "008868", "011891", "014111")
LABELS = ("a person turns around", "a person waves their right hand")


def begin():
    (DEST / (os.environ["A53_TAG"] + ".pid")).write_text(str(os.getpid()))
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.74)
    guard()


def parent(entry):
    path = OUT / (entry.name + "-pilot.pt")
    with (ROOT.parent / "A50/results.csv").open() as f:
        digest = next(
            r["sha256"] for r in csv.DictReader(f) if r["system"] == "pilot-" + entry.name
        )
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    return replace(entry, ckpt=str(path))


def windows(view):
    old = json.loads((OUT / "windows.json").read_text())
    with (ROOT.parent / "A52/candidates.csv").open() as file:
        candidates = list(csv.DictReader(file))
    waves = [r for r in candidates if r["action"] == "wave" and r["clip"] not in EXCLUDE]
    turns = sorted(
        [r for r in candidates if r["action"] == "turn" and 135 <= float(r["angle"]) <= 230],
        key=lambda r: float(r["speed"]),
    )[:32]
    assert len(turns) == len(waves) == 32
    actions = [
        (r["clip"], int(r["frame"]), LABELS[i])
        for i, group in enumerate((turns, waves))
        for r in group
    ]
    replay = old[:128] + old[128:192]
    examples = replay + actions + old[256:]
    train = set((view / "train_legal.txt").read_text().splitlines())
    val = {s.removeprefix("M") for s in (view / "val_strict.txt").read_text().splitlines()}
    assert len({r[0] for r in examples}) == len(examples) == 288
    assert all(r[0] in train - val for r in examples[:256])
    assert all(r[0] in val - train for r in examples[256:])
    assert not {r[0] for r in actions}.intersection(r[0] for r in old)
    (DEST / "windows.json").write_text(json.dumps(examples))
    return examples


@torch.no_grad()
def prepare(pipe, view):
    examples = windows(view)
    mean, std = np.load(view / "Mean.npy"), np.load(view / "Std.npy")
    tokens = []
    texts = []
    for i in range(0, 288, 16):
        size = 80 if 192 <= i < 256 else 64
        batch = examples[i : i + 16]
        raw = np.stack(
            [np.load(view / "new_joint_vecs" / (key + ".npy"))[s : s + size] for key, s, _ in batch]
        )
        assert raw.shape[1] == size
        x = torch.tensor((raw - mean) / std, device="cuda", dtype=torch.float32)
        t = pipe.tokenizer.network.encode(x).long()
        assert t.shape[1] == size // 2
        tokens.append(torch.nn.functional.pad(t, (0, 0, 0, 40 - t.shape[1])))
        texts.append(pipe.text_encoder([c for _, _, c in batch]))
    return torch.cat(tokens), torch.cat(texts)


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


def run(entry):
    app, pipe, evaluator = setup(entry)
    model = pipe.token_generator
    tokens, text = prepare(pipe, app.config.paths.hml3d_out_dir)
    seed_everything(2026, deterministic=True)
    steps = gate(model, tokens[:, :24], text)
    seed_everything(2026, deterministic=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-6)
    rng = np.random.default_rng(2026)
    history = []
    for epoch in range(5):
        replay = rng.permutation(192).reshape(-1, 16)
        actions = (rng.permutation(64) + 192).reshape(-1, 16)
        batches = np.concatenate((replay, actions))
        loss = []
        for i in rng.permutation(16):
            ids = torch.as_tensor(batches[i], device="cuda")
            width = 24 if i < 12 else 40
            loss.append(update(opt, model, tokens[:, :width], text, ids)[0])
        history.append(float(np.mean(loss)))
        print(entry.name, epoch + 1, history[-1], flush=True)
    pipe.eval()
    guard()
    with torch.no_grad():
        ce = float(
            np.mean(
                [
                    objective(model, tokens[:, :24], text, b)[0].item()
                    for b in torch.arange(256, 288, device="cuda").split(16)
                ]
            )
        )
        seed_everything(2026, deterministic=True)
        stats = evaluator.evaluate_checkpoint_selection_metrics(
            pipe, max_clips=595, sampling=SamplingConfig(), batch_size=16
        )
    assert stats["clips"] == 670 and np.isfinite(stats["fid"]) and np.isfinite(ce)
    digest = save(entry, pipe, stats["fid"])
    result = dict(stats, sha256=digest, gate=steps, loss=history, val_ce=ce)
    (DEST / (entry.name + "-validation.json")).write_text(json.dumps(result, indent=2))
    print(entry.name, stats["fid"], stats["r_top1"], flush=True)
    return result


if __name__ == "__main__":
    begin()
    models = entries()
    result = {name: run(parent(models["a34-" + name])) for name in ("mamba", "transformer")}
    (DEST / "adapt-result.json").write_text(json.dumps(result, indent=2))
