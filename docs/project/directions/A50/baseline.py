import gc
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.app.runtime.environment import seed_everything
from text2motion.generation.contracts import Backbone, SamplingConfig
from text2motion.motion.contracts import EvalProtocol, Split
from text2motion.studio.session.model_registry import load_model_registry

OUT = Path("runs/outputs/A50")
ROOT = Path(__file__).parent
LOCK = Path("runs/outputs/A34/T10/lock.json")
REGISTRY = Path("configs/studio_thesis.yaml")


def guard():
    if Path("runs/logs/epic_runner/STOP").exists():
        raise RuntimeError("Repository stop requested")


def begin():
    (OUT / (os.environ["A37_TAG"] + ".pid")).write_text(str(os.getpid()))
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.74)
    guard()


def entries():
    ck = json.loads(LOCK.read_text())["checkpoints"]
    for key in ("rvq", "mamba", "transformer"):
        path = Path(ck[key]["path"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == ck[key]["sha256"]
    models, _ = load_model_registry(None, REGISTRY)
    result = {}
    for entry in models:
        if entry.version == "a34-rvq":
            assert (
                entry.ckpt == ck[entry.name]["path"] and entry.tokenizer_ckpt == ck["rvq"]["path"]
            )
            result["a34-" + entry.name] = entry
        elif "-a1-" in entry.version:
            result["a1-" + entry.name] = entry
    assert len(result) == 4
    return result


def setup(entry):
    app = ApplicationBootstrap.from_config(entry.config, device="cuda")
    assert torch.backends.cuda.matmul.allow_tf32
    tok = Path(entry.tokenizer_ckpt)
    net = app.models.load_tokenizer(tok)
    pipe = app.models.load_text_to_motion_generator(
        Backbone(entry.backbone), Path(entry.ckpt), net, tok
    ).eval()
    evaluator = app.create_humanml3d_generation_evaluator()
    strict = EvalProtocol.STRICT
    evaluator.resources = replace(evaluator.resources, eval_protocol=strict)
    view = app.config.paths.hml3d_out_dir
    assert view is not None
    ids = evaluator.resources.clip_ids(Split.VALIDATION)
    listed = Path("runs/outputs/A34/view/val_strict.txt").read_text().splitlines()
    assert ids == list(dict.fromkeys(i.removeprefix("M") for i in listed if i))
    print("strict", len(ids), flush=True)
    assert not {i.removeprefix("M") for i in ids}.intersection(
        i.removeprefix("M") for i in (view / "train_legal.txt").read_text().splitlines()
    )
    return app, pipe, evaluator


@torch.no_grad()
def validate(evaluator, pipe, label):
    guard()
    pipe.eval()
    seed_everything(2026, deterministic=True)
    stats = evaluator.evaluate_checkpoint_selection_metrics(
        pipe, max_clips=128, sampling=SamplingConfig(), batch_size=16
    )
    assert np.isfinite(stats["fid"]) and stats["clips"] >= 32
    print(label, stats["clips"], stats["fid"], flush=True)
    (OUT / (label + ".json")).write_text(json.dumps(stats, indent=2))
    return stats


def main():
    begin()
    models = entries()
    result = {}
    for label in ("a34-mamba", "a34-transformer", "a1-mamba", "a1-transformer"):
        print("loading", label, flush=True)
        app, pipe, evaluator = setup(models[label])
        print(
            "loaded",
            label,
            app.config.tokenizer.kind,
            pipe.token_generator.cfg.per_step_text,
            flush=True,
        )
        result[label] = validate(evaluator, pipe, label)
        del evaluator, pipe, app
        gc.collect()
        torch.cuda.empty_cache()
    assert len({r["clips"] for r in result.values()}) == 1
    (OUT / "baseline-result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
