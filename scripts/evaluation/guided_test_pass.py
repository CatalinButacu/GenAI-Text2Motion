# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/evaluation/guided_test_pass.py --out runs/outputs/A58/test_guided
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from text2motion.evaluation.metrics import fid, motion_quality_metrics, own_caption_ranks
from text2motion.motion.recovery import recover_skeleton

A34 = Path("runs/outputs/A34")
sys.path.insert(0, str((A34 / "T11").resolve()))
pop = importlib.import_module("population")

SAMPLING = pop.SamplingConfig(temperature=1.0, top_p=1.0, cfg_scale=6.0)
TWINS = ("mamba", "transformer")
DRAWS = 2000
SEED = 2026


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="one strict test pass of both A34 twins at the validation-selected sampling"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"{args.out}: the guided test pass already ran")
    return args


def cached_inputs():
    cache = A34 / "T11"
    verified = json.loads((cache / "verified.json").read_text())
    for name in ("population.json", "reference.npy", "text.npy"):
        if pop.sha256_file(cache / name) != verified[name]:
            raise RuntimeError(f"{name} differs from the verified A34 cache")
    rows = json.loads((cache / "population.json").read_text())["rows"]
    return rows, np.load(cache / "reference.npy"), np.load(cache / "text.npy")


def generate(model, evaluator, rows):
    batches = list(
        pop.token_length_batches([argparse.Namespace(token_len=r["steps"]) for r in rows], 32)
    )
    embeddings, slide, jerk = [None] * len(rows), np.zeros(len(rows)), np.zeros(len(rows))
    pop.seed_everything(SEED)
    for steps, group in batches:
        batch = model.generate_batch(
            [rows[i]["caption"] for i in group],
            steps,
            SAMPLING,
            seeds=[rows[i]["seed"] for i in group],
        )
        motions = [
            evaluator.resources.denormalize(item.motion.features.cpu().numpy()) for item in batch
        ]
        if not all(
            np.isfinite(m).all() and m.shape == (rows[i]["steps"] * 2, 263)
            for m, i in zip(motions, group, strict=True)
        ):
            raise RuntimeError("a generated test motion is not finite or has the wrong length")
        for m, i in zip(motions, group, strict=True):
            quality = motion_quality_metrics(recover_skeleton(m))
            slide[i], jerk[i] = quality["foot_skate_m_per_s"], quality["mean_jerk_cm_per_frame3"]
        for e, i in zip(evaluator.compute_motion_embeddings(motions), group, strict=True):
            embeddings[i] = e
    return np.stack(embeddings), slide, jerk


def hits(text, motion):
    order = np.random.default_rng(0).permutation(len(text))
    ranks = own_caption_ranks(text, motion, order)
    return np.where(ranks < 0, np.nan, (ranks == 0).astype(float)) * 100


def paired(values, group, draws):
    first, second = values
    out = []
    for draw in draws:
        weight = np.bincount(draw, minlength=group.max() + 1)[group]
        out.append(
            np.nansum(weight * first) / np.sum(weight * ~np.isnan(first))
            - np.nansum(weight * second) / np.sum(weight * ~np.isnan(second))
        )
    return out


def fid_draws(reference, motions, group, draws):
    def one(draw):
        index = np.repeat(
            np.arange(len(group)), np.bincount(draw, minlength=group.max() + 1)[group]
        )
        return fid(reference[index], motions[0][index], False) - fid(
            reference[index], motions[1][index], False
        )

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(one, draws))


def summary(point, draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {
        "delta": float(point),
        "lo": float(lo),
        "hi": float(hi),
        "inconclusive": bool(lo <= 0 <= hi),
    }


@torch.inference_mode()
def main():
    args = parse_args(sys.argv[1:])
    started = time.time()
    checkpoints = pop.check()
    rows, reference, text = cached_inputs()
    pop.apply_precision("tf32")
    app = pop.with_tokenizer_kind(
        pop.ApplicationBootstrap.from_config(pop.CFG, device="cuda"), pop.TokenizerKind("rvq")
    )
    evaluator = app.create_humanml3d_generation_evaluator()
    tokenizer = app.models.load_tokenizer(checkpoints["rvq"]["path"])
    args.out.mkdir(parents=True)
    results, per = (
        {
            "sampling": vars(SAMPLING) if hasattr(SAMPLING, "__dict__") else str(SAMPLING),
            "segments": len(rows),
        },
        {},
    )
    for name in TWINS:
        model = app.models.load_text_to_motion_generator(
            pop.Backbone(name), checkpoints[name]["path"], tokenizer, checkpoints["rvq"]["path"]
        )
        emb, slide, jerk = generate(model, evaluator, rows)
        np.save(args.out / f"{name}.npy", emb)
        per[name] = {"emb": emb, "slide": slide, "jerk": jerk, "hits": hits(text, emb)}
        results[name] = {
            "fid": fid(reference, emb, False),
            "r_top1": float(np.nanmean(per[name]["hits"])),
            "slide_m_s": float(slide.mean()),
            "jerk_cm_per_frame3": float(jerk.mean()),
        }
        print(name, results[name], time.time() - started, flush=True)
        del model
        torch.cuda.empty_cache()
    _, group = np.unique([r["recording"] for r in rows], return_inverse=True)
    draws = np.random.default_rng(SEED).integers(group.max() + 1, size=(DRAWS, group.max() + 1))
    m, t = per["mamba"], per["transformer"]
    results["mamba_minus_transformer"] = {
        "fid": summary(
            results["mamba"]["fid"] - results["transformer"]["fid"],
            fid_draws(reference, (m["emb"], t["emb"]), group, draws),
        ),
        "r1_pp": summary(
            results["mamba"]["r_top1"] - results["transformer"]["r_top1"],
            paired((m["hits"], t["hits"]), group, draws),
        ),
        "slide_m_s": summary(
            m["slide"].mean() - t["slide"].mean(), paired((m["slide"], t["slide"]), group, draws)
        ),
        "jerk": summary(
            m["jerk"].mean() - t["jerk"].mean(), paired((m["jerk"], t["jerk"]), group, draws)
        ),
    }
    results["seconds"] = time.time() - started
    (args.out / "results.json").write_text(json.dumps(results, indent=2, default=str))
    print(json.dumps(results["mamba_minus_transformer"], indent=2))


if __name__ == "__main__":
    main()
