# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe -m scripts.evaluation.locked_test_pass --lock docs/project/directions/A58/test_lock.json --split test --out runs/outputs/A58/T21/test
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scripts.evaluation.body_and_prompt_check import crossing_rates, prompt_scores
from scripts.evaluation.guided_test_pass import (
    DRAWS,
    SEED,
    TWINS,
    cached_inputs,
    fid_draws,
    hits,
    paired,
    pop,
    summary,
)

from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.evaluation.generated_set import collect_scorable_set
from text2motion.evaluation.metrics import fid, motion_quality_metrics
from text2motion.evaluation.samples import chosen_caption_index, deterministic_generation_seed
from text2motion.generation.contracts import SamplingConfig
from text2motion.motion.contracts import Split
from text2motion.motion.recovery import recover_skeleton

VALIDATION_CLIPS = 600
VALIDATION_RUN = 1
BATCH = 32
PAIRED_KEYS = ("slide", "jerk")


def parse_args(argv):
    parser = argparse.ArgumentParser(description="score both locked twins once on one split")
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=DRAWS)
    args = parser.parse_args(argv)
    if (args.out / "results.json").exists():
        raise FileExistsError(f"{args.out}: this pass already ran")
    return args


def checked_lock(path):
    lock = json.loads(path.read_text(encoding="utf-8"))
    for name, expected in lock["sha256"].items():
        if pop.sha256_file(Path(name)) != expected:
            raise RuntimeError(f"{name} differs from the lock")
    return lock


def validation_inputs(evaluator):
    samples, _ = evaluator.evaluation_samples(Split.VALIDATION, VALIDATION_CLIPS, None)
    chosen = [chosen_caption_index(s, VALIDATION_RUN) for s in samples]
    rows = [
        {
            "caption": s.captions[c],
            "steps": s.token_len,
            "seed": deterministic_generation_seed(s.sample_id, VALIDATION_RUN),
            "recording": s.sample_id,
        }
        for s, c in zip(samples, chosen, strict=True)
    ]
    real = [s.reference for s in samples]
    text, _ = evaluator.caption_embeddings(
        collect_scorable_set(Split.VALIDATION, samples, chosen, real, {})
    )
    return rows, evaluator.compute_motion_embeddings(real), text


def generate_motions(model, evaluator, rows, sampling):
    motions: list[np.ndarray] = [np.empty(0)] * len(rows)
    lengths = [argparse.Namespace(token_len=r["steps"]) for r in rows]
    for steps, group in pop.token_length_batches(lengths, BATCH):
        batch = model.generate_batch(
            [rows[i]["caption"] for i in group],
            steps,
            sampling,
            seeds=[rows[i]["seed"] for i in group],
        )
        for i, item in zip(group, batch, strict=True):
            motion = evaluator.resources.denormalize(item.motion.features.cpu().numpy())
            motions[i] = np.asarray(motion)
            if motions[i].shape != (steps * 2, 263) or not np.isfinite(motions[i]).all():
                raise RuntimeError(f"row {i}: the motion is not finite or has the wrong length")
    return motions


def score_twin(motions, evaluator, rows, reference, text):
    embedded = evaluator.compute_motion_embeddings(motions)
    quality = [motion_quality_metrics(recover_skeleton(m)) for m in motions]
    per = {
        "emb": embedded,
        "slide": np.array([q["foot_skate_m_per_s"] for q in quality]),
        "jerk": np.array([q["mean_jerk_cm_per_frame3"] for q in quality]),
        "hits": hits(text, embedded),
    }
    result = {
        "fid": fid(reference, embedded, False),
        "r_top1": float(np.nanmean(per["hits"])),
        "slide_m_s": float(per["slide"].mean()),
        "jerk_cm_per_frame3": float(per["jerk"].mean()),
        "crossing": crossing_rates(motions),
        "prompt": prompt_scores(text, embedded, [r["caption"] for r in rows]),
    }
    return result, per


def compare(results, per, rows, reference, count):
    _, group = np.unique([r["recording"] for r in rows], return_inverse=True)
    draws = np.random.default_rng(SEED).integers(group.max() + 1, size=(count, group.max() + 1))
    m, t = (per[name] for name in TWINS)
    a, b = (results[name] for name in TWINS)
    pairs = fid_draws(reference, (m["emb"], t["emb"]), group, draws)
    out = {
        "fid": summary(a["fid"] - b["fid"], pairs),
        "r1_pp": summary(a["r_top1"] - b["r_top1"], paired((m["hits"], t["hits"]), group, draws)),
    }
    for key in PAIRED_KEYS:
        point = m[key].mean() - t[key].mean()
        out[key] = summary(point, paired((m[key], t[key]), group, draws))
    return out


def run_twin(name, app, evaluator, lock, inputs, out):
    rows, reference, text = inputs
    tokenizer = app.models.load_tokenizer(Path(lock["tokenizer"]))
    model = app.models.load_text_to_motion_generator(
        name,
        Path(lock["generators"][name]),
        tokenizer,
        tokenizer_checkpoint=Path(lock["tokenizer"]),
    ).eval()
    motions = generate_motions(model, evaluator, rows, SamplingConfig(**lock["sampling"]))
    joints = [recover_skeleton(m).astype(np.float32) for m in motions]
    np.savez(out / f"{name}_joints.npz", joints=np.concatenate(joints), frames=[*map(len, joints)])
    result, per = score_twin(motions, evaluator, rows, reference, text)
    np.savez(out / f"{name}_scores.npz", **per)
    return result, per


@torch.inference_mode()
def main():
    args = parse_args(sys.argv[1:])
    started = time.time()
    lock = checked_lock(args.lock)
    pop.check()
    app = ApplicationBootstrap.from_config(lock["config"], seed=SEED)
    evaluator = app.create_humanml3d_generation_evaluator()
    inputs = cached_inputs() if args.split == "test" else validation_inputs(evaluator)
    args.out.mkdir(parents=True, exist_ok=True)
    results, per = {"split": args.split, "lock": lock, "segments": len(inputs[0])}, {}
    for name in TWINS:
        results[name], per[name] = run_twin(name, app, evaluator, lock, inputs, args.out)
        print(name, json.dumps(results[name]), round(time.time() - started), flush=True)
        torch.cuda.empty_cache()
    (args.out / "scores.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    results["mamba_minus_transformer"] = compare(results, per, inputs[0], inputs[1], args.draws)
    results["seconds"] = time.time() - started
    (args.out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results["mamba_minus_transformer"], indent=2))


if __name__ == "__main__":
    main()
