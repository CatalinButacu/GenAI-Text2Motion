# .\.venv\Scripts\python.exe -m scripts.evaluation.freeze_action_score --help
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scripts.evaluation.action_accuracy import ActionAccuracy, fit_classifier

from text2motion.app.config.parts import with_parts_config
from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.evaluation.contracts import EvaluationSample
from text2motion.evaluation.evaluator import HumanMl3dGenerationEvaluator
from text2motion.evaluation.metrics import clip_set_digest
from text2motion.evaluation.reports import calculate_run_metrics
from text2motion.generation.contracts import Backbone, SamplingConfig
from text2motion.motion.contracts import Split
from text2motion.motion.storage import listed_clip_ids

SEED = 2026
MAP = Path(r"docs\paper\pics\verb_cluster_map.csv")
CLASSES = tuple(str(index) for index in range(10))
EMBED_BATCH = 64


def caption_class(tokens: list[str], verbs: dict[str, str]) -> str | None:
    classes = {
        verbs[word.lower()]
        for word, tag in map(split_token, tokens)
        if tag == "VERB" and word.lower() in verbs
    }
    return next(iter(classes)) if len(classes) == 1 else None


def split_token(token: str) -> tuple[str, str]:
    word, _, tag = token.rpartition("/")
    return word, tag


def sample_class(sample: EvaluationSample, verbs: dict[str, str]) -> str | None:
    parsed = [caption_class(tokens, verbs) for tokens in sample.caption_tokens]
    classes = set(parsed) - {None}
    return next(iter(classes)) if len(classes) == 1 else None


def canonical_id(clip: str) -> str:
    return clip.removeprefix("M")


def legal_probe_ids(evaluator: HumanMl3dGenerationEvaluator) -> tuple[str, ...]:
    resources = evaluator.resources
    legal = set(
        map(canonical_id, listed_clip_ids(resources.motion_dataset_dir / "train_legal.txt"))
    )
    train = tuple(clip for clip in resources.clip_ids(Split.TRAIN) if canonical_id(clip) in legal)
    val = set(map(canonical_id, resources.clip_ids(Split.VALIDATION)))
    if overlap := val.intersection(map(canonical_id, train)):
        raise ValueError(f"probe train and validation share clip {min(overlap)}")
    if not train:
        raise ValueError("no legal HumanML3D training clips for the action probe")
    return train


def fit_probe(evaluator: HumanMl3dGenerationEvaluator, verbs: dict[str, str]) -> ActionAccuracy:
    samples, dropped = evaluator.evaluation_samples(Split.TRAIN, None, legal_probe_ids(evaluator))
    print(f"probe train samples={len(samples)}, dropped={dropped}")
    labeled = [(sample, label) for sample in samples if (label := sample_class(sample, verbs))]
    if not labeled:
        raise ValueError("no train samples have an unambiguous verb cluster")
    vectors = [
        evaluator.compute_motion_embeddings(
            [sample.reference for sample, _ in labeled[start : start + EMBED_BATCH]]
        )
        for start in range(0, len(labeled), EMBED_BATCH)
    ]
    labels = np.asarray([int(label) for _, label in labeled], dtype=np.int64)
    classifier = fit_classifier(np.concatenate(vectors), labels, len(CLASSES))
    return ActionAccuracy(CLASSES, classifier, evaluator.compute_motion_embeddings)


def verb_map() -> dict[str, str]:
    with MAP.open(encoding="utf-8") as stream:
        verbs = {row["verb"]: row["class_10"] for row in csv.DictReader(stream)}
    if set(verbs.values()) != set(CLASSES):
        raise ValueError(f"{MAP}: expected all ten verb clusters")
    return verbs


def score_action(
    probe: ActionAccuracy, reference: np.ndarray, generated: np.ndarray, token_lists, verbs
) -> dict:
    labeled = [
        (i, int(label))
        for i, tokens in enumerate(token_lists)
        if (label := caption_class(tokens[0], verbs)) is not None
    ]
    if not labeled:
        raise ValueError("no validation captions have an unambiguous verb cluster")
    rows, labels = np.asarray(labeled, dtype=np.int64).T
    return {
        "clips": len(rows),
        "class_counts": np.bincount(labels, minlength=len(CLASSES)).tolist(),
        "real_motion": probe.score_embeddings(reference[rows], labels),
        "generated_motion": probe.score_embeddings(generated[rows], labels),
    }


def verify_budget(paths: list[Path], epochs: int) -> dict:
    phases = []
    for path in paths:
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        reached, steps = saved["epoch"] + 1, saved["scheduler"]["last_epoch"]
        if reached != epochs or steps != saved["total_steps"] or steps <= 0:
            raise RuntimeError(f"{path}: stopped at epoch {reached} and {steps} optimizer steps")
        phases.append(steps)
    if len(set(phases)) != 1:
        raise RuntimeError(f"phase optimizer-step mismatch: {phases}")
    return {"phase_optimizer_steps": phases[0], "optimizer_steps_per_arm": 2 * phases[0]}


def score_pair(args: argparse.Namespace) -> dict:
    budget = verify_budget(args.phase_states, args.phase_epochs)
    app = ApplicationBootstrap.from_config(args.config, seed=SEED)
    if app.config.data.sources != ("humanml3d",) or app.config.data.train_list != "train_legal.txt":
        raise ValueError("action scoring needs the HumanML3D-only legal training recipe")
    evaluator = app.create_humanml3d_generation_evaluator()
    verbs = verb_map()
    probe = fit_probe(evaluator, verbs)
    tokenizer = app.models.load_tokenizer(args.tokenizer_ckpt)
    results = {
        arm: score_arm(args, path, app, evaluator, probe, verbs, tokenizer)
        for arm, path in zip(("BASE", "FREEZE"), args.ckpts, strict=True)
    }
    if results["BASE"]["sample_ids"] != results["FREEZE"]["sample_ids"]:
        raise RuntimeError("arms generated different validation sample populations")
    sample_ids = results["BASE"].pop("sample_ids")
    results["FREEZE"].pop("sample_ids")
    return {
        **budget,
        "sample_ids": sample_ids,
        "split": "validation",
        "seed": SEED,
        "backbone": args.backbone.value,
        "verb_map": str(MAP),
        "arms": results,
    }


@torch.inference_mode()
def score_arm(args, path, app, evaluator, probe, verbs, tokenizer) -> dict:
    model = app.models.load_text_to_motion_generator(
        args.backbone, path, tokenizer, tokenizer_checkpoint=args.tokenizer_ckpt
    )
    samples = evaluator.generate_evaluation_set(
        model, Split.VALIDATION, args.max_clips, SamplingConfig(), args.batch_size
    )
    if samples.dropped["empty_generation"]:
        raise RuntimeError(f"{path}: generated an incomplete validation population")
    reference = evaluator.compute_motion_embeddings(samples.reference)
    generated = evaluator.compute_motion_embeddings(samples.generated)
    metrics = calculate_run_metrics(
        reference, generated, *evaluator.caption_embeddings(samples), np.random.default_rng(SEED)
    )
    return {
        "checkpoint": str(path),
        "sample_ids": samples.sample_ids,
        "fid": metrics["fid"],
        "r_at_1": metrics["r_top1"],
        "dropped": samples.dropped,
        "reference_digest": clip_set_digest(samples.reference),
        "action": score_action(probe, reference, generated, samples.token_lists, verbs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score equal-budget freeze arms on validation")
    parser.add_argument("--config", required=True)
    parser.add_argument("--backbone", type=Backbone, required=True)
    parser.add_argument("--tokenizer_ckpt", type=Path, required=True)
    parser.add_argument("--ckpts", nargs=2, type=Path, required=True)
    parser.add_argument("--phase_states", nargs=4, type=Path, required=True)
    parser.add_argument("--phase_epochs", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max_clips", type=int, default=730)
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args(with_parts_config(sys.argv[1:]))
    if args.out.exists():
        raise FileExistsError(args.out)
    result = score_pair(args)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(
        {
            arm: (row["fid"], row["r_at_1"], row["action"]["generated_motion"])
            for arm, row in result["arms"].items()
        }
    )


if __name__ == "__main__":
    main()
