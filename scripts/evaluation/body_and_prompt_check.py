# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/evaluation/body_and_prompt_check.py --config configs/generator/studio_a34/heading.yaml --twin mamba --checkpoint a34_mamba_check080 --out runs/outputs/A58/T16/final_mamba_a34.json
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from types import MappingProxyType

import numpy as np
import torch

from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.evaluation.metrics import fid, own_caption_ranks
from text2motion.evaluation.quality.rates import clip_quality
from text2motion.generation.contracts import SamplingConfig
from text2motion.motion.contracts import Split
from text2motion.motion.recovery import recover_skeleton

SEED = 2026
SHUFFLES = 40
SAMPLES_PER_BONE = 12
TOKENIZER = Path("runs/checkpoints/tokenizer/a34_rvq_check100.pt")
CONTACTS = MappingProxyType(
    {
        "forearm_torso": (((18, 20), (0, 9)), ((19, 21), (0, 9)), 0.12),
        "forearm_thigh": (((18, 20), (1, 4)), ((19, 21), (2, 5)), 0.08),
        "forearm_forearm": (((18, 20), (19, 21)), ((18, 20), (19, 21)), 0.06),
        "forearm_head": (((18, 20), (12, 15)), ((19, 21), (12, 15)), 0.10),
        "shin_shin": (((4, 7), (5, 8)), ((4, 7), (5, 8)), 0.07),
    }
)
ACTIONS = MappingProxyType(
    {
        "walk": r"\bwalk",
        "run_jog": r"\b(run|runs|running|jog)",
        "turn": r"\b(turn|spin|rotat)",
        "jump_hop": r"\b(jump|hop|leap)",
        "kick": r"\bkick",
        "sit": r"\b(sit|sits|sitting|seated)\b",
        "wave": r"\b(wave|waves|waving)\b",
        "arms_hands": r"\b(arm|arms|hand|hands)\b",
        "left_or_right": r"\b(left|right)\b",
        "dance": r"\bdanc",
        "bend_pick": r"\b(bend|bends|bending|pick|picks|picking)\b",
        "details": r"\b(turn|spin|rotat|then\b|(arm|arms|hand|hands|left|right)\b)",
        "two_steps_then": r"\b(then|and then|before|after)\b",
    }
)


def points(joints: np.ndarray, bone: tuple[int, int]) -> np.ndarray:
    share = np.linspace(0, 1, SAMPLES_PER_BONE)[None, :, None]
    return joints[:, None, bone[0]] * (1 - share) + joints[:, None, bone[1]] * share


def closest(joints: np.ndarray, first: tuple[int, int], second: tuple[int, int]) -> np.ndarray:
    gap = points(joints, first)[:, :, None] - points(joints, second)[:, None]
    return np.linalg.norm(gap, axis=-1).min(axis=(1, 2))


def crossing_rates(motions: list[np.ndarray]) -> dict[str, float]:
    skeletons = [recover_skeleton(motion) for motion in motions]
    rates, any_hit = {}, [np.zeros(len(joints), dtype=bool) for joints in skeletons]
    for name, (left, right, limit) in CONTACTS.items():
        hits = [np.minimum(closest(j, *left), closest(j, *right)) < limit for j in skeletons]
        rates[f"{name}_frames_pct"] = round(100 * float(np.concatenate(hits).mean()), 2)
        any_hit = [old | new for old, new in zip(any_hit, hits, strict=True)]
    rates["any_frames_pct"] = round(100 * float(np.concatenate(any_hit).mean()), 2)
    rates["clips_over_5pct_frames_pct"] = round(
        100 * float(np.mean([hit.mean() > 0.05 for hit in any_hit])), 1
    )
    return rates


def prompt_scores(text: np.ndarray, motion: np.ndarray, captions: list[str]) -> dict:
    rng = np.random.default_rng(SEED)
    ranks = np.stack(
        [own_caption_ranks(text, motion, rng.permutation(len(text))) for _ in range(SHUFFLES)]
    )
    scored = ranks >= 0
    hit = ((ranks == 0) & scored).sum(0) / np.maximum(scored.sum(0), 1)
    groups = {"all": np.ones(len(captions), dtype=bool)}
    for name, pattern in ACTIONS.items():
        groups[name] = np.array([bool(re.search(pattern, c.lower())) for c in captions])
    return {
        name: {"clips": int(mask.sum()), "r_top1_pct": round(100 * float(hit[mask].mean()), 1)}
        for name, mask in groups.items()
    }


def reconstruct(network, resources, motions: list[np.ndarray]) -> list[np.ndarray]:
    rebuilt = []
    for motion in motions:
        features = torch.as_tensor(np.asarray(resources.normalize(motion))).float()
        codes = network.encode(features[None].to(resources.device))
        decoded = network.decode_with_heading(codes)[0]
        rebuilt.append(np.asarray(resources.denormalize(decoded.cpu().numpy())))
    return rebuilt


def describe(evaluator, text, reference, motions, captions: list[str]) -> dict:
    embedded = evaluator.compute_motion_embeddings(motions)
    quality = clip_quality(motions, evaluator.resources.data_fps)
    return {
        "fid": round(float(fid(reference, embedded)), 4),
        "jerk": round(quality["quality_20fps_mean_jerk_cm_per_frame3"], 4),
        "slide": round(quality["quality_20fps_foot_skate_m_per_s"], 4),
        "crossing": crossing_rates(motions),
        "prompt": prompt_scores(text, embedded, captions),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--twin", choices=("mamba", "transformer"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--runs", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--references", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    app = ApplicationBootstrap.from_config(args.config, seed=SEED)
    evaluator = app.create_humanml3d_generation_evaluator()
    tokenizer = app.models.load_tokenizer(TOKENIZER)
    model = app.models.load_text_to_motion_generator(
        args.twin,
        Path(f"runs/checkpoints/generator/{args.checkpoint}.pt"),
        tokenizer,
        tokenizer_checkpoint=TOKENIZER,
    ).eval()
    sampling = SamplingConfig(temperature=1.0, top_p=1.0, cfg_scale=6.0, drawn_codes=2)
    report = {"checkpoint": args.checkpoint, "config": args.config, "runs": {}}
    for run in args.runs:
        scored = evaluator.generate_evaluation_set(
            model, Split.VALIDATION, 600, sampling, 32, run=run
        )
        text, _ = evaluator.caption_embeddings(scored)
        reference = evaluator.compute_motion_embeddings(scored.reference)
        rows = {"generated": scored.generated}
        if args.references:
            network = tokenizer.network.to(evaluator.resources.device).eval()
            rows["real"] = scored.reference
            rows["tokenizer"] = reconstruct(network, evaluator.resources, scored.reference)
        report["runs"][run] = {
            name: describe(evaluator, text, reference, motions, scored.captions)
            for name, motions in rows.items()
        }
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("DONE")


if __name__ == "__main__":
    main()
