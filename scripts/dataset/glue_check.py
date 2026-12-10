# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/dataset/glue_check.py --parts data/view20 tokenizer/causal_heading_d2 generator/rotary_w320 --out runs/outputs/long_train/glue_check.json
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from text2motion.app.config.parts import with_parts_config
from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.dataset.long.builders import GluedTimeline
from text2motion.dataset.long.contracts import MotionPiece
from text2motion.dataset.long.gluers import rest_pose
from text2motion.dataset.long.registry import GLUERS, MATCHERS, make
from text2motion.dataset.long.seams import real_window_scores, seam_scores
from text2motion.motion.recovery import recover_skeleton

SEED = 2026
GLUER_NAMES = ("cut", "blend", "rest")
MATCHER_NAMES = ("random", "nearest")


def train_pieces(root: Path, limit: int, rng: np.random.Generator) -> tuple[MotionPiece, ...]:
    names = (root / "train.txt").read_text(encoding="utf-8").split()
    chosen = rng.choice(names, size=min(limit, len(names)), replace=False)
    pieces = []
    for name in chosen:
        path = root / "new_joint_vecs" / f"{name}.npy"
        if path.exists():
            pieces.append(MotionPiece(np.load(path).astype(np.float32), "", str(name)))
    if not pieces:
        raise FileNotFoundError(f"no training clips under {root}")
    return tuple(pieces)


def summarise(scores: list[dict[str, float]]) -> dict[str, float]:
    peak = np.array([s["peak_jerk"] for s in scores])
    area = np.array([s["area_jerk"] for s in scores])
    return {
        "windows": len(scores),
        "peak_jerk_median": float(np.median(peak)),
        "peak_jerk_p90": float(np.percentile(peak, 90)),
        "area_jerk_median": float(np.median(area)),
    }


def make_gluer(name: str, pieces: tuple[MotionPiece, ...]):
    if name == "rest":
        return make(GLUERS, name, rest=rest_pose(np.stack([p.features[0] for p in pieces])))
    return make(GLUERS, name)


def make_matcher(name: str, pieces: tuple[MotionPiece, ...]):
    if name == "nearest":
        return make(MATCHERS, name, starts=np.stack([p.features[0] for p in pieces]))
    return make(MATCHERS, name, count=len(pieces))


def score_arm(args, pieces, gluer_name: str, matcher_name: str) -> dict[str, float]:
    rng = np.random.default_rng(SEED)
    builder = GluedTimeline(
        pieces,
        make_gluer(gluer_name, pieces),
        make_matcher(matcher_name, pieces),
        args.target_frames,
    )
    scores = []
    for _ in range(args.sequences):
        sequence = builder.build(rng)
        scores += seam_scores(
            sequence.features, sequence.seam_frames(), args.half_window, recover_skeleton
        )
    return summarise(scores)


def main() -> None:
    parser = argparse.ArgumentParser(description="score glued seams against real motion")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pieces", type=int, default=2000)
    parser.add_argument("--sequences", type=int, default=64)
    parser.add_argument("--target_frames", type=int, default=800)
    parser.add_argument("--half_window", type=int, default=10)
    args = parser.parse_args(with_parts_config(sys.argv[1:]))
    if args.out.exists():
        raise FileExistsError(f"{args.out}: choose a new output path")
    app = ApplicationBootstrap.from_config(args.config, device="cpu", seed=SEED)
    root = app.create_motion_repository().root
    pieces = train_pieces(root, args.pieces, np.random.default_rng(SEED))
    report = {
        "real": summarise(
            real_window_scores(
                [p.features for p in pieces],
                args.half_window,
                recover_skeleton,
                np.random.default_rng(SEED),
            )
        )
    }
    for gluer_name in GLUER_NAMES:
        for matcher_name in MATCHER_NAMES:
            report[f"{gluer_name}+{matcher_name}"] = score_arm(
                args, pieces, gluer_name, matcher_name
            )
            print(gluer_name, matcher_name, report[f"{gluer_name}+{matcher_name}"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"settings": vars(args) | {"out": str(args.out)}, "scores": report}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
