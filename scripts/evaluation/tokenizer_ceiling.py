# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/evaluation/tokenizer_ceiling.py --parts data/view20 tokenizer/causal_heading_d2 generator/rotary_w320 --tokenizer_ckpt runs/checkpoints/tokenizer/tg_fsq_20fps_100ms_e500.pt --out runs/outputs/qa/tokenizer_ceiling.json
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from text2motion.app.config.parts import with_parts_config
from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.motion.contracts import Split
from text2motion.tokenization.reconstruction_metrics import (
    ReconstructionSetup,
    evaluate_tokenizer_reconstruction,
)

SEED = 2026


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="reconstruction FID of a tokenizer: the ceiling for its generator"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--tokenizer_ckpt", type=Path, required=True)
    parser.add_argument("--split", type=Split, default=Split.VALIDATION)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(with_parts_config(argv))
    if args.out.exists():
        raise FileExistsError(f"{args.out}: choose a new output path")
    return args


def main() -> None:
    args = parse_args(sys.argv[1:])
    app = ApplicationBootstrap.from_config(args.config, seed=SEED)
    evaluator = app.create_humanml3d_generation_evaluator()
    tokenizer = app.models.load_tokenizer(args.tokenizer_ckpt)
    network = tokenizer.network.to(app.device).eval()
    repository = app.create_motion_repository()
    metrics = evaluate_tokenizer_reconstruction(
        network,
        ReconstructionSetup(
            root=repository.root,
            scaler=repository.load_scaler(),
            max_frames=app.config.data.max_motion_len,
            device=app.device,
            split=args.split,
            shuffle_seed=SEED,
            reconstruction_fid_scorer=evaluator.calculate_reconstruction_fid,
        ),
    )
    report = {
        "tokenizer_checkpoint": str(args.tokenizer_ckpt),
        "config": args.config,
        "split": args.split.value,
        "seed": SEED,
        "metrics": {key: float(value) for key, value in metrics.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
