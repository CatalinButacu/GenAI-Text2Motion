# .\.venv\Scripts\python.exe scripts/evaluation/select_checkpoint.py --metrics runs/logs/train/<run>/metrics.jsonl --ckpt runs/checkpoints/generator/r320_map_mamba.pt
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

FID_GUARD = 0.5
TEXT_METRIC = "r_top3"


def validation_checks(lines: list[str]) -> list[dict]:
    checks = {}
    for line in lines:
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("split") == "val" and "fid" in record:
            checks[int(record["epoch"])] = record
    if not checks:
        raise ValueError("no validation checks in the metrics file")
    return [checks[epoch] for epoch in sorted(checks)]


def select_text_check(
    checks: list[dict], guard: float, metric: str, saved: set[int] | None = None
) -> dict:
    if guard < 0:
        raise ValueError(f"the FID guard must be >= 0, got {guard}")
    best_fid = min(check["fid"] for check in checks)
    allowed = [
        check
        for check in checks
        if check["fid"] <= best_fid + guard and (saved is None or int(check["epoch"]) in saved)
    ]
    if not allowed:
        raise ValueError(f"no saved check within FID {best_fid:.4f} + {guard}")
    return max(allowed, key=lambda check: (check[metric], -check["fid"]))


def check_path(checkpoint: Path, epoch: int) -> Path:
    return checkpoint.with_name(f"{checkpoint.stem}_check{epoch:03d}.pt")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="pick the text checkpoint: best R@3 within an FID guard"
    )
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--guard", type=float, default=FID_GUARD)
    parser.add_argument("--metric", default=TEXT_METRIC)
    args = parser.parse_args()
    checks = validation_checks(args.metrics.read_text(encoding="utf-8").splitlines())
    saved = {int(c["epoch"]) for c in checks if check_path(args.ckpt, int(c["epoch"])).exists()}
    if not saved:
        raise FileNotFoundError(f"no check bundles next to {args.ckpt} (train with --keep_checks)")
    chosen = select_text_check(checks, args.guard, args.metric, saved)
    path = check_path(args.ckpt, int(chosen["epoch"]))
    summary = {key: chosen[key] for key in ("epoch", "fid", "r_top1", "r_top3")}
    print(json.dumps({"checkpoint": str(path), **summary}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
