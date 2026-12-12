# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/benchmarks/tokenizer_inference.py --out runs/outputs/benchmarks/tokenizer_inference_cpu.json
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.tokenization.network.base import TokenizerNetwork

SECONDS = 10.0
ROUNDS = 5
THREADS = 4
SETS = (
    ("configs/pilot_walkrun", "runs/checkpoints/tokenizer/pwr_{name}.pt"),
    ("configs/grid", "runs/checkpoints/tokenizer/{name}.pt"),
)


def trained_tokenizers() -> list[tuple[str, Path, Path]]:
    found = []
    for folder, pattern in SETS:
        for config in sorted(Path(folder).glob("*.yaml")):
            checkpoint = Path(pattern.format(name=config.stem))
            if checkpoint.is_file():
                found.append((config.stem, config, checkpoint))
    if not found:
        raise FileNotFoundError("no trained tokenizer checkpoints found")
    return found


def load_tokenizer(config: Path, checkpoint: Path) -> tuple[TokenizerNetwork, int]:
    app = ApplicationBootstrap.from_config(config, device="cpu", seed=2026)
    module = app.models.create_tokenizer_network()
    module.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return module.eval(), app.config.data.fps


def parameter_counts(module: TokenizerNetwork) -> dict[str, int]:
    total = sum(p.numel() for p in module.parameters())
    encoder = sum(p.numel() for p in module.encoder.parameters()) + sum(
        p.numel() for p in module.pre_q.parameters()
    )
    return {"encoder": encoder, "decoder": total - encoder, "total": total}


def timed(function, argument) -> float:
    start = time.perf_counter()
    function(argument)
    return time.perf_counter() - start


@torch.no_grad()
def one_round(module: TokenizerNetwork, fps: int) -> tuple[float, float, int]:
    frames = int(SECONDS * fps) // module.downsample * module.downsample
    motion = torch.randn(1, frames, 263)
    indices = module.encode(motion)
    return timed(module.encode, motion), timed(module.decode, indices), frames // module.downsample


def summary(
    name: str, module: TokenizerNetwork, fps: int, rounds: list[tuple[float, float, int]]
) -> dict:
    encode = statistics.median(r[0] for r in rounds)
    decode = statistics.median(r[1] for r in rounds)
    tokens = rounds[0][2]
    return {
        "name": name,
        "fps": fps,
        "frames_per_token": module.downsample,
        "tokens_per_second": tokens / SECONDS,
        **{f"params_{k}": v for k, v in parameter_counts(module).items()},
        "encode_ms_per_10s": 1000 * encode,
        "decode_ms_per_10s": 1000 * decode,
        "decode_ms_per_token": 1000 * decode / tokens,
        "decode_realtime_factor": SECONDS / decode,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CPU inference speed and size of every trained tokenizer"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(THREADS)
    models = {
        name: load_tokenizer(config, checkpoint)
        for name, config, checkpoint in trained_tokenizers()
    }
    rounds: dict[str, list] = {name: [] for name in models}
    for _ in range(ROUNDS + 1):
        for name, (module, fps) in models.items():
            rounds[name].append(one_round(module, fps))
    report = [summary(name, *models[name], rounds[name][1:]) for name in models]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {"device": "cpu", "threads": THREADS, "seconds": SECONDS, "rows": report}, indent=1
        ),
        "utf-8",
    )
    for row in sorted(report, key=lambda r: r["decode_ms_per_10s"]):
        print(
            f"{row['name']:24} {row['fps']:>3} fps {row['frames_per_token']:>2} fr  dec {row['params_decoder'] / 1e6:5.1f}M  "
            f"enc {row['encode_ms_per_10s']:6.1f} ms  dec {row['decode_ms_per_10s']:6.1f} ms/10s  "
            f"{row['decode_ms_per_token']:5.2f} ms/token  x{row['decode_realtime_factor']:.0f} real time"
        )


if __name__ == "__main__":
    main()
