# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/benchmarks/tokenizer_inference.py --device cpu --out runs/outputs/benchmarks/tokenizer_inference_cpu.json
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.generation.decoder import measure_decoder_context
from text2motion.tokenization.network.base import TokenizerNetwork

SECONDS = 10.0
ROUNDS = 5
THREADS = 4
DEVICES = ("cpu", "cuda")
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


def load_tokenizer(config: Path, checkpoint: Path, device: str) -> tuple[TokenizerNetwork, int]:
    app = ApplicationBootstrap.from_config(config, device=device, seed=2026)
    module = app.models.create_tokenizer_network().to(device)
    module.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return module.eval(), app.config.data.fps


def parameter_counts(module: TokenizerNetwork) -> dict[str, int]:
    total = sum(p.numel() for p in module.parameters())
    encoder = sum(p.numel() for p in module.encoder.parameters())
    encoder += sum(p.numel() for p in module.pre_q.parameters())
    return {"encoder": encoder, "decoder": total - encoder, "total": total}


def timed(function, argument, device: str) -> float:
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    function(argument)
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - start


@torch.no_grad()
def one_round(module: TokenizerNetwork, fps: int, window: int, device: str) -> tuple[float, ...]:
    frames = int(SECONDS * fps) // module.downsample * module.downsample
    motion = torch.randn(1, frames, 263, device=device)
    indices = module.encode(motion)
    step = indices[:, -window:]
    return (
        timed(module.encode, motion, device),
        timed(module.decode, indices, device),
        timed(module.decode, step, device),
        frames // module.downsample,
    )


def summary(name: str, module: TokenizerNetwork, fps: int, context: int, rounds: list) -> dict:
    encode, decode, step = (statistics.median(r[i] for r in rounds) for i in range(3))
    tokens = rounds[0][3]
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
        "stream_context_tokens": context,
        "stream_ms_per_step": 1000 * step,
        "stream_step_budget_ms": 1000 * module.downsample / fps,
    }


def measure(device: str) -> list[dict]:
    models = {
        name: load_tokenizer(config, ckpt, device) for name, config, ckpt in trained_tokenizers()
    }
    contexts = {
        name: measure_decoder_context(module, module.downsample)
        for name, (module, _) in models.items()
    }
    rounds: dict[str, list] = {name: [] for name in models}
    for _ in range(ROUNDS + 1):
        for name, (module, fps) in models.items():
            rounds[name].append(one_round(module, fps, contexts[name][0] + 1, device))
    return [summary(name, *models[name], contexts[name][0], rounds[name][1:]) for name in models]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="size and inference speed of every trained tokenizer"
    )
    parser.add_argument("--device", choices=DEVICES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda asked, but CUDA is not available")
    torch.set_num_threads(THREADS)
    report = measure(args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"device": args.device, "threads": THREADS, "seconds": SECONDS, "rows": report}
    args.out.write_text(json.dumps(meta, indent=1), "utf-8")
    for row in sorted(report, key=lambda r: r["decode_ms_per_10s"]):
        print(
            f"{row['name']:24} dec {row['params_decoder'] / 1e6:5.1f}M  "
            f"enc {row['encode_ms_per_10s']:6.1f} dec {row['decode_ms_per_10s']:6.1f} ms/10s  "
            f"stream ctx {row['stream_context_tokens']:>2} tok, "
            f"{row['stream_ms_per_step']:5.2f} of {row['stream_step_budget_ms']:5.1f} ms"
        )


if __name__ == "__main__":
    main()
