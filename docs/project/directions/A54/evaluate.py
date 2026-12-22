import csv
import hashlib
import json
import os
from pathlib import Path

import torch
from actions import features, hits
from avatars import recover_skeleton, seeded_sampling_uniforms, stream_seeds
from baseline import ApplicationBootstrap, entries, guard, seed_everything
from probe import yaw

from text2motion.app.requests.serve import StudioRequest
from text2motion.app.stages.serve import (
    load_inference_pipeline,
    load_studio_config,
    prepare_studio_request,
)
from text2motion.generation.contracts import SamplingConfig, StreamAnchors
from text2motion.generation.decoder import StreamingMotionDecoder

ROOT = Path(__file__).parent
DEST = Path("runs/outputs/A54")
PROMPTS = (
    "someone makes a half turn on the spot",
    "the person turns around in place",
    "someone walks straight ahead",
    "the person remains motionless",
)


@torch.no_grad()
def run(entry, version):
    args = StudioRequest(config=entry.config, model=entry.name + ":a34-heading")
    app = prepare_studio_request(
        ApplicationBootstrap.from_config(entry.config, device="cuda"),
        args,
        load_studio_config(args),
    )
    if version != "A34":
        out = DEST.parent / version
        path = out / (entry.name + ("-pilot.pt" if version == "A50" else ".pt"))
        if version == "A53":
            digest = json.loads((out / "adapt-result.json").read_text())[entry.name]["sha256"]
        else:
            with (ROOT.parent / "A50/results.csv").open() as f:
                digest = next(
                    r["sha256"] for r in csv.DictReader(f) if r["system"] == "pilot-" + entry.name
                )
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        args.ckpt = path
    pipeline = load_inference_pipeline(app, args)
    decoder = pipeline.decoder
    assert decoder.correct_heading
    plain = StreamingMotionDecoder(
        decoder.tokenizer,
        decoder.downsample,
        decoder.mean,
        decoder.std,
        decoder.chunk_tokens,
        decoder.left_context,
        decoder.lookahead,
    )
    model = pipeline.generator.token_generator
    seed_everything(2026, deterministic=True)
    seeds = stream_seeds(250032)[-32:]
    rows = []
    for offset in range(0, 32, 4):
        guard()
        text = pipeline.generator.text_encoder(list(PROMPTS)).repeat_interleave(4, dim=0)
        draws = seeded_sampling_uniforms(
            seeds[offset : offset + 4], 40, model.cfg.num_codebooks, text.device
        )
        tokens = list(
            model.stream_token_indices(
                text,
                40,
                SamplingConfig(),
                torch.cat([draws] * 4),
                StreamAnchors(every=8, context=16),
            )
        )
        before = torch.cat(list(plain.stream_tokens(tokens)), dim=1)
        after = torch.cat(list(decoder.stream_tokens(tokens)), dim=1)
        assert torch.equal(before[..., 1:], after[..., 1:])
        torch.testing.assert_close(
            after[..., 0],
            decoder.decode_tokens(torch.stack(tokens, dim=1))[..., 0],
            rtol=0.001,
            atol=0.0002,
        )
        for i, (old, new) in enumerate(zip(before.cpu().numpy(), after.cpu().numpy(), strict=True)):
            row = dict(
                version=version, model=entry.name, prompt=i // 4, seed=int(seeds[offset + i % 4])
            )
            for name, data in (("legacy", old), ("corrected", new)):
                j = recover_skeleton(data)
                row[name] = round(yaw(j), 4)
                row[name + "_turn"] = int(hits(features(j))[3])
            rows.append(row)
    print(version, entry.name, len(rows), flush=True)
    return rows


if __name__ == "__main__":
    (DEST / (os.environ["A54_TAG"] + ".pid")).write_text(str(os.getpid()))
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.74)
    models = entries()
    result = [
        row
        for v in ("A34", "A50", "A53")
        for n in ("mamba", "transformer")
        for row in run(models["a34-" + n], v)
    ]
    with (ROOT / "generated.csv").open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(result[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(result)
    (DEST / "evaluate-result.json").write_text(json.dumps(result))
