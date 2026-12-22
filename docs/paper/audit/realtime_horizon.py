# $env:PYTHONPATH='D:\thesis\src;D:\thesis'; .\.venv\Scripts\python.exe docs/paper/audit/realtime_horizon.py
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

os.environ["PYTORCH_ALLOC_CONF"] = "roundup_power2_divisions:4"
sys.path.insert(0, "runs/outputs/A34/T13")

import numpy as np
import psutil
import torch
from live import (
    CUES,
    FILLER,
    POL,
    QUERY,
    ROOT,
    SEEDS,
    D,
    SamplingConfig,
    inject,
    load,
    read,
    sample_step,
    seeded_sampling_uniforms,
)

from text2motion.generation.decoder import StreamingMotionDecoder

MINUTES = 18
STEPS = 600 * MINUTES
EVENT = {
    0: 0,
    40: 1,
    **{600 * i - 40: 2 for i in range(1, MINUTES + 1)},
    **{600 * i: 1 for i in range(1, MINUTES)},
}
OUT = Path("runs/outputs/realtime")
BEAT = OUT / "heartbeat"


def gpu_pids():
    listed = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], text=True
    )
    rows = [line.split(",", 1) for line in listed.splitlines() if line.strip()]
    return {pid.strip() for pid, name in rows if not name.strip().lower().endswith("explorer.exe")}


BASELINE = gpu_pids()


def outside_pressure():
    assert psutil.virtual_memory().available >= 4 * 1024**3, "low RAM"
    assert not Path("runs/logs/epic_runner/STOP").exists(), "stop marker"
    new = gpu_pids() - BASELINE - {str(os.getpid())}
    assert not new, f"new GPU process: {new}"


def storage(xs):
    return (
        sum({x.untyped_storage().data_ptr(): x.untyped_storage().nbytes() for x in xs}.values())
        // 16
    )


def run(g, name, dec):
    m = g.token_generator
    keep = POL["continuous"][1]
    texts = [[s for c in CUES for s in [c.a, c.b] * 4], [FILLER] * 16, [QUERY] * 16]
    draws = seeded_sampling_uniforms(SEEDS, STEPS, 8, "cuda").repeat_interleave(2, 0)
    ring, past = deque(maxlen=max(1, keep)), deque(maxlen=dec.left_context)
    state, rows, chunks = None, [], []
    sync, now = torch.cuda.synchronize, time.perf_counter_ns
    sync()
    for i in range(STEPS):
        if i % 4 == 0:
            pending, begin = [], now()
        if i in EVENT:
            prefix = m.project_text_prefix(g.text_encoder(texts[EVENT[i]]))
            sync()
        tick = now()
        if i == 0:
            h, state = inject(m.backbone, state, prefix, prefix[:, :0])
        else:
            h, state = m.backbone.step(m.embed_motion_tokens(ring[-1]), state)
            if i in EVENT:
                h, state = inject(m.backbone, state, prefix, None)
        tok = sample_step(m, m.predict_token_logits(h), SamplingConfig(), draws, i)
        ring.append(tok)
        pending.append(tok)
        sync()
        duration = now() - tick
        if i % 4 == 3:
            frame = dec.emit(past, pending, 4).cpu()
            chunks.append(now() - begin)
            assert frame.shape == (16, 8, 263) and np.isfinite(frame.numpy()).all()
        rows.append((duration, storage([x for layer in state for x in layer])))
        if i % 600 == 599:
            outside_pressure()
            BEAT.write_text(f"{name} {i + 1}")
            c = np.array(chunks[-150:]) / 1e6
            print(
                name,
                (i + 1) // 600,
                rows[-1][1],
                round(float(np.median(c)), 2),
                round(float(c.max()), 2),
                flush=True,
            )
    np.savez(OUT / f"{name}.npz", rows=np.array(rows), chunks=np.array(chunks))


@torch.no_grad()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev, pipes = load()
    del ev
    torch.cuda.set_per_process_memory_fraction(0.9)
    d = read(D / "T7/decoder.json")
    assert (d["left"], d["right"], d["chunk"]) == (8, 0, 4)
    assert torch.backends.cuda.matmul.allow_tf32
    stats = (
        torch.as_tensor(np.load(ROOT / k), device="cuda", dtype=torch.float32)
        for k in ("Mean.npy", "Std.npy")
    )
    dec = StreamingMotionDecoder(pipes["mamba"].tokenizer.network, 2, *stats, 4, 8, 0)
    for k in ("mamba", "transformer"):
        g = pipes.pop(k)
        if (OUT / f"{k}-continuous.npz").exists():
            del g
            continue
        torch.cuda.empty_cache()
        run(g, k + "-continuous", dec)
        del g
    (OUT / "done.json").write_text(
        json.dumps({"pid": os.getpid(), "device": torch.cuda.get_device_name()})
    )
    print("complete", flush=True)


if __name__ == "__main__":
    main()
