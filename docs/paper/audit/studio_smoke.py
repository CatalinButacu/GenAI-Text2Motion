# .\.venv\Scripts\python.exe docs/paper/audit/studio_smoke.py
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from text2motion.app.service.client import await_motion_server, start_motion_server
from text2motion.app.service.protocol import Release, ServiceAddress

REGISTRY = Path("configs/studio_thesis.yaml")
VERSION = "a34-rvq"
SERVICE = sys.argv[1] if len(sys.argv) > 1 else "configs/service.yml"
ADDRESS = ServiceAddress("127.0.0.1", 8799)
OUT = Path("runs/outputs/studio_smoke")
PROMPT = "a person walks forward"
STEPS = 600


def releases():
    entries = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))["models"]
    chosen = [e for e in entries if e["version"] == VERSION]
    assert {e["name"] for e in chosen} == {"mamba", "transformer"}, chosen
    return [Release(e["config"], e["ckpt"], e["tokenizer_ckpt"], e["name"].upper()) for e in chosen]


def stream(client):
    start, arrivals, frames, states = time.perf_counter(), [], [], []
    for chunk in client.generate(PROMPT, STEPS, 1.0, 0.9, 2.5):
        arrivals.append(time.perf_counter() - start)
        frames.append(chunk.joints)
        states.append(client.last_live)
    return np.concatenate(frames), arrivals, states


def smoke(release):
    log = OUT / f"{release.backbone.lower()}-service.log"
    process = start_motion_server(release, ADDRESS, log, SERVICE)
    try:
        client = await_motion_server(ADDRESS, 240, log, process)
        joints, arrivals, states = stream(client)
        stats = client.last_stats
        client.close()
    finally:
        process.kill()
        process.wait(30)
    np.save(OUT / f"{release.backbone.lower()}-joints.npy", joints)
    return {
        "backbone": release.backbone,
        "ckpt": release.ckpt,
        "hello_ckpt": client.hello.get("ckpt"),
        "frames": int(joints.shape[0]),
        "joint_shape": list(joints.shape[1:]),
        "finite": bool(np.isfinite(joints).all()),
        "chunks": len(arrivals),
        "state_bytes_first_last_max": [
            states[0]["state_bytes"],
            states[-1]["state_bytes"],
            max(s["state_bytes"] for s in states),
        ],
        "live_last": states[-1],
        "model": client.hello.get("model"),
        "first_chunk_s": round(arrivals[0], 3),
        "total_s": round(arrivals[-1], 3),
        "stats": stats,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [smoke(r) for r in releases()]
    (OUT / f"smoke-{Path(SERVICE).stem}.json").write_text(json.dumps(rows, indent=2))
    for row in rows:
        print(json.dumps({k: v for k, v in row.items() if k != "stats"}))
        print(row["stats"])


if __name__ == "__main__":
    main()
