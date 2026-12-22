# .\.venv\Scripts\python.exe docs/paper/audit/tokenizer_causality.py
import json
from pathlib import Path

import numpy as np
import torch

from text2motion.app.runtime.context import ApplicationBootstrap

CONFIG = "configs/generator/studio_a34/rvq.yaml"
VIEW = Path("runs/outputs/A34/view")
CLIPS, FRAMES, CUTS = 32, 80, (16, 40, 64)


@torch.no_grad()
def main():
    torch.manual_seed(2026)
    lock = json.loads(Path("runs/outputs/A34/T10/lock.json").read_text())["checkpoints"]
    app = ApplicationBootstrap.from_config(CONFIG, device="cpu")
    net = app.models.load_tokenizer(Path(lock["rvq"]["path"])).network.eval()
    mean, std = np.load(VIEW / "Mean.npy"), np.load(VIEW / "Std.npy")
    ids = sorted(
        s for s in (VIEW / "val_strict.txt").read_text().splitlines() if s and not s.startswith("M")
    )
    clips = []
    for key in ids:
        x = np.load(VIEW / "new_joint_vecs" / (key + ".npy"))
        if len(x) >= FRAMES:
            clips.append((x[:FRAMES] - mean) / std)
        if len(clips) == CLIPS:
            break
    x = torch.tensor(np.stack(clips), dtype=torch.float32)
    base = net.encode(x).long()
    frames = net.decode(base)
    headed = net.decode_with_heading(base)
    checks = 0
    for cut in CUTS:
        changed = x.clone()
        changed[:, cut:] = torch.randn_like(changed[:, cut:])
        tokens = net.encode(changed).long()
        keep = cut // 2
        assert torch.equal(tokens[:, :keep], base[:, :keep]), ("encoder", cut)
        assert not torch.equal(tokens, base), ("future change had no effect", cut)
        swapped = base.clone()
        swapped[:, keep:] = torch.randint_like(swapped[:, keep:], 1024)
        out = net.decode(swapped)
        assert torch.equal(out[:, :cut], frames[:, :cut]), ("decoder", cut)
        out = net.decode_with_heading(swapped)
        assert torch.equal(out[:, :cut], headed[:, :cut]), ("heading decoder", cut)
        checks += 3
    print(
        f"{len(clips)} validation clips, {checks} checks: past tokens and past frames unchanged when the future changes"
    )


if __name__ == "__main__":
    main()
