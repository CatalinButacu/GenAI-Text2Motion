import csv
import json
from pathlib import Path

import numpy as np
import torch
from actions import features, hits
from adapt import DEST, ROOT
from avatars import recover_skeleton
from baseline import ApplicationBootstrap, entries


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    entry = entries()["a34-mamba"]
    app = ApplicationBootstrap.from_config(entry.config, device="cpu")
    net = app.models.load_tokenizer(Path(entry.tokenizer_ckpt)).network.eval()
    view = app.config.paths.hml3d_out_dir
    assert view is not None
    samples = json.loads((DEST / "windows.json").read_text())[192:256]
    raw = np.stack(
        [np.load(view / "new_joint_vecs" / (key + ".npy"))[s : s + 80] for key, s, _ in samples]
    )
    mean, std = np.load(view / "Mean.npy"), np.load(view / "Std.npy")
    x = torch.tensor((raw - mean) / std, dtype=torch.float32)
    decoded = (
        torch.cat([net.decode(net.encode(chunk).long()) for chunk in x.split(8)]).numpy() * std
        + mean
    )
    assert decoded.shape == raw.shape
    with (ROOT / "reconstruction.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            (
                "clip",
                "action",
                "original",
                "reconstructed",
                "angle_before",
                "angle_after",
                "speed_before",
                "speed_after",
                "hip_before",
                "hip_after",
            )
        )
        for i, (key, _, _) in enumerate(samples):
            index = 3 if i < 32 else 4
            joints = [recover_skeleton(a[i]) for a in (raw, decoded)]
            measurements = [features(x) for x in joints]
            results: list[float] = [int(hits(x)[index]) for x in measurements]
            results.extend(x[k] for k in ("angle", "speed") for x in measurements)
            for x in joints:
                hips = x[:, 2] - x[:, 1]
                heading = np.unwrap(np.arctan2(hips[:, 2], hips[:, 0]))
                results.append(float(abs(np.degrees(heading[-8:].mean() - heading[:8].mean()))))
            writer.writerow((key, ("turn", "wave")[index - 3], *results))


if __name__ == "__main__":
    main()
