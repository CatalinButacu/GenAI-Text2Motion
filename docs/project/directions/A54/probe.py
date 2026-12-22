import csv
import json
from pathlib import Path

import numpy as np
import torch
from actions import features, hits
from avatars import recover_skeleton
from baseline import ApplicationBootstrap, entries

ROOT = Path(__file__).parent


def yaw(j):
    across = j[:, 17] - j[:, 16]
    heading = np.unwrap(np.arctan2(across[:, 2], across[:, 0]))
    return float(np.degrees(heading[-8:].mean() - heading[:8].mean()))


def select(view):
    old = json.loads(Path("runs/outputs/A53/windows.json").read_text())
    excluded = {r[0] for r in old} | {
        s.removeprefix("M") for s in (view / "train_legal.txt").read_text().splitlines()
    }
    for key, s, _ in old[192:224]:
        yield "original", key, s
    for key in sorted(set((view / "val_strict.txt").read_text().splitlines()) - excluded):
        if not key or key.startswith("M"):
            continue
        x = np.load(view / "new_joint_vecs" / (key + ".npy"))
        if len(x) < 80:
            continue
        joints = recover_skeleton(x)
        straight = None
        for s in range(0, len(x) - 79, 8):
            f = features(joints[s : s + 80])
            if hits(f)[3]:
                yield "turn", key, s
                break
            if straight is None and f["angle"] < 10 and hits(f)[1]:
                straight = s
        else:
            if straight is not None:
                yield "straight", key, straight


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    entry = entries()["a34-mamba"]
    app = ApplicationBootstrap.from_config(entry.config, device="cpu")
    net = app.models.load_tokenizer(Path(entry.tokenizer_ckpt)).network.eval()
    view = app.config.paths.hml3d_out_dir
    assert view is not None
    samples = list(select(view))
    mean, std = np.load(view / "Mean.npy"), np.load(view / "Std.npy")
    rows = []
    for offset in range(0, len(samples), 8):
        batch = samples[offset : offset + 8]
        raw = np.stack(
            [np.load(view / "new_joint_vecs" / (k + ".npy"))[s : s + 80] for _, k, s in batch]
        )
        x = torch.tensor((raw - mean) / std, dtype=torch.float32)
        ids = net.encode(x).long()
        plain = net.decode(ids)
        fixed = net.decode_with_heading(ids)
        torch.testing.assert_close(fixed, net(x).reconstruction, atol=1e-4, rtol=1e-4)
        assert torch.equal(plain[..., 1:], fixed[..., 1:])
        for i, (group, k, s) in enumerate(batch):
            row = dict(group=group, clip=k, frame=s)
            for name, data in (
                ("raw", raw[i]),
                ("legacy", plain[i].numpy() * std + mean),
                ("head", fixed[i].numpy() * std + mean),
            ):
                joints = recover_skeleton(data)
                row[name] = round(yaw(joints), 4)
                row[name + "_turn"] = int(hits(features(joints))[3])
            rows.append(row)
    for group in ("original", "turn", "straight"):
        sub = [r for r in rows if r["group"] == group]
        print(group, len(sub))
        for key in ("raw", "legacy", "head"):
            print(
                key,
                sum(r[key + "_turn"] for r in sub),
                round(np.median([abs(r[key]) for r in sub]), 2),
                round(np.mean([abs(r[key] - r["raw"]) for r in sub]), 2),
            )
    with (ROOT / "yaw.csv").open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
