# $env:PYTHONPATH='D:\thesis\src'; .\.venv\Scripts\python.exe docs/paper/audit/q1_reference.py
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from text2motion.evaluation.metrics import FEET, FPS
from text2motion.motion.recovery import recover_skeleton

VIEW = Path("runs/outputs/A34/view")
CLIPS = Path("data/splits/registry_v3/clips.csv")
TIMELINES = Path("runs/outputs/A37/cpu/q1_timelines.csv")
OUT = Path(__file__).with_name("q1_reference.csv")
METRICS = ("mean_jerk_cm_per_frame3", "foot_skate_m_per_s")
MIN_FRAMES, TOLERANCE, DRAWS, SEED = 80, 1.5, 20000, 2026


def score(joints):
    velocity = np.diff(joints, axis=0)
    jerk = np.diff(joints, n=3, axis=0)
    grounded = joints[:, FEET, 1]
    grounded = grounded < np.percentile(grounded.min(axis=-1), 5) + 0.05
    contact = grounded[1:]
    steps = np.linalg.norm(velocity[:, FEET][..., [0, 2]], axis=-1)
    return np.linalg.norm(jerk, axis=-1).mean() * 100, (steps * contact).sum() / max(
        1, contact.sum()
    ) * FPS


def real_by_recording():
    ids = {i for i in (VIEW / "val_strict.txt").read_text().split() if not i.startswith("M")}
    with CLIPS.open(newline="", encoding="utf-8") as handle:
        recording = {
            r["clip"]: r["recording"]
            for r in csv.DictReader(handle)
            if r["dataset"] == "humanml3d" and r["clip"] in ids
        }
    assert recording.keys() == ids
    groups = defaultdict(list)
    rows = []
    for clip in sorted(ids):
        x = np.load(VIEW / "new_joint_vecs" / (clip + ".npy"))
        if len(x) < MIN_FRAMES:
            continue
        jerk, skate = score(recover_skeleton(x))
        groups[recording[clip]].append((jerk, skate))
        rows.append(
            {
                "clip": clip,
                "recording": recording[clip],
                "frames": len(x),
                METRICS[0]: jerk,
                METRICS[1]: skate,
            }
        )
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return np.array([np.mean(v, axis=0) for _, v in sorted(groups.items())]), len(rows)


def generated_minute_ten():
    with TIMELINES.open(newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["minute"] == "10"]
    cells = defaultdict(list)
    for r in sorted(rows, key=lambda r: (r["cell"], int(r["timeline"]))):
        cells[r["cell"]].append([float(r[m]) for m in METRICS])
    return {c: np.array(v) for c, v in cells.items()}


def main():
    real, clips = real_by_recording()
    cells = generated_minute_ten()
    rng = np.random.default_rng(SEED)
    timelines = len(next(iter(cells.values())))
    tl = rng.integers(0, timelines, (DRAWS, timelines))
    rec = rng.integers(0, len(real), (DRAWS, len(real)))
    real_mean = real[rec].mean(axis=1)
    out = {
        "real_recordings": len(real),
        "real_clips": clips,
        "real_mean": real.mean(axis=0).round(4).tolist(),
    }
    for cell, values in cells.items():
        ratio = values[tl].mean(axis=1) / real_mean
        point = values.mean(axis=0) / real.mean(axis=0)
        lo, hi = np.percentile(ratio, [2.5, 97.5], axis=0)
        verdict = [
            "PASS" if h <= TOLERANCE else "NEGATIVE" if low > TOLERANCE else "INCONCLUSIVE"
            for low, h in zip(lo, hi, strict=True)
        ]
        out[cell] = {
            m: {
                "ratio": round(float(p), 3),
                "lo": round(float(a), 3),
                "hi": round(float(b), 3),
                "verdict": v,
            }
            for m, p, a, b, v in zip(METRICS, point, lo, hi, verdict, strict=True)
        }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
