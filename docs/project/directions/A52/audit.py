import csv
import json
import re
from pathlib import Path

import numpy as np
from actions import NAMES, features, hits
from scripts.evaluation.recall_probe import recover_skeleton

VIEW = Path("runs/outputs/A34/view")
TEXT = Path("data/HumanML3D_120fps/texts")
PATTERNS = (
    r"\bstand(?:s|ing)? still\b",
    r"\bwalk(?:s|ing)? (?:straight|forward)",
    r"\b(?:runs?|running|sprints?|sprinting)\b",
    r"\b(?:turns?|turning|spins?|spinning)\b.*\b(?:in place|around)\b",
    r"(?:\bwav(?:e|es|ing)\b.*\bright (?:hand|arm)|\bright (?:hand|arm).*?\bwav(?:e|es|ing)\b)",
)


def labels(s):
    return [i for i, p in enumerate(PATTERNS) if re.search(p, s.lower())]


def main():
    pilot = json.loads(Path("runs/outputs/A50/windows.json").read_text())
    natural = {r[0]: r[2] for r in pilot[128:256]}
    ids = sorted(
        i
        for i in (VIEW / "train_legal.txt").read_text().splitlines()
        if i and not i.startswith("M")
    )
    assert set(natural) <= set(ids)
    values = [[] for _ in NAMES]
    counts = np.zeros((5, 4), dtype=int)
    for clip in ids:
        lines = (TEXT / (clip + ".txt")).read_text(encoding="utf8").splitlines()
        matches = set(
            i for line in lines if line.endswith("#0.0#0.0") for i in labels(line.split("#")[0])
        )
        if not matches:
            continue
        x = np.load(VIEW / "new_joint_vecs" / (clip + ".npy"))
        f = features(recover_skeleton(x[:80])) if len(x) >= 80 else None
        outcomes = hits(f) if f else None
        for i in matches:
            if f:
                values[i].append([f["forward"], f["speed"], f["angle"], f["raised"]])
            counts[i] += np.array(
                [
                    1,
                    len(x) >= 80,
                    bool(outcomes and outcomes[i]),
                    i in labels(natural.get(clip, "")),
                ],
                dtype=int,
            )
    with Path(__file__).with_name("audit.csv").open("w", newline="") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(
            ("cue", "matched_clips", "at_least_80_frames", "first_80_hit", "pilot_natural_matches")
        )
        for name, row in zip(NAMES, counts, strict=True):
            w.writerow([name, *row])
    with Path(__file__).with_name("reference.csv").open("w", newline="") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(("cue", "percentile", "forward", "speed", "angle", "raised"))
        for name, group in zip(NAMES, values, strict=True):
            for pct in (25, 50, 75, 95):
                w.writerow([name, pct, *np.round(np.percentile(group, pct, axis=0), 4)])
    print("train", len(ids), counts)


if __name__ == "__main__":
    main()
