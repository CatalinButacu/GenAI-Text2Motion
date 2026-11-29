# .\.venv\Scripts\python.exe scripts/dataset/build_humman.py [--archive data/downloads/humman/data.zip] [--out data/HuMMan_120fps]
import argparse
import csv
import json
import os
import pathlib

import numpy as np
import smplx

from text2motion.common.manifest import write_manifest
from text2motion.dataset.sources.base import INDEX_MANIFEST, swap_sides
from text2motion.dataset.sources.humman.motions import (
    HUMMAN_FPS,
    body_joints,
    caption_texts,
    humman_motions,
    master_clip,
)
from text2motion.dataset.sources.humman.source import CLIP_PREFIX
from text2motion.dataset.splits.train_access import ALLOWED_TRAIN_FILE
from text2motion.motion.representation import swap_left_right
from text2motion.motion.storage import sha256_file

REPO = pathlib.Path(__file__).resolve().parents[2]
FPS = 120
REFERENCE_CLIP = "000021.npy"
PROVENANCE_FIELDS = ("name", "humman_motion", "frames_30fps", "frames", "interpolated_from_fps")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--archive", type=pathlib.Path, default=REPO / "data" / "downloads" / "humman" / "data.zip"
    )
    parser.add_argument("--out", type=pathlib.Path, default=REPO / "data" / "HuMMan_120fps")
    parser.add_argument("--master", type=pathlib.Path, default=REPO / "data" / "HumanML3D_120fps")
    parser.add_argument("--models", type=pathlib.Path, default=REPO / "data" / "smplx_models")
    return parser.parse_args()


def caption_lines(captions: list[tuple[str, float, float]], mirrored: bool) -> str:
    lines = []
    for text, start, end in captions:
        caption = swap_sides(text.lower()) if mirrored else text.lower()
        lines.append(f"{caption}##{start:.3f}#{end:.3f}\n")
    return "".join(lines)


def write_clip(out: pathlib.Path, name: str, clip: np.ndarray, captions) -> None:
    np.save(out / "joints" / f"{name}.npy", clip)
    np.save(out / "joints" / f"M{name}.npy", swap_left_right(clip))
    (out / "texts" / f"{name}.txt").write_text(caption_lines(captions, False), encoding="utf-8")
    (out / "texts" / f"M{name}.txt").write_text(caption_lines(captions, True), encoding="utf-8")


def write_lists(out: pathlib.Path, names: list[str]) -> None:
    listed = "".join(f"{prefix}{name}\n" for name in names for prefix in ("", "M"))
    (out / "train.txt").write_text(listed, encoding="utf-8")
    allowed = "".join(f"{name}\n" for name in names)
    (out / ALLOWED_TRAIN_FILE).write_text(allowed, encoding="utf-8")
    for held_out in ("val.txt", "test.txt"):
        (out / held_out).write_text("", encoding="utf-8")
    (out / "dropped_index_rows.csv").write_text("new_name,source_path,reason\n", encoding="utf-8")


def build(arguments: argparse.Namespace) -> list[tuple]:
    model = smplx.create(
        model_path=str(arguments.models),
        model_type="smplx",
        gender="neutral",
        use_pca=False,
        flat_hand_mean=True,
        num_betas=10,
    )
    rows = []
    for stem, params, annotations in humman_motions(arguments.archive):
        joints = body_joints(model, params)
        clip = master_clip(joints, FPS)
        if clip is None:
            continue
        name = f"{CLIP_PREFIX}{len(rows) + 1:06d}"
        write_clip(arguments.out, name, clip, caption_texts(annotations))
        rows.append((name, stem, joints.shape[0], clip.shape[0], HUMMAN_FPS))
    return rows


def main() -> None:
    arguments = parse_arguments()
    for folder in ("joints", "texts"):
        (arguments.out / folder).mkdir(parents=True, exist_ok=True)
    rows = build(arguments)
    with open(arguments.out / "provenance.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(PROVENANCE_FIELDS)
        writer.writerows(rows)
    write_lists(arguments.out, [row[0] for row in rows])
    recipe = {
        "fps": FPS,
        "archive_sha256": sha256_file(arguments.archive),
        "body_model": "smplx neutral, zero shape",
    }
    write_manifest(arguments.out / INDEX_MANIFEST, recipe, {"written": len(rows), "complete": True})
    reference = arguments.out / "joints" / REFERENCE_CLIP
    if not reference.is_file():
        os.link(arguments.master / "joints" / REFERENCE_CLIP, reference)
    hours = sum(row[3] for row in rows) / FPS / 3600
    print(json.dumps({"clips": len(rows), "hours": round(hours, 2)}), flush=True)


if __name__ == "__main__":
    main()
