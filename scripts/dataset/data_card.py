# .\.venv\Scripts\python.exe scripts/dataset/data_card.py [--master data/views/HumanML3D_120fps_to_60fps_stride] [--heldout data/HumanML3D_60fps_heldout]
import argparse
import csv
import json
import pathlib
from collections import Counter

import numpy as np

from text2motion.dataset.contracts import QualityLimits
from text2motion.dataset.core.quality import fit_quality_forest, quality_inliers, quality_metrics
from text2motion.dataset.core.rate import peak_acceleration, required_fps
from text2motion.motion.storage import parse_text_file

REPO = pathlib.Path(__file__).resolve().parents[2]
FPS = 60
SPLITS = ("train", "val", "test")
TOLERANCES_M = (0.01, 0.02)
QUALITY_COLUMNS = ("skating_ratio", "float_mm", "jerk_m_per_s3", "yaw_p99_rad_per_s")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Per-clip data card of the 60 fps data.")
    parser.add_argument(
        "--master",
        type=pathlib.Path,
        default=REPO / "data" / "views" / "HumanML3D_120fps_to_60fps_stride",
    )
    parser.add_argument(
        "--heldout", type=pathlib.Path, default=REPO / "data" / "HumanML3D_60fps_heldout"
    )
    parser.add_argument(
        "--official", type=pathlib.Path, default=REPO / "data" / "HumanML3D_official"
    )
    parser.add_argument(
        "--clock", type=pathlib.Path, default=REPO / "docs" / "notes" / "amass_clock_check.csv"
    )
    return parser.parse_args()


def normalized_caption(caption: str) -> str:
    return " ".join(caption.lower().split()).rstrip(".")


def caption_leakage(captions: dict[str, dict[str, set[str]]]) -> dict[str, object]:
    train = set().union(*captions["train"].values())
    report: dict[str, object] = {}
    for split in (name for name in captions if name != "train"):
        clips = captions[split]
        shared = sum(1 for texts in clips.values() if texts & train)
        report[split] = {"clips": len(clips), "clips_sharing_a_train_caption": shared}
    test_counts = Counter(text for texts in captions.get("test", {}).values() for text in texts)
    report["duplicate_captions_inside_test"] = sum(1 for count in test_counts.values() if count > 1)
    return report


def base_names(folder: pathlib.Path, split: str) -> list[str]:
    names = (folder / f"{split}.txt").read_text(encoding="utf-8").split()
    return [name for name in names if not name.startswith("M")]


def clip_folder(arguments: argparse.Namespace, split: str, name: str) -> tuple[pathlib.Path, str]:
    if split != "train" and (arguments.heldout / "joints" / f"{name}.npy").is_file():
        return arguments.heldout, "amass_60"
    filled = arguments.filled
    return arguments.master, "official_20_upsampled" if name in filled else "amass_60"


def clip_row(arguments: argparse.Namespace, split: str, name: str) -> dict[str, object]:
    folder, motion = clip_folder(arguments, split, name)
    joints = np.load(folder / "joints" / f"{name}.npy")
    features = np.load(folder / "new_joint_vecs" / f"{name}.npy")
    source = arguments.sources[name]
    accel = peak_acceleration(joints, FPS)
    quality = quality_metrics(features, FPS, QualityLimits())
    row: dict[str, object] = {
        "name": name,
        "split": split,
        "dataset": source.split("/")[2],
        "stored_fps": arguments.stored_fps.get(source, ""),
        "motion": motion,
        "frames": joints.shape[0],
        "seconds": round(joints.shape[0] / FPS, 3),
        "captions": len(parse_text_file(arguments.master / "texts" / f"{name}.txt")),
        "peak_acceleration_m_s2": round(accel, 3),
    }
    row.update(
        {f"fps_min_{round(d * 100)}cm": round(required_fps(accel, d), 2) for d in TOLERANCES_M}
    )
    row.update({key: round(value, 5) for key, value in zip(QUALITY_COLUMNS, quality, strict=True)})
    return row


def load_lookups(arguments: argparse.Namespace) -> None:
    with (arguments.official / "index.csv").open(newline="", encoding="utf-8") as handle:
        arguments.sources = {
            r["new_name"].removesuffix(".npy"): r["source_path"] for r in csv.DictReader(handle)
        }
    with arguments.clock.open(newline="", encoding="utf-8") as handle:
        arguments.stored_fps = {r["source_path"]: r["stored_fps"] for r in csv.DictReader(handle)}
    manifest = json.loads((arguments.master / "index_manifest.json").read_text(encoding="utf-8"))
    arguments.filled = {str(name).removesuffix(".npy") for name in manifest["missing_names"]}


def flag_quality(rows: list[dict[str, object]]) -> None:
    metrics = np.array([[row[key] for key in QUALITY_COLUMNS] for row in rows], dtype=float)
    train = np.array([row["split"] == "train" and row["motion"] == "amass_60" for row in rows])
    inliers = quality_inliers(fit_quality_forest(metrics[train], QualityLimits()), metrics)
    for row, inlier in zip(rows, inliers, strict=True):
        row["quality_inlier"] = bool(inlier)


def caption_sets(
    master: pathlib.Path, names: dict[str, list[str]]
) -> dict[str, dict[str, set[str]]]:
    return {
        split: {
            name: {
                normalized_caption(item.caption)
                for item in parse_text_file(master / "texts" / f"{name}.txt")
            }
            for name in clips
        }
        for split, clips in names.items()
    }


def main() -> None:
    arguments = parse_arguments()
    load_lookups(arguments)
    names = {split: base_names(arguments.official, split) for split in SPLITS}
    rows = [clip_row(arguments, split, name) for split in SPLITS for name in names[split]]
    flag_quality(rows)
    with (arguments.master / "data_card.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "clips": len(rows),
        "leakage": caption_leakage(caption_sets(arguments.master, names)),
    }
    (arguments.master / "data_card_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
