# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/dataset/build_babel_whole.py index|joints
import argparse
import csv
import json
import os
import pathlib

from text2motion.dataset.sources.amass.poses import CLOCKED_POSES
from text2motion.dataset.sources.amass.trim import head_trim_frames
from text2motion.dataset.sources.babel.index import (
    read_clip_table,
    write_babel_index,
    write_split_lists,
)
from text2motion.dataset.sources.babel.labels import annotation_labels, read_sequences
from text2motion.dataset.sources.base import HML3D_FPS
from text2motion.dataset.sources.humanml3d.build import open_layout
from text2motion.dataset.sources.humanml3d.index_stage import build_indexed_joint_clips
from text2motion.dataset.splits.train_access import ALLOWED_TRAIN_FILE
from text2motion.motion.contracts import PreparationRequest

REPO = pathlib.Path(__file__).resolve().parents[2]
FPS = 120
PREFIX = "W"
RECORDINGS = "whole_recordings.csv"
LABELS = "labels.json"
RECORDING_FIELDS = ("new_name", "sid", "source_path", "seconds", "end_frame")
MIN_SECONDS = 2.0
REFERENCE_CLIP = "000021.npy"
MASTER = REPO / "data" / "HumanML3D_120fps"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BABEL whole recordings with timed action labels")
    parser.add_argument("stage", choices=("index", "joints"))
    parser.add_argument("--clips", type=pathlib.Path, default=REPO / "data" / "BABEL_120fps")
    parser.add_argument("--out", type=pathlib.Path, default=REPO / "data" / "BABELWhole_120fps")
    parser.add_argument(
        "--babel", type=pathlib.Path, default=REPO / "data" / "raw" / "babel" / "babel_v1.0_release"
    )
    return parser.parse_args()


def usable_recordings(clips: pathlib.Path) -> dict[str, str]:
    with (clips / "index.csv").open(encoding="utf-8", newline="") as handle:
        usable = {row["source_path"] for row in csv.DictReader(handle)}
    if not usable:
        raise ValueError(f"{clips / 'index.csv'} lists no clips")
    return {
        row["sid"]: row["source_path"]
        for row in read_clip_table(clips / "babel_clips.csv")
        if row["source_path"] in usable
    }


def trimmed_seconds(source_path: str) -> float:
    return head_trim_frames(source_path, HML3D_FPS) / HML3D_FPS


def timed_labels(record: dict, source_path: str, seconds: float) -> list[tuple[float, float, str]]:
    if not record["annotations"]:
        raise ValueError(f"BABEL sequence {record.get('babel_sid')} has no frame annotation")
    trim = trimmed_seconds(source_path)
    found = set()
    for label in annotation_labels(record, record["annotations"][0]):
        start, end = max(label.start - trim, 0.0), min(label.end - trim, seconds)
        if label.is_action and end > start:
            found.add((round(start, 3), round(end, 3), label.text))
    return sorted(found)


def recording_rows(arguments: argparse.Namespace) -> tuple[list[dict], dict]:
    sequences = read_sequences(arguments.babel)
    rows, labels = [], {}
    for sid, source_path in sorted(
        usable_recordings(arguments.clips).items(), key=lambda i: int(i[0])
    ):
        seconds = float(sequences[int(sid)]["dur"]) - trimmed_seconds(source_path)
        found = timed_labels(sequences[int(sid)], source_path, seconds)
        if seconds < MIN_SECONDS or not found:
            continue
        name = f"{PREFIX}{int(sid):06d}"
        end_frame = int(seconds * HML3D_FPS)
        texts = sorted({text for _, _, text in found})
        rows.append(
            {
                "new_name": name,
                "sid": sid,
                "source_path": source_path,
                "seconds": f"{seconds:.3f}",
                "end_frame": end_frame,
                "start_frame": 0,
                "texts": "|".join(texts),
            }
        )
        labels[name] = found
    return rows, labels


def index_stage(arguments: argparse.Namespace) -> None:
    if arguments.out.exists():
        raise FileExistsError(f"{arguments.out} exists; whole-recording builds are not overwritten")
    rows, labels = recording_rows(arguments)
    arguments.out.mkdir(parents=True)
    with (arguments.out / RECORDINGS).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, RECORDING_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (arguments.out / LABELS).write_text(json.dumps(labels), encoding="utf-8")
    names = write_babel_index(
        arguments.out, [{**row, "end_frame": str(row["end_frame"])} for row in rows]
    )
    write_split_lists(arguments.out, names, ALLOWED_TRAIN_FILE)
    seconds = sorted(float(row["seconds"]) for row in rows)
    print(
        json.dumps(
            {
                "recordings": len(rows),
                "hours": round(sum(seconds) / 3600, 2),
                "over_35s": sum(s > 35 for s in seconds),
                "over_60s": sum(s > 60 for s in seconds),
                "median_s": seconds[len(seconds) // 2],
            }
        )
    )


def joints_stage(arguments: argparse.Namespace) -> None:
    request = PreparationRequest(
        out_dir=arguments.out, fps=FPS, index_csv=arguments.out / "index.csv"
    )
    layout = open_layout(request)
    build_indexed_joint_clips(request, layout, arguments.clips / CLOCKED_POSES)
    reference = layout.joints / REFERENCE_CLIP
    if not reference.is_file():
        os.link(MASTER / "joints" / REFERENCE_CLIP, reference)


def main() -> None:
    arguments = parse_arguments()
    {"index": index_stage, "joints": joints_stage}[arguments.stage](arguments)


if __name__ == "__main__":
    main()
