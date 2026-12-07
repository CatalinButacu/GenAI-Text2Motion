# .\.venv\Scripts\python.exe scripts/dataset/build_motion_only.py amass|grab|joints|labels [--out data/MotionOnly_120fps]
import argparse
import csv
import json
import os
import pathlib
from collections import Counter

from text2motion.common.manifest import write_manifest
from text2motion.dataset.contracts import AMASS_LABEL_FPS, DatasetPaths
from text2motion.dataset.sources.amass.poses import (
    CLOCKED_POSES,
    extract_poses,
    write_clocked_poses,
)
from text2motion.dataset.sources.amass.reader import hml3d_capture_keys
from text2motion.dataset.sources.base import INDEX_MANIFEST
from text2motion.dataset.sources.motion_only.clocks import (
    LABEL_EVIDENCE,
    ClockTables,
    read_clock_tables,
    stored_rate_of,
)
from text2motion.dataset.sources.motion_only.master import (
    link_existing_poses,
    pose_source_path,
    unpack_outside,
    write_clips,
    write_mirrors,
    write_placeholder_texts,
    write_provenance,
)
from text2motion.dataset.splits.train_access import ALLOWED_TRAIN_FILE
from text2motion.motion.storage import sha256_file

REPO = pathlib.Path(__file__).resolve().parents[2]
FPS = 120
RATES_FILE = "clock_rates.csv"
SUMMARY = "motion_only_summary.json"
REFERENCE_CLIP = "000021.npy"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("amass", "grab", "joints", "labels"))
    parser.add_argument("--out", type=pathlib.Path, default=REPO / "data" / "MotionOnly_120fps")
    parser.add_argument("--archives", type=pathlib.Path, default=REPO / "data" / "raw")
    parser.add_argument("--grab", type=pathlib.Path, default=REPO / "data" / "raw" / "grab")
    parser.add_argument("--master", type=pathlib.Path, default=REPO / "data" / "HumanML3D_120fps")
    parser.add_argument(
        "--amass-raw", type=pathlib.Path, default=REPO / "data" / "amass_motion_only"
    )
    parser.add_argument(
        "--clock", type=pathlib.Path, default=REPO / "docs" / "notes" / "amass_clock_check.csv"
    )
    parser.add_argument(
        "--delete-archives",
        action="store_true",
        help="delete each AMASS archive once its members are processed (owner decision 2026-11-29)",
    )
    return parser.parse_args()


def record(out: pathlib.Path, stage: str, counts: dict) -> None:
    path = out / SUMMARY
    summary = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    summary[stage] = counts
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(stage, json.dumps(counts), flush=True)


def append_rates(out: pathlib.Path, rows: list[tuple[str, int, str]]) -> None:
    path = out / RATES_FILE
    new = not path.is_file()
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(("pose_file", "stored_fps", "clock_evidence"))
        writer.writerows(rows)


def pose_file(member: str) -> str:
    return member.removesuffix(".npz") + ".npy"


def clock_members(
    arguments: argparse.Namespace, paths: DatasetPaths, members: list[str], tables: ClockTables
) -> Counter:
    rated = [(member, *stored_rate_of(member, tables, AMASS_LABEL_FPS)) for member in members]
    pose_data = arguments.out / "pose_data"
    pose_data.mkdir(parents=True, exist_ok=True)
    extract_poses(paths.amass_raw, paths.smplx_models, pose_data, FPS)
    rates = [(pose_source_path(member), rate) for member, rate, _ in rated]
    clocked = arguments.out / CLOCKED_POSES
    write_clocked_poses(paths.amass_raw, paths.smplx_models, pose_data, clocked, rates, FPS)
    append_rates(arguments.out, [(pose_file(m), rate, evidence) for m, rate, evidence in rated])
    return Counter(evidence for _, _, evidence in rated)


def process_archive(
    arguments: argparse.Namespace,
    paths: DatasetPaths,
    archive: pathlib.Path,
    used: frozenset[str],
    tables: ClockTables,
) -> dict:
    known = arguments.master / "pose_data"

    def needs_raw(member: str) -> bool:
        rate, _ = stored_rate_of(member, tables, AMASS_LABEL_FPS)
        return rate != AMASS_LABEL_FPS or not (known / pose_file(member)).is_file()

    outside = unpack_outside(archive, used, paths.amass_raw, needs_raw)
    reusable = [member for member in outside if not needs_raw(member)]
    linked = link_existing_poses(known, arguments.out / "pose_data", reusable)
    evidence = clock_members(arguments, paths, outside, tables)
    for raw in sorted(paths.amass_raw.rglob("*.npz")):
        raw.unlink()
    return {"outside": len(outside), "reused_poses": len(linked), **evidence}


def amass_stage(arguments: argparse.Namespace) -> None:
    used = hml3d_capture_keys(REPO / "data" / "HumanML3D_official")
    tables = read_clock_tables(arguments.clock)
    paths = DatasetPaths(REPO, arguments.amass_raw.resolve())
    paths.amass_raw.mkdir(parents=True, exist_ok=True)
    done = arguments.out / "archives_done"
    done.mkdir(parents=True, exist_ok=True)
    counts = {}
    for archive in sorted(arguments.archives.glob("*.tar.bz2")):
        marker = done / f"{archive.name}.json"
        if not marker.is_file():
            result = process_archive(arguments, paths, archive, used, tables)
            marker.write_text(json.dumps(result), encoding="utf-8")
        if arguments.delete_archives:
            archive.unlink()
        counts[archive.stem] = json.loads(marker.read_text(encoding="utf-8"))
    record(arguments.out, "amass", counts)


def grab_stage(arguments: argparse.Namespace) -> None:
    paths = DatasetPaths(REPO, arguments.grab.resolve())
    members = [
        path.relative_to(arguments.grab).as_posix()
        for path in sorted(arguments.grab.rglob("*_stageii.npz"))
    ]
    pose_data = arguments.out / "pose_data"
    pose_data.mkdir(parents=True, exist_ok=True)
    extract_poses(paths.amass_raw, paths.smplx_models, pose_data, FPS)
    rates = [(pose_source_path(member), AMASS_LABEL_FPS) for member in members]
    clocked = arguments.out / CLOCKED_POSES
    write_clocked_poses(paths.amass_raw, paths.smplx_models, pose_data, clocked, rates, FPS)
    rows = [(pose_file(member), AMASS_LABEL_FPS, LABEL_EVIDENCE) for member in members]
    append_rates(arguments.out, rows)
    record(arguments.out, "grab", {"sequences": len(members)})


def write_lists(out: pathlib.Path, names: list[str]) -> None:
    listed = "".join(f"{name}\n" for name in names)
    (out / "train.txt").write_text(listed, encoding="utf-8")
    (out / ALLOWED_TRAIN_FILE).write_text(listed, encoding="utf-8")
    for held_out in ("val.txt", "test.txt"):
        (out / held_out).write_text("", encoding="utf-8")
    (out / "dropped_index_rows.csv").write_text("new_name,source_path,reason\n", encoding="utf-8")


def read_rates(out: pathlib.Path) -> dict[str, tuple[int, str]]:
    with open(out / RATES_FILE, newline="", encoding="utf-8") as handle:
        return {
            row["pose_file"]: (int(row["stored_fps"]), row["clock_evidence"])
            for row in csv.DictReader(handle)
        }


def hours_by_evidence(rows: list[tuple]) -> dict[str, float]:
    hours: Counter = Counter()
    for name, _, _, evidence, frames in rows:
        hours[f"{name[0]} {evidence}"] += frames / FPS / 3600
    return {key: round(value, 2) for key, value in sorted(hours.items())}


def joints_stage(arguments: argparse.Namespace) -> None:
    out = arguments.out
    rows = write_clips(out / CLOCKED_POSES, out / "joints", FPS, read_rates(out))
    write_provenance(out / "provenance.csv", rows)
    write_lists(out, [row[0] for row in rows])
    recipe = {"fps": FPS, "provenance_sha256": sha256_file(out / "provenance.csv")}
    write_manifest(out / INDEX_MANIFEST, recipe, {"written": len(rows), "complete": True})
    reference = out / "joints" / REFERENCE_CLIP
    if not reference.is_file():
        os.link(arguments.master / "joints" / REFERENCE_CLIP, reference)
    record(out, "joints", {"clips": len(rows), "hours": hours_by_evidence(rows)})


def labels_stage(arguments: argparse.Namespace) -> None:
    out = arguments.out
    names = [line for line in (out / "train.txt").read_text(encoding="utf-8").splitlines() if line]
    mirrors = write_mirrors(out / "joints", names)
    texts = write_placeholder_texts(out / "texts", names)
    record(out, "labels", {"names": len(names), "mirrors": mirrors, "texts": texts})


def main() -> None:
    arguments = parse_arguments()
    stages = {
        "amass": amass_stage,
        "grab": grab_stage,
        "joints": joints_stage,
        "labels": labels_stage,
    }
    stages[arguments.stage](arguments)


if __name__ == "__main__":
    main()
