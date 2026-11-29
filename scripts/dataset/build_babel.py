# .\.venv\Scripts\python.exe scripts/dataset/build_babel.py plan|poses|index|joints [--out data/BABEL_120fps]
import argparse
import json
import os
import pathlib
from collections import defaultdict

from text2motion.dataset.contracts import DatasetPaths
from text2motion.dataset.sources.amass.names import _FOLDER_NAMES
from text2motion.dataset.sources.amass.poses import (
    CLOCKED_POSES,
    extract_poses,
    write_clocked_poses,
)
from text2motion.dataset.sources.amass.reader import resolve_pose_path
from text2motion.dataset.sources.babel.index import (
    babel_clips,
    read_clip_table,
    write_babel_index,
    write_clip_table,
    write_split_lists,
)
from text2motion.dataset.sources.babel.labels import read_sequences
from text2motion.dataset.sources.babel.poses import (
    link_known_poses,
    matches_babel,
    stored_rate,
    true_clock_seconds,
    unpack_members,
)
from text2motion.dataset.sources.humanml3d.build import open_layout
from text2motion.dataset.sources.humanml3d.index_stage import build_indexed_joint_clips
from text2motion.dataset.splits.plan import SplitPlan
from text2motion.dataset.splits.train_access import ALLOWED_TRAIN_FILE
from text2motion.motion.contracts import PreparationRequest

REPO = pathlib.Path(__file__).resolve().parents[2]
FPS = 120
CLIP_TABLE = "babel_clips.csv"
SUMMARY = "babel_summary.json"
REFERENCE_CLIP = "000021.npy"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("plan", "poses", "index", "joints"))
    parser.add_argument("--out", type=pathlib.Path, default=REPO / "data" / "BABEL_120fps")
    parser.add_argument(
        "--babel", type=pathlib.Path, default=REPO / "data" / "raw" / "babel" / "babel_v1.0_release"
    )
    parser.add_argument("--master", type=pathlib.Path, default=REPO / "data" / "HumanML3D_120fps")
    parser.add_argument("--archives", type=pathlib.Path, default=REPO / "data" / "raw")
    parser.add_argument("--amass-raw", type=pathlib.Path, default=REPO / "data" / "amass_babel")
    return parser.parse_args()


def record(out: pathlib.Path, stage: str, counts: dict) -> None:
    path = out / SUMMARY
    summary = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    summary[stage] = counts
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(stage, json.dumps(counts), flush=True)


def plan_stage(arguments: argparse.Namespace) -> None:
    sequences = read_sequences(arguments.babel)
    official = SplitPlan.from_official(REPO / "data" / "HumanML3D_official")
    clips, counts = babel_clips(sequences, official)
    arguments.out.mkdir(parents=True, exist_ok=True)
    write_clip_table(arguments.out / CLIP_TABLE, clips)
    record(arguments.out, "plan", counts)


def babel_seconds(arguments: argparse.Namespace) -> dict[str, float]:
    durations = {str(sid): float(v["dur"]) for sid, v in read_sequences(arguments.babel).items()}
    rows = read_clip_table(arguments.out / CLIP_TABLE)
    return {row["source_path"]: durations[row["sid"]] for row in rows}


def archive_member(source_path: str) -> str:
    parts = source_path.removeprefix("./pose_data/").split("/")
    stem = parts[-1].removesuffix(".npy").removesuffix("_poses").removesuffix("_stageii")
    return "/".join([_FOLDER_NAMES.get(parts[0], parts[0]), *parts[1:-1], f"{stem}_stageii.npz"])


def archive_members(source_paths: list[str]) -> dict[str, dict[str, str]]:
    members: dict[str, dict[str, str]] = defaultdict(dict)
    for source_path in source_paths:
        member = archive_member(source_path)
        members[member.split("/")[0]][member] = source_path
    return members


def clock_new_poses(
    arguments, paths: DatasetPaths, folder: str, members: dict[str, str], seconds
) -> dict:
    found = unpack_members(arguments.archives / f"{folder}.tar.bz2", set(members), paths.amass_raw)
    pose_data = arguments.out / "pose_data"
    pose_data.mkdir(parents=True, exist_ok=True)
    extract_poses(paths.amass_raw, paths.smplx_models, pose_data, FPS)
    rates, unclocked = [], 0
    for member in sorted(found):
        source_path = members[member]
        label_seconds = true_clock_seconds(source_path, pose_data, FPS)
        rate = (
            None
            if label_seconds is None
            else stored_rate(round(label_seconds * FPS), seconds[source_path])
        )
        if rate is None:
            unclocked += 1
            continue
        rates.append((source_path, rate))
    write_clocked_poses(
        paths.amass_raw, paths.smplx_models, pose_data, arguments.out / CLOCKED_POSES, rates, FPS
    )
    for raw in sorted(paths.amass_raw.rglob("*.npz")):
        raw.unlink()
    return {
        "members": len(members),
        "found": len(found),
        "clocked": len(rates),
        "unclocked": unclocked,
    }


def poses_stage(arguments: argparse.Namespace) -> None:
    seconds = babel_seconds(arguments)
    clocked = arguments.out / CLOCKED_POSES
    unknown = link_known_poses(arguments.master / CLOCKED_POSES, clocked, sorted(seconds))
    new = [path for path in unknown if resolve_pose_path(path, clocked) is None]
    paths = DatasetPaths(REPO, arguments.amass_raw.resolve())
    paths.amass_raw.mkdir(parents=True, exist_ok=True)
    counts: dict[str, object] = {
        "linked": len(seconds) - len(unknown),
        "clocked_before": len(unknown) - len(new),
        "new": len(new),
    }
    for folder, members in sorted(archive_members(new).items()):
        counts[folder] = clock_new_poses(arguments, paths, folder, members, seconds)
    record(arguments.out, "poses", counts)


def index_stage(arguments: argparse.Namespace) -> None:
    seconds = babel_seconds(arguments)
    clocked = arguments.out / CLOCKED_POSES
    usable = {
        path
        for path, babel in seconds.items()
        if matches_babel(true_clock_seconds(path, clocked, FPS), babel)
    }
    rows = [
        row for row in read_clip_table(arguments.out / CLIP_TABLE) if row["source_path"] in usable
    ]
    names = write_babel_index(arguments.out, rows)
    write_split_lists(arguments.out, names, ALLOWED_TRAIN_FILE)
    kinds = defaultdict(int)
    for row in rows:
        kinds[row["kind"]] += 1
    counts = {
        "recordings": len(seconds),
        "recordings_matching_babel": len(usable),
        **kinds,
        "clips": len(names),
    }
    record(arguments.out, "index", counts)


def joints_stage(arguments: argparse.Namespace) -> None:
    request = PreparationRequest(
        out_dir=arguments.out, fps=FPS, index_csv=arguments.out / "index.csv"
    )
    layout = open_layout(request)
    build_indexed_joint_clips(request, layout, arguments.out / CLOCKED_POSES)
    reference = layout.joints / REFERENCE_CLIP
    if not reference.is_file():
        os.link(arguments.master / "joints" / REFERENCE_CLIP, reference)
    manifest = json.loads((arguments.out / "index_manifest.json").read_text(encoding="utf-8"))
    record(
        arguments.out, "joints", {key: manifest[key] for key in ("written", "missing", "invalid")}
    )


def main() -> None:
    arguments = parse_arguments()
    stages = {
        "plan": plan_stage,
        "poses": poses_stage,
        "index": index_stage,
        "joints": joints_stage,
    }
    stages[arguments.stage](arguments)


if __name__ == "__main__":
    main()
