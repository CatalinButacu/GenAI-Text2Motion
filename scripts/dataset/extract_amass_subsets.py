# .\.venv\Scripts\python.exe scripts/dataset/extract_amass_subsets.py [--subsets SFU SSM] [--fps 20 60] [--held-out --amass-raw data/amass_heldout]
import argparse
import csv
import pathlib
import tarfile

from text2motion.dataset.contracts import AMASS_LABEL_FPS, DatasetPaths
from text2motion.dataset.pipeline import request_from_paths
from text2motion.dataset.sources.amass.clock import USABLE_STATUS
from text2motion.dataset.sources.amass.names import dataset_name
from text2motion.dataset.sources.amass.poses import (
    CLOCKED_POSES,
    HELD_OUT_CLOCKED_POSES,
    extract_poses,
    write_clocked_poses,
)
from text2motion.dataset.sources.humanml3d.build import open_layout, unprotected_clip_rates
from text2motion.dataset.splits.plan import SplitPlan

REPO = pathlib.Path(__file__).resolve().parents[2]
HML3D_SUBSETS = (
    "ACCAD",
    "BMLmovi",
    "BMLrub",
    "CMU",
    "DFaust",
    "EKUT",
    "EyesJapanDataset",
    "HDM05",
    "HumanEva",
    "KIT",
    "MoSh",
    "PosePrior",
    "SFU",
    "SSM",
    "TotalCapture",
    "Transitions",
)
RAW_FILES = "*.npz"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unpack each AMASS subset, write its poses at every fps, then delete the raw files."
    )
    parser.add_argument("--subsets", nargs="+", default=list(HML3D_SUBSETS))
    parser.add_argument("--fps", nargs="+", type=int, default=[20, 60])
    parser.add_argument("--archives", type=pathlib.Path, default=REPO / "data" / "raw")
    parser.add_argument("--amass-raw", type=pathlib.Path, default=REPO / "data" / "amass")
    parser.add_argument(
        "--held-out",
        action="store_true",
        help="clock only the val and test sources that the train build leaves out",
    )
    parser.add_argument(
        "--both",
        action="store_true",
        help="clock the train sources and the held-out sources during one unpacking",
    )
    return parser.parse_args()


def subset_rates(rates: list[tuple[str, int]], subset: str) -> list[tuple[str, int]]:
    return [row for row in rates if dataset_name(row[0]) == dataset_name(subset)]


def held_out_rates(rows: list[dict[str, str]], protected: set[str]) -> list[tuple[str, int]]:
    return [
        (row["source_path"], int(row["stored_fps"]))
        for row in rows
        if row["status"] in USABLE_STATUS and row["source_path"] in protected
    ]


def clock_rates(paths: DatasetPaths, held_out: bool) -> list[tuple[str, int]]:
    if not held_out:
        return unprotected_clip_rates(paths.clock_csv, paths.hml3d_official)
    with paths.clock_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    protected = set(SplitPlan.from_official(paths.hml3d_official).protected_sources)
    return held_out_rates(rows, protected)


def require_no_raw(amass_raw: pathlib.Path) -> None:
    left = sorted(amass_raw.rglob(RAW_FILES))
    if left:
        raise RuntimeError(f"{len(left)} raw files are still unpacked; first: {left[0]}")


def remove_raw(amass_raw: pathlib.Path) -> int:
    files = sorted(amass_raw.rglob(RAW_FILES))
    for path in files:
        path.unlink()
    return len(files)


def unpack(archive: pathlib.Path, amass_raw: pathlib.Path) -> None:
    if not archive.is_file():
        raise FileNotFoundError(f"archive {archive} is missing")
    with tarfile.open(archive, "r|bz2") as bundle:
        bundle.extractall(amass_raw, filter="data")


def clocked_folder(held_out: bool) -> str:
    return HELD_OUT_CLOCKED_POSES if held_out else CLOCKED_POSES


def needs_raw(rates: list[tuple[str, int]], held_out: bool) -> bool:
    return not held_out or any(stored != AMASS_LABEL_FPS for _, stored in rates)


def write_subset_poses(paths: DatasetPaths, subset: str, fps: int, held_out: bool) -> None:
    layout = open_layout(request_from_paths(paths, fps))
    rates = subset_rates(clock_rates(paths, held_out), subset)
    written = "not extracted (all stored at the label rate)"
    if needs_raw(rates, held_out):
        written = extract_poses(paths.amass_raw, paths.smplx_models, layout.pose_data, fps)
    clocked = write_clocked_poses(
        paths.amass_raw,
        paths.smplx_models,
        layout.pose_data,
        layout.out_dir / clocked_folder(held_out),
        rates,
        fps,
    )
    print(f"{subset} at {fps} fps: poses {written}, clocked by stored fps {clocked}", flush=True)


def clock_modes(both: bool, held_out: bool) -> tuple[bool, ...]:
    return (False, True) if both else (held_out,)


def process_subset(
    paths: DatasetPaths, subset: str, archive: pathlib.Path, fps_list, modes: tuple[bool, ...]
) -> None:
    marker = paths.amass_raw / f"{subset}.poses_done"
    if marker.is_file():
        print(f"{subset}: done before, skipped", flush=True)
        return
    require_no_raw(paths.amass_raw)
    if any(needs_raw(subset_rates(clock_rates(paths, mode), subset), mode) for mode in modes):
        unpack(archive, paths.amass_raw)
    for fps in fps_list:
        for mode in modes:
            write_subset_poses(paths, subset, fps, mode)
    removed = remove_raw(paths.amass_raw)
    marker.write_text(f"fps {list(fps_list)}, raw files removed {removed}\n", encoding="utf-8")
    print(f"{subset}: done, removed {removed} raw files", flush=True)


def main() -> None:
    arguments = parse_arguments()
    paths = DatasetPaths(REPO, arguments.amass_raw.resolve())
    for subset in arguments.subsets:
        archive = arguments.archives / f"{subset}.tar.bz2"
        modes = clock_modes(arguments.both, arguments.held_out)
        process_subset(paths, subset, archive, arguments.fps, modes)


if __name__ == "__main__":
    main()
