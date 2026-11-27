# .\.venv\Scripts\python.exe scripts/dataset/extract_amass_subsets.py [--subsets SFU SSM] [--fps 20 60]
import argparse
import pathlib
import tarfile

from text2motion.dataset.contracts import DatasetPaths
from text2motion.dataset.pipeline import request_from_paths
from text2motion.dataset.sources.amass.names import dataset_name
from text2motion.dataset.sources.amass.poses import (
    CLOCKED_POSES,
    extract_poses,
    write_clocked_poses,
)
from text2motion.dataset.sources.humanml3d.build import open_layout, unprotected_clip_rates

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
    return parser.parse_args()


def subset_rates(rates: list[tuple[str, int]], subset: str) -> list[tuple[str, int]]:
    return [row for row in rates if dataset_name(row[0]) == dataset_name(subset)]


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


def write_subset_poses(paths: DatasetPaths, subset: str, fps: int) -> None:
    layout = open_layout(request_from_paths(paths, fps))
    written = extract_poses(paths.amass_raw, paths.smplx_models, layout.pose_data, fps)
    rates = subset_rates(unprotected_clip_rates(paths.clock_csv, paths.hml3d_official), subset)
    clocked = write_clocked_poses(
        paths.amass_raw,
        paths.smplx_models,
        layout.pose_data,
        layout.out_dir / CLOCKED_POSES,
        rates,
        fps,
    )
    print(f"{subset} at {fps} fps: poses {written}, clocked by stored fps {clocked}", flush=True)


def process_subset(paths: DatasetPaths, subset: str, archive: pathlib.Path, fps_list) -> None:
    marker = paths.amass_raw / f"{subset}.poses_done"
    if marker.is_file():
        print(f"{subset}: done before, skipped", flush=True)
        return
    require_no_raw(paths.amass_raw)
    unpack(archive, paths.amass_raw)
    for fps in fps_list:
        write_subset_poses(paths, subset, fps)
    removed = remove_raw(paths.amass_raw)
    marker.write_text(f"fps {list(fps_list)}, raw files removed {removed}\n", encoding="utf-8")
    print(f"{subset}: done, removed {removed} raw files", flush=True)


def main() -> None:
    arguments = parse_arguments()
    paths = DatasetPaths(REPO, arguments.amass_raw.resolve())
    for subset in arguments.subsets:
        process_subset(paths, subset, arguments.archives / f"{subset}.tar.bz2", arguments.fps)


if __name__ == "__main__":
    main()
