# .\.venv\Scripts\python.exe scripts/research/token_grid_legal.py [--fps 20 30 60 120] [--token-ms 100 200 300 400 500] [--check-views]
import argparse
import json
import pathlib
from dataclasses import asdict, dataclass
from types import MappingProxyType

import yaml
from token_grid import cell_settings, cell_window, token_frames

from text2motion.app.config.loading import load_config
from text2motion.dataset.views import view_folder

REPO = pathlib.Path(__file__).resolve().parents[2]
FRAME_RATES = (20, 30, 60, 120)
TOKEN_MS = (100, 200, 300, 400, 500)
FAMILY = "fsq"
PREFIX = "tgl"
TRAIN_LIST = "train_legal.txt"
SOURCES = ("humanml3d", "motion_only", "humman")
EXTRA_MASTERS = MappingProxyType({"motion_only": "data/MotionOnly_120fps"})
VIEWS_DIR = "data/views"
VIEW_METHOD = "stride"
MICRO_BATCHES = MappingProxyType({120: 2})
CONFIG_DIR = REPO / "configs" / "grid"
OUT_DIR = "runs/outputs/token_grid_legal"


@dataclass(frozen=True)
class LegalCell:
    name: str
    fps: int
    token_ms: int
    downsample: int
    window: int
    batch: int
    micro_batches: int
    config: str
    checkpoint: str
    native: str
    gate: str


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Legal-clip tokenizer grid: fps x token length.")
    parser.add_argument("--fps", type=int, nargs="+", default=list(FRAME_RATES))
    parser.add_argument("--token-ms", type=int, nargs="+", default=list(TOKEN_MS))
    parser.add_argument("--sources", nargs="+", default=list(SOURCES))
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument(
        "--check-views", action="store_true", help="report the data view of each fps, build none"
    )
    return parser.parse_args()


def cell_for(fps: int, token_ms: int, batch: int) -> LegalCell:
    downsample = token_frames(fps, token_ms)

    if downsample is None:
        raise ValueError(f"{fps} fps x {token_ms} ms is not a whole frame count of 2, 3 and 5")

    name = f"{PREFIX}_{FAMILY}_{fps}fps_{token_ms}ms"
    return LegalCell(
        name=name,
        fps=fps,
        token_ms=token_ms,
        downsample=downsample,
        window=cell_window(fps, downsample),
        batch=batch,
        micro_batches=MICRO_BATCHES.get(fps, 1),
        config=(CONFIG_DIR / f"{name}.yaml").relative_to(REPO).as_posix(),
        checkpoint=f"runs/checkpoints/tokenizer/{name}.pt",
        native=f"{OUT_DIR}/{name}_native.json",
        gate=f"{OUT_DIR}/{name}_gate.json",
    )


def legal_settings(cell: LegalCell, sources: list[str]) -> dict:
    settings = cell_settings(cell.fps, cell.downsample, FAMILY)
    settings["data"] = {**settings["data"], "train_list": TRAIN_LIST, "sources": sources}
    masters = {**settings["paths"]["source_masters"], **EXTRA_MASTERS}
    settings["paths"]["source_masters"] = {
        name: folder
        for name, folder in masters.items()
        if name in sources or name in settings["paths"]["source_masters"]
    }
    return settings


def write_cell(cell: LegalCell, sources: list[str]) -> None:
    header = (
        f"# legal token grid cell {cell.name}: {cell.fps} fps, {cell.token_ms} ms, "
        f"{cell.downsample} frames per token\n"
    )
    path = REPO / cell.config
    path.write_text(
        header + yaml.safe_dump(legal_settings(cell, sources), sort_keys=False), "utf-8"
    )
    load_config(path)


def view_report(cell: LegalCell, sources: list[str]) -> list[str]:
    paths = legal_settings(cell, sources)["paths"]
    masters = [paths["hml3d_master"]] + [paths["source_masters"][n] for n in sources[1:]]
    lines = []

    for master in masters:
        folder = view_folder(REPO / VIEWS_DIR, pathlib.Path(master), cell.fps, VIEW_METHOD)
        ready = (folder / TRAIN_LIST).is_file()
        lines.append(f"{cell.fps} fps {folder.name}: {'ready' if ready else 'MISSING'}")

    return lines


def check_views(cells: list[LegalCell], sources: list[str]) -> None:
    seen: set[int] = set()

    for cell in cells:
        if cell.fps in seen:
            continue

        seen.add(cell.fps)
        print("\n".join(view_report(cell, sources)))


def main() -> None:
    arguments = parse_arguments()
    cells = [cell_for(f, m, arguments.batch) for f in arguments.fps for m in arguments.token_ms]

    if arguments.check_views:
        check_views(cells, arguments.sources)
        return

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    for cell in cells:
        write_cell(cell, arguments.sources)

    cells_path = CONFIG_DIR / "cells.json"
    cells_path.write_text(json.dumps([asdict(c) for c in cells], indent=1), encoding="utf-8")
    print(f"{len(cells)} cells written to {cells_path}")


if __name__ == "__main__":
    main()
