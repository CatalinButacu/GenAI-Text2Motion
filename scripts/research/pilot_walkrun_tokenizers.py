# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/research/pilot_walkrun_tokenizers.py
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from text2motion.app.config.loading import load_config

GRID = Path("configs/grid/cells.json")
OUT = Path("configs/pilot_walkrun")
VIEW = "data/views/HumanML3D_walkrun_{fps}fps_stride"
BITS_PER_GROUP = 10
WINDOW_SECONDS = 4.8
PREFIX_MARGIN = 16
ARMS = (
    ("lr_20fps_300ms_2e-4", 20, 6, 8, 2e-4),
    ("lr_20fps_300ms_5e-4", 20, 6, 8, 5e-4),
    ("lr_20fps_300ms_1e-3", 20, 6, 8, 1e-3),
    ("cap_20fps_100ms_g8", 20, 2, 8, 2e-4),
    ("cap_20fps_200ms_g16", 20, 4, 16, 2e-4),
    ("cap_20fps_400ms_g32", 20, 8, 32, 2e-4),
    ("ax1_20fps_200ms", 20, 4, 8, 2e-4),
    ("ax1_30fps_200ms", 30, 6, 8, 2e-4),
    ("ax1_60fps_200ms", 60, 12, 8, 2e-4),
    ("ax1_120fps_200ms", 120, 24, 8, 2e-4),
    ("ax2_30fps_4f", 30, 4, 8, 2e-4),
    ("ax2_60fps_4f", 60, 4, 8, 2e-4),
    ("ax2_120fps_4f", 120, 4, 8, 2e-4),
    ("ax2_120fps_4f_g2", 120, 4, 2, 2e-4),
)


def grid_cell(fps: int) -> dict:
    cells = [cell for cell in json.loads(GRID.read_text(encoding="utf-8")) if cell["fps"] == fps]
    if not cells:
        raise ValueError(f"no grid cell at {fps} fps to copy the recipe from")
    return cells[0]


def arm_settings(fps: int, frames: int, groups: int, lr: float) -> dict:
    view = Path(VIEW.format(fps=fps))
    if not (view / "train_legal.txt").is_file():
        raise FileNotFoundError(f"{view} has no train_legal.txt; run build_walkrun_views.py")
    settings = yaml.safe_load(Path(grid_cell(fps)["config"]).read_text(encoding="utf-8"))
    settings["data"] = {
        **settings["data"],
        "sources": ["humanml3d"],
        "train_list": "train_legal.txt",
    }
    settings["paths"] = {
        **settings["paths"],
        "hml3d_master": None,
        "hml3d_out_dir": view.as_posix(),
    }
    settings["tokenizer"] = {
        **settings["tokenizer"],
        "downsample": frames,
        "num_quantizers": groups,
    }
    settings["train"] = {**settings.get("train", {}), "lr": lr}
    tokens = -(-settings["data"]["max_motion_len"] // frames) + PREFIX_MARGIN
    generator = settings.get("generator", {})
    settings["generator"] = {**generator, "max_seq_len": max(generator.get("max_seq_len", 0), tokens)}
    return settings


def write_arm(name: str, fps: int, frames: int, groups: int, lr: float) -> dict:
    window = round(WINDOW_SECONDS * fps)
    if window % frames:
        raise ValueError(f"{name}: window {window} is not a multiple of {frames} frames")
    bits = groups * BITS_PER_GROUP * fps / frames
    path = OUT / f"{name}.yaml"
    header = f"# walk and run pilot {name}: {fps} fps, {frames} frames per token, {groups} groups, {bits:.0f} bits/s, lr {lr}\n"
    path.write_text(
        header + yaml.safe_dump(arm_settings(fps, frames, groups, lr), sort_keys=False), "utf-8"
    )
    load_config(path)
    cell = grid_cell(fps)
    return {
        "name": name,
        "config": path.as_posix(),
        "fps": fps,
        "frames": frames,
        "groups": groups,
        "lr": lr,
        "bits_per_second": bits,
        "window": window,
        "batch": cell["batch"],
        "micro_batches": cell["micro_batches"],
    }


def main() -> None:
    argparse.ArgumentParser(
        description="walk and run tokenizer pilot: lr, capacity, fps and frames per token"
    ).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    plan = [write_arm(*arm) for arm in ARMS]
    (OUT / "arms.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    for arm in plan:
        print(
            f"{arm['name']:22} {arm['fps']:>3} fps {arm['frames']:>2} frames {arm['groups']:>2} groups {arm['bits_per_second']:>5.0f} bits/s lr {arm['lr']}"
        )


if __name__ == "__main__":
    main()
