# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/research/walkrun_priors.py
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from text2motion.app.config.loading import load_config

GRID = Path("configs/grid")
OUT = Path("configs/walkrun_prior")
VIEW = "data/views/HumanML3D_walkrun_{fps}fps_stride"
PRIOR_GENERATOR = Path("configs/parts/generator/rotary_w320_prior.yaml")
PREFIX = "wrp"


def cells() -> list[dict]:
    path = GRID / "cells.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing; run token_grid_legal.py first")
    return json.loads(path.read_text(encoding="utf-8"))


def prior_settings(cell: dict) -> dict:
    settings = yaml.safe_load(Path(cell["config"]).read_text(encoding="utf-8"))
    fps = settings["data"]["fps"]
    view = Path(VIEW.format(fps=fps))
    if not (view / "train_legal.txt").is_file():
        raise FileNotFoundError(f"{view} has no train_legal.txt; run build_walkrun_views.py")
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
    settings["train"] = {**settings.get("train", {}), "cfg_dropout": 1.0}
    prior = yaml.safe_load(PRIOR_GENERATOR.read_text(encoding="utf-8"))["generator"]
    settings["generator"] = {**settings.get("generator", {}), **prior}
    return settings


def write_prior(cell: dict) -> dict:
    name = f"{PREFIX}_{cell['name'].removeprefix('tgl_')}"
    path = OUT / f"{name}.yaml"
    header = f"# walk and run motion prior for {cell['name']}; tokenizer {cell['checkpoint']}\n"
    path.write_text(header + yaml.safe_dump(prior_settings(cell), sort_keys=False), "utf-8")
    load_config(path)
    return {
        "name": name,
        "config": str(path).replace("\\", "/"),
        "tokenizer": cell["checkpoint"],
        "cell": cell["name"],
    }


def main() -> None:
    argparse.ArgumentParser(
        description="one walk and run prior config per legal tokenizer cell"
    ).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    plan = [write_prior(cell) for cell in cells()]
    (OUT / "priors.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"{len(plan)} prior configs written to {OUT}")


if __name__ == "__main__":
    main()
