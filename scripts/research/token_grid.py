# .\.venv\Scripts\python.exe scripts/research/token_grid.py plan --stage screen | views --stage screen | collect --stage screen [--paper]
import argparse
import csv
import json
import math
import pathlib
from dataclasses import asdict, dataclass
from types import MappingProxyType

import yaml

from text2motion.app.config.loading import load_config
from text2motion.app.config.parts import BASE_CONFIG, PARTS_DIR, merged_config
from text2motion.app.runtime.context import with_data_view
from text2motion.tokenization.network.motion_convolution import downsample_strides

REPO = pathlib.Path(__file__).resolve().parents[2]
FRAME_RATES = (20, 30, 40, 60, 120)
TOKEN_MS = (50, 100, 200, 300, 400, 500, 600)
FAMILIES = ("fsq", "rvq")
BASE_PART = "tokenizer/causal_heading"
WINDOW_SECONDS = 4.8
MAX_CLIP_SECONDS = 9.8
MIN_CLIP_SECONDS = 2.0
RVQ_CODEBOOK = 1024
HELDOUT = "data/HumanML3D_120fps_heldout"
HELDOUT_FPS = 120
MICRO_BATCHES = MappingProxyType({120: 2})
CONFIG_DIR = REPO / "runs" / "configs" / "token_grid"
OUT_DIR = REPO / "runs" / "outputs" / "token_grid"
LOG_DIR = REPO / "runs" / "logs" / "train"
PAPER_DIR = REPO / "docs" / "paper" / "pics"


@dataclass(frozen=True)
class StageRecipe:
    families: tuple[str, ...]
    epochs: int
    eval_every: int
    lr_schedule: str
    patience: int


STAGES = MappingProxyType(
    {
        "screen": StageRecipe(("fsq",), 50, 5, "constant", 0),
        "long": StageRecipe(FAMILIES, 500, 10, "cosine", 50),
    }
)
NATIVE_KEYS = (
    "mpjpe_mm",
    "velocity_rms_m_s",
    "relative_acceleration_error",
    "contact_disagreement",
)


@dataclass(frozen=True)
class Cell:
    name: str
    family: str
    fps: int
    token_ms: int
    downsample: int
    window: int
    batch: int
    micro_batches: int
    epochs: int
    eval_every: int
    lr_schedule: str
    patience: int
    config: str
    native: str


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tokenizers over frame rate and token length.")
    parser.add_argument("action", choices=("plan", "views", "collect"))
    parser.add_argument("--stage", choices=tuple(STAGES), required=True)
    parser.add_argument("--fps", type=int, nargs="+", default=list(FRAME_RATES))
    parser.add_argument("--token-ms", type=int, nargs="+", default=list(TOKEN_MS))
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=None)
    parser.add_argument(
        "--batch", type=int, nargs="+", default=[128], help="one value, or one per --fps"
    )
    parser.add_argument(
        "--micro-batches",
        type=int,
        nargs="+",
        default=None,
        help="parts per batch, one value or one per --fps; default MICRO_BATCHES",
    )
    parser.add_argument("--paper", action="store_true", help="collect: also write the paper CSV")
    return parser.parse_args()


def token_frames(fps: int, token_ms: int) -> int | None:
    frames, rest = divmod(fps * token_ms, 1000)

    if rest or frames < 1:
        return None

    try:
        downsample_strides(frames)
    except ValueError:
        return None

    return frames


def cell_window(fps: int, downsample: int) -> int:
    return math.ceil(WINDOW_SECONDS * fps / downsample) * downsample


def value_for(fps: int, values: list[int], rates: list[int], flag: str) -> int:
    if len(values) == 1:
        return values[0]

    if len(values) != len(rates):
        raise ValueError(f"{flag} takes one value, or one value per --fps")

    return dict(zip(rates, values, strict=True))[fps]


def micro_batches_for(fps: int, arguments: argparse.Namespace) -> int:
    if arguments.micro_batches is None:
        return MICRO_BATCHES.get(fps, 1)

    return value_for(fps, arguments.micro_batches, arguments.fps, "--micro-batches")


def residual_shape(tokenizer: dict, downsample: int) -> dict:
    return {
        "width": tokenizer["width"],
        "downsample": downsample,
        "n_resblocks": tokenizer.get("n_resblocks", 3),
        "num_quantizers": tokenizer["num_quantizers"],
        "codebook_size": RVQ_CODEBOOK,
    }


def cell_settings(fps: int, downsample: int, family: str) -> dict:
    merged = merged_config([BASE_PART], REPO / BASE_CONFIG, REPO / PARTS_DIR)
    max_frames = round(MAX_CLIP_SECONDS * fps)
    tokenizer = {**merged["tokenizer"], "downsample": downsample, "kind": family}
    merged["tokenizer"] = tokenizer
    merged["rvq_baseline"] = {
        **merged.get("rvq_baseline", {}),
        **residual_shape(tokenizer, downsample),
    }
    merged["data"] = {
        **merged["data"],
        "fps": fps,
        "max_motion_len": max_frames,
        "min_motion_len": round(MIN_CLIP_SECONDS * fps),
    }
    prefix = load_config(REPO / BASE_CONFIG).text_encoder.prefix_len
    needed = prefix + math.ceil(max_frames / downsample)
    merged["generator"] = {
        **merged["generator"],
        "max_seq_len": max(merged["generator"]["max_seq_len"], needed),
    }
    return merged


def stage_cells(arguments: argparse.Namespace) -> list[Cell]:
    stage = STAGES[arguments.stage]
    families = tuple(arguments.families) if arguments.families else stage.families
    cells = []

    for family in families:
        for fps in arguments.fps:
            for token_ms in arguments.token_ms:
                downsample = token_frames(fps, token_ms)

                if downsample is None:
                    continue

                name = f"tg_{family}_{fps}fps_{token_ms}ms_e{stage.epochs}"
                cells.append(
                    Cell(
                        name=name,
                        family=family,
                        fps=fps,
                        token_ms=token_ms,
                        downsample=downsample,
                        window=cell_window(fps, downsample),
                        batch=value_for(fps, arguments.batch, arguments.fps, "--batch"),
                        micro_batches=micro_batches_for(fps, arguments),
                        epochs=stage.epochs,
                        eval_every=stage.eval_every,
                        lr_schedule=stage.lr_schedule,
                        patience=stage.patience,
                        config=(CONFIG_DIR / f"{name}.yaml").relative_to(REPO).as_posix(),
                        native=(OUT_DIR / f"{name}_native.json").relative_to(REPO).as_posix(),
                    )
                )

    return cells


def cells_path(stage: str) -> pathlib.Path:
    return OUT_DIR / f"cells_{stage}.json"


def write_plan(cells: list[Cell], stage: str) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for cell in cells:
        settings = cell_settings(cell.fps, cell.downsample, cell.family)
        header = f"# token grid cell {cell.name}: {cell.fps} fps, {cell.token_ms} ms, {cell.downsample} frames per token\n"
        text = header + yaml.safe_dump(settings, sort_keys=False)
        path = REPO / cell.config
        path.write_text(text, encoding="utf-8")
        load_config(path)

    cells_path(stage).write_text(
        json.dumps([asdict(cell) for cell in cells], indent=1), encoding="utf-8"
    )


def read_cells(stage: str) -> list[Cell]:
    path = cells_path(stage)

    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run the plan action first")

    return [Cell(**row) for row in json.loads(path.read_text(encoding="utf-8"))]


def build_views(cells: list[Cell]) -> None:
    seen: set[int] = set()

    for cell in cells:
        if cell.fps in seen:
            continue

        seen.add(cell.fps)
        config = with_data_view(load_config(REPO / cell.config))
        print(f"{cell.fps} fps view: {config.paths.hml3d_out_dir}")


def newest_run_dir(cell: Cell) -> pathlib.Path | None:
    runs = sorted(LOG_DIR.glob(f"*_tokenizer_{cell.name}"))
    return runs[-1] if runs else None


def run_records(cell: Cell) -> list[dict]:
    run_dir = newest_run_dir(cell)

    if run_dir is None or not (run_dir / "metrics.jsonl").is_file():
        return []

    lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def training_summary(records: list[dict]) -> dict[str, object]:
    validation = [r for r in records if r.get("split") == "val" and not r.get("final")]
    final = [r for r in records if r.get("final")]

    if not validation or not final:
        return {}

    best = min(validation, key=lambda record: record["recon_fid"])
    return {
        "epochs_run": max(int(r["epoch"]) for r in records if "epoch" in r and "recon" in r),
        "best_epoch": int(best["epoch"]),
        "val_recon_fid": round(float(final[-1]["recon_fid"]), 5),
        "val_mpjpe_mm": round(float(final[-1]["mpjpe_mm"]), 2),
    }


def native_summary(cell: Cell) -> dict[str, object]:
    path = REPO / cell.native

    if not path.is_file():
        return {}

    summary = json.loads(path.read_text(encoding="utf-8"))["summary"]
    row: dict[str, object] = {}

    for key in NATIVE_KEYS:
        mean, low, high = summary[key]
        row[f"native_{key}"] = round(mean, 5)
        row[f"native_{key}_low"] = round(low, 5)
        row[f"native_{key}_high"] = round(high, 5)

    return row


def result_rows(cells: list[Cell]) -> list[dict[str, object]]:
    rows = []

    for cell in cells:
        trained = training_summary(run_records(cell))
        scored = native_summary(cell)
        rows.append(
            {
                "name": cell.name,
                "family": cell.family,
                "fps": cell.fps,
                "token_ms": cell.token_ms,
                "frames_per_token": cell.downsample,
                "tokens_per_second": round(1000 / cell.token_ms, 3),
                "window_frames": cell.window,
                "done": bool(trained and scored),
                **trained,
                **scored,
            }
        )

    return rows


def write_rows(rows: list[dict[str, object]], path: pathlib.Path) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    arguments = parse_arguments()

    if arguments.action == "plan":
        cells = stage_cells(arguments)
        write_plan(cells, arguments.stage)
        print(f"{len(cells)} cells written to {cells_path(arguments.stage)}")
        return

    cells = read_cells(arguments.stage)

    if arguments.action == "views":
        build_views(cells)
        return

    rows = result_rows(cells)
    write_rows(rows, OUT_DIR / f"results_{arguments.stage}.csv")
    print(f"{sum(bool(row['done']) for row in rows)} of {len(rows)} cells done")

    if arguments.paper:
        write_rows(
            [row for row in rows if row["done"]], PAPER_DIR / f"token_grid_{arguments.stage}.csv"
        )


if __name__ == "__main__":
    main()
