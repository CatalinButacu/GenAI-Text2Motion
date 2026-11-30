import argparse
import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

from text2motion.app.config.loading import load_config
from text2motion.tokenization.contracts import TokenizerKind

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "research" / "token_grid.py"


def grid(monkeypatch):
    spec = importlib.util.spec_from_file_location("token_grid", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def arguments(module, **values) -> argparse.Namespace:
    defaults = {
        "stage": "screen",
        "fps": list(module.FRAME_RATES),
        "token_ms": list(module.TOKEN_MS),
        "families": None,
        "batch": [128],
        "micro_batches": None,
    }
    return argparse.Namespace(**(defaults | values))


@pytest.mark.parametrize(
    ("fps", "token_ms", "frames"),
    [(20, 200, 4), (20, 500, 10), (30, 100, 3), (30, 50, None), (120, 600, 72), (40, 300, 12)],
)
def test_token_frames_follow_the_frame_rate(monkeypatch, fps, token_ms, frames):
    assert grid(monkeypatch).token_frames(fps, token_ms) == frames


def test_the_window_is_4_8_s_rounded_up_to_whole_tokens(monkeypatch):
    module = grid(monkeypatch)
    assert module.cell_window(20, 4) == 96
    assert module.cell_window(20, 10) == 100
    assert module.cell_window(120, 60) == 600


def test_the_screen_stage_has_34_fsq_cells(monkeypatch):
    module = grid(monkeypatch)
    cells = module.stage_cells(arguments(module))
    assert len(cells) == 34
    assert {cell.family for cell in cells} == {"fsq"}
    assert ("tg_fsq_20fps_200ms_e50", 4) in {(cell.name, cell.downsample) for cell in cells}


def test_the_long_stage_has_both_families(monkeypatch):
    module = grid(monkeypatch)
    cells = module.stage_cells(arguments(module, stage="long", fps=[20], token_ms=[200]))
    assert [(cell.family, cell.epochs, cell.patience) for cell in cells] == [
        ("fsq", 500, 50),
        ("rvq", 500, 50),
    ]


def test_a_batch_per_frame_rate_needs_one_value_per_rate(monkeypatch):
    module = grid(monkeypatch)
    with pytest.raises(ValueError, match="--batch takes one value"):
        module.value_for(20, [128, 64, 32], [20, 60], "--batch")
    assert module.value_for(60, [128, 64], [20, 60], "--batch") == 64


def test_only_120_fps_splits_its_batch_by_default(monkeypatch):
    module = grid(monkeypatch)
    cells = module.stage_cells(arguments(module, token_ms=[100]))
    assert {(cell.fps, cell.batch, cell.micro_batches) for cell in cells} == {
        (20, 128, 1),
        (30, 128, 1),
        (40, 128, 1),
        (60, 128, 1),
        (120, 128, 2),
    }
    chosen = arguments(module, fps=[60], token_ms=[100], micro_batches=[4])
    assert [cell.micro_batches for cell in module.stage_cells(chosen)] == [4]


@pytest.mark.parametrize("family", ["fsq", "rvq"])
def test_a_cell_config_loads_with_a_matching_residual_shape(monkeypatch, tmp_path, family):
    module = grid(monkeypatch)
    path = tmp_path / "cell.yaml"
    path.write_text(yaml.safe_dump(module.cell_settings(120, 72, family)), encoding="utf-8")
    config = load_config(path)
    assert config.data.fps == 120
    assert config.data.max_motion_len == 1176
    assert config.tokenizer.downsample == config.rvq_baseline.downsample == 72
    assert config.tokenizer.kind == TokenizerKind(family)
    assert config.rvq_baseline.codebook_size == 1024


def test_the_summary_reads_the_best_and_final_records(monkeypatch):
    module = grid(monkeypatch)
    records = [
        {"epoch": 5, "recon": 0.3},
        {"epoch": 5, "split": "val", "recon_fid": 0.4, "mpjpe_mm": 90.0},
        {"epoch": 10, "recon": 0.2},
        {"epoch": 10, "split": "val", "recon_fid": 0.2, "mpjpe_mm": 80.0},
        {"epoch": 10, "split": "val", "final": True, "recon_fid": 0.2, "mpjpe_mm": 80.0},
    ]
    assert module.training_summary(records) == {
        "epochs_run": 10,
        "best_epoch": 10,
        "val_recon_fid": 0.2,
        "val_mpjpe_mm": 80.0,
    }
    assert module.training_summary(records[:2]) == {}
