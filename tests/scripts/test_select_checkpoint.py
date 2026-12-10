import json
from pathlib import Path

import pytest
from scripts.evaluation import select_checkpoint as sc


def check(epoch: int, fid: float, r3: float) -> dict:
    return {"epoch": epoch, "split": "val", "fid": fid, "r_top1": r3 / 2, "r_top3": r3}


def test_the_best_text_check_inside_the_fid_guard_wins():
    checks = [check(5, 3.0, 0.20), check(10, 1.4, 0.30), check(15, 1.8, 0.35), check(20, 2.1, 0.50)]
    assert sc.select_text_check(checks, 0.5, "r_top3")["epoch"] == 15


def test_a_zero_guard_keeps_the_lowest_fid():
    checks = [check(5, 2.0, 0.9), check(10, 1.4, 0.3)]
    assert sc.select_text_check(checks, 0.0, "r_top3")["epoch"] == 10


def test_a_negative_guard_fails_loud():
    with pytest.raises(ValueError, match="guard"):
        sc.select_text_check([check(5, 1.0, 0.1)], -1.0, "r_top3")


def test_only_validation_checks_count_and_the_last_record_per_epoch_wins():
    lines = [
        json.dumps({"epoch": 5, "ce": 3.0, "lr": 1e-4}),
        json.dumps(check(5, 9.0, 0.1)),
        json.dumps(check(5, 2.0, 0.2)),
        "",
    ]
    assert sc.validation_checks(lines) == [check(5, 2.0, 0.2)]


def test_a_metrics_file_without_checks_fails_loud():
    with pytest.raises(ValueError, match="no validation checks"):
        sc.validation_checks([json.dumps({"epoch": 1, "ce": 3.0})])


def test_the_check_path_matches_the_trainer_naming():
    from text2motion.app.stages.train_generator_setup import check_checkpoint_path

    base = Path("runs/checkpoints/generator/r320_map_mamba.pt")
    assert sc.check_path(base, 45) == check_checkpoint_path(base, 45)
    assert sc.check_path(base, 45).name == "r320_map_mamba_check045.pt"


def test_only_saved_checks_can_win_but_the_guard_uses_every_check():
    checks = [check(5, 1.0, 0.9), check(10, 1.4, 0.3), check(15, 2.0, 0.8)]
    assert sc.select_text_check(checks, 0.5, "r_top3", saved={10, 15})["epoch"] == 10
    with pytest.raises(ValueError, match="no saved check"):
        sc.select_text_check(checks, 0.5, "r_top3", saved={15})
