import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "dataset" / "extract_amass_subsets.py"


def driver(monkeypatch):
    spec = importlib.util.spec_from_file_location("extract_amass_subsets", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


RATES = (
    ("./pose_data/Eyes_Japan_Dataset/aita/walk-01_poses.npy", 120),
    ("./pose_data/MPI_HDM05/bk/HDM_bk_01_poses.npy", 120),
    ("./pose_data/KIT/3/walking_poses.npy", 100),
)


def test_subset_rates_match_archive_names_to_index_names(monkeypatch):
    module = driver(monkeypatch)

    assert module.subset_rates(list(RATES), "EyesJapanDataset") == [RATES[0]]
    assert module.subset_rates(list(RATES), "HDM05") == [RATES[1]]
    assert module.subset_rates(list(RATES), "KIT") == [RATES[2]]


def test_held_out_rates_keep_only_the_protected_sources(monkeypatch):
    module = driver(monkeypatch)
    rows = [
        {"source_path": "./pose_data/KIT/3/walking_poses.npy", "stored_fps": "100", "status": "ok"},
        {"source_path": "./pose_data/KIT/4/run_poses.npy", "stored_fps": "100", "status": "ok"},
        {
            "source_path": "./pose_data/KIT/5/jump_poses.npy",
            "stored_fps": "100",
            "status": "no_match",
        },
    ]
    protected = {"./pose_data/KIT/4/run_poses.npy", "./pose_data/KIT/5/jump_poses.npy"}

    assert module.held_out_rates(rows, protected) == [("./pose_data/KIT/4/run_poses.npy", 100)]


def test_held_out_sources_at_the_label_rate_need_no_raw_files(monkeypatch):
    module = driver(monkeypatch)

    assert module.needs_raw([("a", 120), ("b", 120)], held_out=True) is False
    assert module.needs_raw([("a", 120), ("b", 100)], held_out=True) is True
    assert module.needs_raw([("a", 120)], held_out=False) is True


def test_held_out_poses_go_to_their_own_folder_so_train_builds_never_see_them(monkeypatch):
    module = driver(monkeypatch)

    assert module.clocked_folder(held_out=False) == "pose_data_clocked"
    assert module.clocked_folder(held_out=True) == "pose_data_clocked_heldout"


def test_both_clocks_train_and_held_out_sources_in_one_pass(monkeypatch):
    module = driver(monkeypatch)

    assert module.clock_modes(both=True, held_out=False) == (False, True)
    assert module.clock_modes(both=False, held_out=True) == (True,)
    assert module.clock_modes(both=False, held_out=False) == (False,)


def test_unpacking_stops_when_raw_files_of_another_subset_remain(tmp_path, monkeypatch):
    module = driver(monkeypatch)
    (tmp_path / "CMU" / "01").mkdir(parents=True)
    (tmp_path / "CMU" / "01" / "a_stageii.npz").write_bytes(b"")

    with pytest.raises(RuntimeError, match="a_stageii.npz"):
        module.require_no_raw(tmp_path)


def test_removing_raw_files_keeps_the_licences(tmp_path, monkeypatch):
    module = driver(monkeypatch)
    (tmp_path / "SFU" / "0005").mkdir(parents=True)
    (tmp_path / "SFU" / "0005" / "walk_stageii.npz").write_bytes(b"")
    (tmp_path / "SFU" / "LICENSE.txt").write_text("licence", encoding="utf-8")

    assert module.remove_raw(tmp_path) == 1
    assert not list(tmp_path.rglob("*.npz"))
    assert (tmp_path / "SFU" / "LICENSE.txt").is_file()
