import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from text2motion.dataset.fixture import build_fixture_dataset

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "dataset" / "check_data.py"


def checker(monkeypatch):
    spec = importlib.util.spec_from_file_location("check_data", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def fixture(tmp_path: Path) -> Path:
    root = tmp_path / "fixture"
    build_fixture_dataset(root)
    manifest = {"recipe": {"fps": 20}, "written": 1, "complete": True}
    (root / "features_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_a_complete_folder_has_no_problems(tmp_path, monkeypatch):
    module = checker(monkeypatch)
    root = fixture(tmp_path)

    assert module.folder_problems(root, root / "texts", 20) == []


def test_a_missing_feature_file_and_a_wrong_rate_are_reported(tmp_path, monkeypatch):
    module = checker(monkeypatch)
    root = fixture(tmp_path)
    first = (root / "train.txt").read_text(encoding="utf-8").split()[0]
    (root / "new_joint_vecs" / f"{first}.npy").unlink()

    problems = module.folder_problems(root, root / "texts", 60)

    assert any("built at 20 fps" in problem for problem in problems)
    assert any(f"no features: ['{first}']" in problem for problem in problems)


def test_non_finite_statistics_are_reported(tmp_path, monkeypatch):
    module = checker(monkeypatch)
    root = fixture(tmp_path)
    std = np.load(root / "Std.npy")
    std[0] = 0.0
    np.save(root / "Std.npy", std)

    assert any("Std" in problem for problem in module.folder_problems(root, root / "texts", 20))


def test_a_joints_only_master_is_checked_by_its_joints(tmp_path, monkeypatch):
    module = checker(monkeypatch)
    root = tmp_path / "master"
    (root / "joints").mkdir(parents=True)
    (root / "texts").mkdir()
    manifest = {"recipe": {"fps": 120}, "written": 2}
    (root / "index_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for split, name in (("train", "000001"), ("val", "000002"), ("test", "000003")):
        (root / f"{split}.txt").write_text(name + "\n", encoding="utf-8")
        np.save(root / "joints" / f"{name}.npy", np.zeros((300, 22, 3), np.float32))
        caption = "a person walks.#a/DET#0.0#0.0\n"
        (root / "texts" / f"{name}.txt").write_text(caption, encoding="utf-8")

    assert module.folder_problems(root, root / "texts", 120, joints_only=True) == []
    np.save(root / "joints" / "000003.npy", np.full((300, 22, 3), np.nan, np.float32))
    assert module.folder_problems(root, root / "texts", 120, joints_only=True) == [
        "000003.npy is not a finite (frames, (22, 3)) array"
    ]


def test_a_view_matches_every_nth_master_frame_within_float_rounding(tmp_path, monkeypatch):
    module = checker(monkeypatch)
    master, view = tmp_path / "master", tmp_path / "view"
    for folder in (master, view):
        (folder / "joints").mkdir(parents=True)
    manifest = {"recipe": {"fps": 120}}
    (master / "index_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    joints = np.random.default_rng(0).normal(size=(240, 22, 3)).astype(np.float32)
    np.save(master / "joints" / "000001.npy", joints)
    np.save(view / "joints" / "000001.npy", joints[::2] + np.float32(5e-7))

    assert module.view_problems(view, master, 60) == []
    np.save(view / "joints" / "000001.npy", joints[1::2])
    assert module.view_problems(view, master, 60) == [
        "1 sampled view clips differ from the master: ['000001.npy']"
    ]
