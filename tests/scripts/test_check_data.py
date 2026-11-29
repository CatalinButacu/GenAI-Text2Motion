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
