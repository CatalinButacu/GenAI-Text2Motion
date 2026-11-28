import importlib.util
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "dataset" / "build_heldout_60fps.py"


def heldout(monkeypatch):
    spec = importlib.util.spec_from_file_location("build_heldout_60fps", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_only_base_names_of_val_and_test_are_cut(tmp_path, monkeypatch):
    module = heldout(monkeypatch)
    (tmp_path / "train.txt").write_text("000001\nM000001\n", encoding="utf-8")
    (tmp_path / "val.txt").write_text("000002\nM000002\n", encoding="utf-8")
    (tmp_path / "test.txt").write_text("000003\nM000003\n000004\n", encoding="utf-8")

    assert module.held_out_names(tmp_path) == {"val": ["000002"], "test": ["000003", "000004"]}


def test_the_split_lists_hold_each_built_clip_and_its_mirror(tmp_path, monkeypatch):
    module = heldout(monkeypatch)

    module.write_split_lists(tmp_path, {"val": ["000002"], "test": ["000003", "000004"]})

    assert (tmp_path / "val.txt").read_text(encoding="utf-8") == "000002\nM000002\n"
    assert (tmp_path / "test.txt").read_text(encoding="utf-8").split() == [
        "000003",
        "M000003",
        "000004",
        "M000004",
    ]
