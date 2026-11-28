import importlib.util
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "dataset" / "data_card.py"


def card(monkeypatch):
    spec = importlib.util.spec_from_file_location("data_card", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_captions_are_compared_without_case_space_and_final_dot(monkeypatch):
    module = card(monkeypatch)

    assert module.normalized_caption("  A man walks forward. ") == "a man walks forward"


def test_overlap_counts_held_out_clips_that_share_a_train_caption(monkeypatch):
    module = card(monkeypatch)
    captions = {
        "train": {"a": {"a man walks"}, "b": {"a man jumps"}},
        "test": {"c": {"a man walks", "he waves"}, "d": {"she sits"}, "e": {"she sits"}},
    }

    report = module.caption_leakage(captions)

    assert report["test"] == {"clips": 3, "clips_sharing_a_train_caption": 1}
    assert report["duplicate_captions_inside_test"] == 1
