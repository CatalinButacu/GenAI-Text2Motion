import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("walkrun", "scripts/dataset/build_walkrun_views.py")
assert SPEC is not None and SPEC.loader is not None
WALKRUN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WALKRUN)


def write_texts(folder: Path, captions: dict[str, list[str]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for clip, lines in captions.items():
        (folder / f"{clip}.txt").write_text("".join(f"{line}#a/DET#0.0#0.0\n" for line in lines))


def test_a_clip_counts_only_when_every_caption_walks_or_runs(tmp_path, monkeypatch):
    texts = tmp_path / "texts"
    write_texts(
        texts,
        {
            "000001": ["a person walks forward", "someone is jogging"],
            "000002": ["a person walks", "a person sits down"],
            "000003": ["a person waves"],
        },
    )
    monkeypatch.setattr(WALKRUN, "TEXTS", texts)
    assert WALKRUN.walk_or_run("000001") and WALKRUN.walk_or_run("M000001")
    assert not WALKRUN.walk_or_run("000002")
    assert not WALKRUN.walk_or_run("000003")
    assert not WALKRUN.walk_or_run("999999")


def test_missing_lists_and_empty_subsets_fail_loud(tmp_path, monkeypatch):
    texts = tmp_path / "texts"
    write_texts(texts, {"000003": ["a person waves"]})
    monkeypatch.setattr(WALKRUN, "TEXTS", texts)
    view = tmp_path / "view"
    view.mkdir()
    with pytest.raises(FileNotFoundError, match="registry lists"):
        WALKRUN.subset_lists(view)
    for name in ("train_legal.txt", "val.txt"):
        (view / name).write_text("000003\n", encoding="utf-8")
    with pytest.raises(ValueError, match="subset is empty"):
        WALKRUN.subset_lists(view)
