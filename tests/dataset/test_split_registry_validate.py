import json
from pathlib import Path

import pytest

from text2motion.dataset.contracts import SOURCE_NAMES
from text2motion.dataset.registry.assign import TEST, TRAIN, VAL, RecordingRow, hashed_split
from text2motion.dataset.registry.collect import (
    COLLECTORS,
    EXEMPT,
    ClipRecord,
    SourceInputs,
    fingerprints,
    view_dataset,
)
from text2motion.dataset.registry.lookup import SplitRegistry, write_registry
from text2motion.dataset.registry.validate import (
    alignment_problems,
    benchmark_problems,
    collision_problems,
    coverage_problems,
    freshness_problems,
    join_problems,
    recording_problems,
    view_problems,
)


def row(
    name: str, person: str, official: str, strict: str | None = None, datasets: str = "humanml3d"
) -> RecordingRow:
    return RecordingRow(name, person, datasets, official, strict or hashed_split(person))


def person_in(split: str) -> str:
    return next(f"p/{i}" for i in range(1000) if hashed_split(f"p/{i}") == split)


def registry(tmp_path: Path, rows, clips) -> SplitRegistry:
    write_registry(tmp_path, rows, clips)
    return SplitRegistry(tmp_path)


def good(tmp_path: Path) -> SplitRegistry:
    rows = [row("rec/a", person_in(TRAIN), TRAIN), row("rec/b", person_in(TEST), TEST)]
    return registry(
        tmp_path, rows, [("humanml3d", "000001", "rec/a"), ("humanml3d", "000002", "rec/b")]
    )


def test_every_registered_source_is_covered_by_a_collector_or_a_reasoned_exemption():
    assert alignment_problems(SOURCE_NAMES, COLLECTORS, EXEMPT) == []


def test_a_new_source_without_a_collector_fails_alignment():
    problems = alignment_problems((*SOURCE_NAMES, "new_mocap"), COLLECTORS, EXEMPT)
    assert problems == ["source new_mocap has no registry collector and no exemption"]
    assert alignment_problems(SOURCE_NAMES, {**COLLECTORS, "ghost": None}, EXEMPT) == [
        "registry covers ghost, which is not a registered source"
    ]
    assert alignment_problems(("amass",), (), {"amass": " "}) == [
        "exemption for amass gives no reason"
    ]


def test_an_unknown_view_folder_fails_loud():
    with pytest.raises(ValueError, match="VIEW_PREFIXES"):
        view_dataset(Path("data/views/NewSet_20fps"))


def test_a_clean_registry_has_no_recording_problems(tmp_path: Path):
    assert recording_problems(good(tmp_path)) == []


def test_tampered_recordings_are_caught(tmp_path: Path):
    train, test = person_in(TRAIN), person_in(TEST)
    rows = [
        row("rec/a", train, TRAIN, strict=TEST),
        row("rec/b", test, "holdout"),
        row("rec/c", train, TRAIN),
    ]
    found = recording_problems(registry(tmp_path, rows, [("humanml3d", "x", "rec/zzz")]))
    assert any("rec/a: strict split does not match" in p for p in found)
    assert any("rec/b: official split 'holdout'" in p for p in found)
    assert any(f"person {train} sits in several strict splits" in p for p in found)
    assert any("points to unknown recording rec/zzz" in p for p in found)


def test_a_wrong_train_legal_flag_is_caught(tmp_path: Path):
    reg = good(tmp_path)
    reg.recordings["rec/b"]["train_legal"] = "1"
    assert recording_problems(reg) == ["rec/b: train_legal 1 disagrees with its splits"]


def test_coverage_catches_missing_and_misplaced_clips(tmp_path: Path):
    reg = good(tmp_path)
    records = [
        ClipRecord("humanml3d", "000001", "rec/a", "p", "s"),
        ClipRecord("humanml3d", "000009", "rec/a", "p", "s"),
        ClipRecord("humanml3d", "000002", "rec/a", "p", "s"),
    ]
    assert coverage_problems(reg, records) == [
        "humanml3d/000009 from the source index is not in the registry",
        "humanml3d/000002: registry says rec/b, source says rec/a",
    ]


def test_benchmark_catches_held_out_clips_on_train_recordings(tmp_path: Path):
    reg = good(tmp_path)
    assert benchmark_problems(reg, {"000001": TRAIN, "000002": TEST}) == []
    found = benchmark_problems(reg, {"000001": VAL})
    assert "humanml3d/000001 is val but its recording is official train" in found
    assert "humanml3d/000001 is val but its recording is legal for training" in found


def write_view(
    view: Path, train: list[str], legal: list[str], val: list[str], test: list[str]
) -> Path:
    view.mkdir(parents=True)
    for name, clips in (
        ("train.txt", train),
        ("train_legal.txt", legal),
        ("val_strict.txt", val),
        ("test_strict.txt", test),
    ):
        (view / name).write_text("".join(f"{c}\n" for c in clips), encoding="utf-8")
    return view


def test_a_clean_view_has_no_problems(tmp_path: Path):
    reg = good(tmp_path / "reg")
    view = write_view(
        tmp_path / "HumanML3D_x", ["000001", "M000001"], ["000001", "M000001"], [], ["000002"]
    )
    assert view_problems(view, reg, "humanml3d") == []


def test_view_faults_are_caught(tmp_path: Path):
    reg = good(tmp_path / "reg")
    view = write_view(
        tmp_path / "HumanML3D_x", ["000001", "000002"], ["000002", "000005"], [], ["000002"]
    )
    found = view_problems(view, reg, "humanml3d")
    assert any("000005, which is not in train.txt" in p for p in found)
    assert any("000002 is in both legal/test lists" in p for p in found)
    assert any("000002 is listed legal but its recording is held out" in p for p in found)
    assert any("000005 is not in the registry" in p for p in found)
    assert any("the training loader returns 000002, which is not legal" in p for p in found)


def test_a_changed_input_makes_the_registry_stale(tmp_path: Path):
    files = {name: tmp_path / name for name in ("i.csv", "m.csv", "h.csv", "b.csv", "w.csv")}
    for path in files.values():
        path.write_text("a\n", encoding="utf-8")
    splits = tmp_path / "splits"
    splits.mkdir()
    for split in ("train", "val", "test"):
        (splits / f"{split}.txt").write_text("", encoding="utf-8")
    inputs = SourceInputs(
        files["i.csv"], splits, files["m.csv"], files["h.csv"], files["b.csv"], files["w.csv"]
    )
    (tmp_path / "summary.json").write_text(
        json.dumps({"inputs": fingerprints(inputs)}), encoding="utf-8"
    )
    assert freshness_problems(tmp_path, inputs) == []
    files["m.csv"].write_text("b\n", encoding="utf-8")
    assert freshness_problems(tmp_path, inputs) == [
        f"{files['m.csv']} changed since the registry was built"
    ]


def test_two_files_collapsing_to_one_recording_are_caught():
    records = [
        ClipRecord("babel", "B1", "kit/3/walk", "kit/3", "./pose_data/KIT/3/walk_poses.npy"),
        ClipRecord("babel", "B2", "kit/3/walk", "kit/3", "pose_data/KIT/3/walk_poses.npy"),
        ClipRecord("babel", "B3", "kit/3/walk", "kit/3", "./pose_data/KIT/3/Walk_stageii.npy"),
    ]
    assert len(collision_problems(records)) == 1


def test_label_only_and_overlapping_motion_datasets_are_caught(tmp_path: Path):
    rows = [
        row("rec/a", person_in(TRAIN), TRAIN, datasets="babel"),
        row("rec/b", person_in(TRAIN), TRAIN, datasets="humanml3d+motion_only"),
        row("rec/c", person_in(TRAIN), TRAIN, datasets="babel+humanml3d"),
    ]
    found = join_problems(registry(tmp_path, rows, []))
    assert any(p.startswith("rec/a: only label datasets") for p in found)
    assert any(p.startswith("rec/b: held by") for p in found)
    assert len(found) == 2


@pytest.mark.slow
def test_the_real_registry_passes_every_check():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "validate_script", "scripts/dataset/validate_split_registry.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = module.all_problems(Path("data/splits/registry_v3"), Path("data/views"))
    assert {check: problems for check, problems in report.items() if problems} == {}
