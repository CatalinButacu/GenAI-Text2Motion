import csv
from collections import Counter
from pathlib import Path

import pytest

from text2motion.dataset.registry.assign import (
    TEST,
    TRAIN,
    VAL,
    RecordingRow,
    hashed_split,
    recording_rows,
    strongest,
)
from text2motion.dataset.registry.keys import base_clip, humman_keys, source_keys
from text2motion.dataset.registry.lookup import SplitRegistry, write_registry

REGISTRY = Path("data/splits/registry_v3")


def test_amass_humanact_and_humman_sources_get_recording_and_person_keys():
    recording, person = source_keys("./pose_data/KIT/3/kick_high_left02_poses.npy")
    assert person == "kit/3" and recording.startswith("kit/3/")
    assert source_keys("./pose_data/humanact12/humanact12/P11G01R02F1812T1847A0402.npy") == (
        "humanact12/p11g01r02f1812t1847a0402",
        "humanact12/p11",
    )
    assert humman_keys("p000438_a000040") == ("humman/p000438_a000040", "humman/p000438")
    with pytest.raises(ValueError, match="HuMMan"):
        humman_keys("p000438")


def test_the_hash_split_is_stable_and_close_to_80_5_15():
    assert hashed_split("kit/3") == hashed_split("kit/3")
    counts = Counter(hashed_split(f"person/{i}") for i in range(20000))
    assert abs(counts[TRAIN] / 20000 - 0.80) < 0.015
    assert abs(counts[VAL] / 20000 - 0.05) < 0.01
    assert abs(counts[TEST] / 20000 - 0.15) < 0.015


def test_test_beats_validation_beats_train():
    assert strongest([TRAIN, VAL, TRAIN]) == VAL
    assert strongest([VAL, TEST]) == TEST
    with pytest.raises(ValueError, match="unknown"):
        strongest(["holdout"])


def test_a_recording_is_train_legal_only_when_both_protocols_say_train():
    assert RecordingRow("r", "p", "d", TRAIN, TRAIN).train_legal
    assert not RecordingRow("r", "p", "d", TRAIN, TEST).train_legal
    assert not RecordingRow("r", "p", "d", VAL, TRAIN).train_legal


def test_recording_rows_take_the_strongest_official_split_and_hash_the_person():
    rows = recording_rows(
        {"rec/a": "person/1", "rec/b": "person/1"},
        {"rec/a": {"humanml3d"}, "rec/b": {"motion_only"}},
        {"rec/a": [TRAIN, TEST]},
    )
    assert [row.official for row in rows] == [TEST, TRAIN]
    assert rows[0].strict == rows[1].strict == hashed_split("person/1")


def test_the_lookup_follows_mirrors_and_fails_loud_on_unknown_clips(tmp_path: Path):
    rows = [
        RecordingRow("rec/a", "p/1", "humanml3d", TRAIN, TRAIN),
        RecordingRow("rec/b", "p/2", "humanml3d", TEST, TRAIN),
    ]
    write_registry(
        tmp_path, rows, [("humanml3d", "000001", "rec/a"), ("humanml3d", "000002", "rec/b")]
    )
    registry = SplitRegistry(tmp_path)
    assert base_clip("M000001") == "000001"
    assert registry.train_legal("humanml3d", "M000001")
    assert not registry.train_legal("humanml3d", "000002")
    assert registry.clips_in("humanml3d", TEST, "official") == ["000002"]
    with pytest.raises(KeyError, match="not in the split registry"):
        registry.recording_of("humanml3d", "999999")
    with pytest.raises(ValueError, match="protocol"):
        registry.split("humanml3d", "000001", "loose")


@pytest.mark.slow
def test_the_built_registry_keeps_people_and_recordings_in_one_split_and_held_out_off_training():
    with (REGISTRY / "recordings.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    strict_of_person: dict[str, set[str]] = {}
    for row in rows:
        strict_of_person.setdefault(row["person"], set()).add(row["strict"])
        if row["official"] != TRAIN or row["strict"] != TRAIN:
            assert row["train_legal"] == "0", row["recording"]
    assert all(len(splits) == 1 for splits in strict_of_person.values())
    assert len({row["recording"] for row in rows}) == len(rows)
