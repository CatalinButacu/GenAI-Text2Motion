import csv
import json
from pathlib import Path

import numpy as np
import pytest

from text2motion.dataset.long.builders import RealTimeline
from text2motion.dataset.long.contracts import SegmentKind
from text2motion.dataset.long.recordings import (
    BabelLongSource,
    ClipSpan,
    WholeLongSource,
    planned_runs,
    run_features,
    timed_frames,
)
from text2motion.dataset.registry.lookup import SplitRegistry
from text2motion.dataset.sources.babel.labels import BABEL_TRAINING_SETS
from text2motion.motion.representation import DIM

SOURCE = "./pose_data/KIT/3/walk_poses.npy"
CLIPS = (
    ("B0", 1, 0, 40),
    ("B1", 1, 30, 30),
    ("B2", 1, 80, 30),
    ("B3", 2, 0, 50),
    ("B4", 1, 35, 10),
)


def span(name: str, start: int, length: int) -> ClipSpan:
    return ClipSpan(name, 1, SOURCE, start, length)


def label(start: float, end: float, text: str, category: str) -> dict:
    return {"start_t": start, "end_t": end, "raw_label": text, "act_cat": [category]}


def write_fixture(root: Path, legal: tuple[str, ...]) -> BabelLongSource:
    view, raw = root / "view", root / "raw"
    (view / "new_joint_vecs").mkdir(parents=True)
    raw.mkdir()
    with (root / "clips.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("new_name", "sid", "source_path", "start_frame", "end_frame"))
        for name, sid, start, length in CLIPS:
            writer.writerow((name, sid, SOURCE, start, start + length + 1))
            features = np.zeros((length, DIM), dtype=np.float32)
            features[:, 0] = np.arange(start, start + length)
            features[:, 1] = int(name[1:])
            np.save(view / "new_joint_vecs" / f"{name}.npy", features)
    lengths = {name: [length, 0, 0] for name, _, _, length in CLIPS}
    (view / "clip_lengths.json").write_text(json.dumps(lengths), encoding="utf-8")
    (view / "train_legal.txt").write_text("".join(f"{n}\nM{n}\n" for n in legal), encoding="utf-8")
    labels = [
        label(0.0, 2.0, "Walk", "walk"),
        label(2.0, 2.5, "transition", "transition"),
        label(2.5, 6.0, "jump", "jump"),
    ]
    record = {"babel_sid": 1, "feat_p": "KIT/3/walk_poses.npz", "frame_ann": {"labels": labels}}
    for name in BABEL_TRAINING_SETS:
        records = {"1": record} if name == "train" else {}
        (raw / f"{name}.json").write_text(json.dumps(records), encoding="utf-8")
    return BabelLongSource(view, root / "clips.csv", raw)


def test_overlapping_clips_switch_at_the_middle_of_the_overlap():
    (run,) = planned_runs([span("a", 0, 40), span("b", 30, 30), span("c", 35, 10)])
    assert run.start == 0 and run.frames == 60
    assert run.pieces == (("a", 0, 35), ("b", 5, 25))


def test_a_gap_between_clips_starts_a_new_run():
    first, second = planned_runs([span("a", 0, 20), span("b", 20, 10), span("c", 31, 5)])
    assert (first.start, first.frames, second.start, second.frames) == (0, 30, 31, 5)


def test_the_stitched_features_follow_the_recording_clock(tmp_path):
    source = write_fixture(tmp_path, ("B0", "B1", "B2", "B4"))
    first, second = source.runs()
    features = run_features(first, source.view / "new_joint_vecs")
    np.testing.assert_array_equal(features[:, 0], np.arange(0, 60))
    assert set(features[:, 1]) == {0.0, 1.0}
    assert (second.start, second.frames) == (80, 30)


def test_only_train_legal_clips_enter_and_mirrored_names_are_ignored(tmp_path):
    source = write_fixture(tmp_path, ("B0", "B2"))
    assert [(run.start, run.frames) for run in source.runs()] == [(0, 40), (80, 30)]


def test_labels_are_timed_in_frames_of_each_run_and_skip_transitions(tmp_path):
    first, second = write_fixture(tmp_path, ("B0", "B1", "B2")).recordings()
    assert first.labels == ((0, 40, "walk"), (50, 60, "jump"))
    assert second.labels == ((0, 30, "jump"),)
    assert first.features.shape == (60, DIM)


def test_a_legal_clip_without_a_length_fails_loud(tmp_path):
    source = write_fixture(tmp_path, ("B0",))
    (source.view / "clip_lengths.json").write_text("{}", encoding="utf-8")
    with pytest.raises(KeyError, match="no length"):
        source.runs()


def test_the_real_timeline_builds_from_loaded_recordings(tmp_path):
    recordings = write_fixture(tmp_path, ("B0", "B1")).recordings()
    sequence = RealTimeline(recordings, transition_frames=4).build(np.random.default_rng(0))
    kinds = [segment.kind for segment in sequence.segments]
    assert kinds.count(SegmentKind.TRANSITION) == 1 and len(sequence.features) == 60


@pytest.mark.slow
def test_real_babel_runs_are_train_legal_and_load():
    view = Path("data/views/BABEL_120fps_to_20fps_stride")
    source = BabelLongSource(
        view, Path("data/BABEL_120fps/babel_clips.csv"), Path("data/raw/babel/babel_v1.0_release")
    )
    runs = source.runs()
    registry = SplitRegistry(Path("data/splits/registry_v3"))
    assert len(runs) > 1000
    assert all(registry.train_legal("babel", name) for run in runs for name, _, _ in run.pieces)
    longest = max(runs, key=lambda run: run.frames)
    features = run_features(longest, view / "new_joint_vecs")
    assert features.shape == (longest.frames, DIM) and np.isfinite(features).all()


def write_whole_view(view, names, legal):
    (view / "new_joint_vecs").mkdir(parents=True)
    for name in names:
        np.save(view / "new_joint_vecs" / f"{name}.npy", np.zeros((40, 263), np.float32))
    (view / "train_legal.txt").write_text("".join(f"{n}\n" for n in legal), encoding="utf-8")
    return view


def test_whole_labels_become_frames_inside_the_recording():
    labels = [[0.0, 1.0, "walk"], [1.5, 9.0, "sit"], [3.0, 3.0, "empty"]]
    assert timed_frames(labels, 20, 40) == ((0, 20, "walk"), (30, 40, "sit"))


def test_whole_source_reads_only_legal_recordings(tmp_path):
    view = write_whole_view(tmp_path / "view", ["W1", "W2"], ["W1", "MW1"])
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"W1": [[0.0, 1.0, "walk"]], "W2": [[0.0, 1.0, "run"]]}))
    found = WholeLongSource(view, labels, fps=20).recordings()
    assert [r.labels for r in found] == [((0, 20, "walk"),)]


def test_whole_source_fails_loud_on_missing_labels_and_bad_settings(tmp_path):
    view = write_whole_view(tmp_path / "view", ["W1"], ["W1"])
    labels = tmp_path / "labels.json"
    labels.write_text("{}")
    with pytest.raises(KeyError, match="has no labels"):
        WholeLongSource(view, labels, fps=20).recordings()
    with pytest.raises(ValueError, match="positive"):
        WholeLongSource(view, labels, fps=0)
