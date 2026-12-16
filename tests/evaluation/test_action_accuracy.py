import numpy as np
import pytest
from scripts.evaluation import action_accuracy as action

from text2motion.dataset.registry.lookup import SplitRegistry
from text2motion.dataset.sources.babel.labels import BabelLabel


def test_separable_embeddings_score_perfectly_after_reload(tmp_path, monkeypatch):
    categories = ("walk", "jump", "sit")
    train = np.repeat(np.eye(3), (7, 4, 2), axis=0)
    targets = np.repeat(np.arange(3), (7, 4, 2))
    state = action.fit_classifier(train, targets, len(categories))
    path = tmp_path / "classifier.pt"
    action.atomic_torch_save({"categories": categories, "classifier": state}, path)
    monkeypatch.setattr(
        action.checkpoint, "load_frozen_guo_embedding_encoders", lambda _: (None, None)
    )
    monkeypatch.setattr(action, "guo_motion_embedder", lambda _: np.vstack)
    scorer = action.load_action_accuracy(path)

    scores = scorer.score_generated(list(2 * np.eye(3)[[2, 0, 1]]), ("sit", "walk", "jump"))

    assert scores == {
        "accuracy": 1.0,
        "balanced_accuracy": 1.0,
        "per_class_recall": {"walk": 1.0, "jump": 1.0, "sit": 1.0},
    }
    with pytest.raises(ValueError, match="unknown.*run"):
        scorer.score_generated([train[0]], ["run"])


def test_split_refuses_distinct_clips_from_same_recording(tmp_path):
    (tmp_path / "recordings.csv").write_text(
        "recording,person,datasets,official,strict,train_legal\n"
        "capture,actor,babel,train,train,1\n",
        encoding="utf-8",
    )
    (tmp_path / "clips.csv").write_text(
        "dataset,clip,recording\nbabel,B000001,capture\nbabel,B000002,capture\n",
        encoding="utf-8",
    )
    (tmp_path / "train_legal.txt").write_text("B000001\n", encoding="utf-8")
    (tmp_path / "val_strict.txt").write_text("MB000002\n", encoding="utf-8")

    with pytest.raises(ValueError, match="recording overlap.*capture"):
        action.split_recordings(tmp_path, SplitRegistry(tmp_path))


def test_single_action_rejects_overlapping_conflicting_categories():
    path = "ACCAD/subject/sample.npy"
    row = {
        "start_frame": "20",
        "end_frame": "80",
        "start": "1",
        "end": "4",
        "source_path": path,
    }
    walk = BabelLabel(1, path, 1.0, 4.0, "walking", ("walk",))
    adjacent = BabelLabel(1, path, 4.0, 6.0, "turning", ("turn",))
    overlapping = BabelLabel(1, path, 2.0, 2.5, "waving", ("wave",))

    assert action.single_category(row, [walk, adjacent]) == "walk"
    assert action.single_category(row, [walk, overlapping]) is None


def test_category_threshold_counts_recordings_not_clips():
    clips = [
        action.ActionClip(f"{category}-{i}", f"{category}-{i % recordings}", category)
        for category, recordings in (("jump", 31), ("walk", 30), ("sit", 29))
        for i in range(100)
    ]

    assert action.choose_categories(clips, 2) == ("jump", "walk")
    with pytest.raises(ValueError, match=r"\[2, 2\]"):
        action.choose_categories(clips, 3)
