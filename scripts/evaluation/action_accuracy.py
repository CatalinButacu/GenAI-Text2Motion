# .\.venv\Scripts\python.exe scripts\evaluation\action_accuracy.py --out artifacts\action_accuracy.pt
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from text2motion.dataset.registry.keys import base_clip
from text2motion.dataset.registry.lookup import SplitRegistry
from text2motion.dataset.sources.babel.index import index_frames, read_clip_table
from text2motion.dataset.sources.babel.labels import BabelLabel, annotation_labels, read_sequences
from text2motion.evaluation import embeddings as guo
from text2motion.evaluation.guo import checkpoint
from text2motion.evaluation.nn_matcher import build_guo_text_builder
from text2motion.motion.representation import FPS
from text2motion.motion.storage import FEATURES_DIR, atomic_torch_save, listed_clip_ids

DATA = Path("data")
MATCHER = DATA / "models" / "evaluator" / "extracted"
DEFAULT_MATCHER = MATCHER / "text_mot_match" / "model" / "finest.tar"
DEFAULT_STATS = MATCHER / "Comp_v6_KLD005" / "meta"
VIEW = DATA / "views" / "BABEL_120fps_to_20fps_stride"
MIN_RECORDINGS = 30
BATCH_SIZE = 32
MotionEmbedder = Callable[[list[np.ndarray]], np.ndarray]


class ActionClip(NamedTuple):
    name: str
    recording: str
    category: str


def split_recordings(view: Path, registry: SplitRegistry) -> tuple[dict[str, str], dict[str, str]]:
    train_ids = listed_clip_ids(view / "train_legal.txt")
    val_ids = listed_clip_ids(view / "val_strict.txt")
    train = {base_clip(name): registry.recording_of("babel", name) for name in train_ids}
    val = {base_clip(name): registry.recording_of("babel", name) for name in val_ids}
    if overlap := set(train.values()) & set(val.values()):
        raise ValueError(f"recording overlap between train_legal and val_strict: {min(overlap)}")
    for name in train:
        if not registry.train_legal("babel", name):
            raise ValueError(f"{name} is not train_legal in the registry")
    for name in val:
        if registry.split("babel", name, "strict") != "val":
            raise ValueError(f"{name} is not val_strict in the registry")
    return train, val


def single_category(row: dict[str, str], labels: list[BabelLabel]) -> str | None:
    frames = int(row["start_frame"]), int(row["end_frame"])
    start, end = float(row["start"]), float(row["end"])
    exact, present = set(), set()
    for label in labels:
        if index_frames(row["source_path"], label.start, label.end) == frames:
            exact.update(label.categories)
        elif min(end, label.end) - max(start, label.start) >= 1 / FPS:
            present.update(label.categories)
    if len(exact) == 1 and not present.difference(exact):
        return next(iter(exact))
    return None


def indexed_actions(table: Path, babel: Path, recordings: dict[str, str]) -> list[ActionClip]:
    sequences = read_sequences(babel)
    by_sid: dict[int, list[BabelLabel]] = {}
    clips = []
    for row in read_clip_table(table):
        name, sid = row["new_name"], int(row["sid"])
        if name not in recordings or row["kind"] != "segment":
            continue
        if sid not in by_sid:
            record = sequences[sid]
            by_sid[sid] = [
                label
                for annotation in record["annotations"]
                for label in annotation_labels(record, annotation)
                if label.is_action and label.categories
            ]
        if category := single_category(row, by_sid[sid]):
            clips.append(ActionClip(name, recordings[name], category))
    return clips


def recording_counts(clips: Sequence[ActionClip]) -> dict[str, int]:
    return dict(Counter(category for category, _ in {(c.category, c.recording) for c in clips}))


def choose_categories(train: Sequence[ActionClip], k: int) -> tuple[str, ...]:
    counts = recording_counts(train)
    ranked = sorted(counts, key=lambda category: (-counts[category], category))
    eligible = tuple(category for category in ranked if counts[category] >= MIN_RECORDINGS)
    if not 2 <= k <= len(eligible):
        raise ValueError(
            f"--classes must be in [2, {len(eligible)}] with {MIN_RECORDINGS}+ recordings"
        )
    return eligible[:k]


def fit_classifier(embeddings: np.ndarray, targets: np.ndarray, k: int) -> dict[str, torch.Tensor]:
    x, y = torch.as_tensor(embeddings, dtype=torch.float64), torch.as_tensor(targets)
    if not torch.isfinite(x).all():
        raise ValueError("Guo produced non-finite training embeddings")
    counts = torch.bincount(y, minlength=k)
    if counts.numel() != k or (counts == 0).any():
        raise ValueError("fit requires examples of every class")
    weight = x.new_zeros((k, x.shape[1]), requires_grad=True)
    bias = x.new_zeros(k, requires_grad=True)
    balance = counts.to(x.dtype).reciprocal()
    optimizer = torch.optim.LBFGS((weight, bias), max_iter=100, line_search_fn="strong_wolfe")

    def loss_step() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.cross_entropy(F.linear(x, weight, bias), y, weight=balance)
        loss += 0.001 * weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(loss_step)
    if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
        raise RuntimeError("action classifier fit produced non-finite parameters")
    return {"weight": weight.detach(), "bias": bias.detach()}


def classification_scores(predicted: np.ndarray, targets: np.ndarray, categories: tuple[str, ...]):
    correct = predicted == targets
    recall = {
        category: float(correct[targets == idx].mean())
        for idx, category in enumerate(categories)
        if (targets == idx).any()
    }
    return {
        "accuracy": float(correct.mean()),
        "balanced_accuracy": sum(recall.values()) / len(recall),
        "per_class_recall": recall,
    }


def target_indices(labels: Sequence[str], categories: tuple[str, ...]) -> np.ndarray:
    indices = {category: idx for idx, category in enumerate(categories)}
    unknown = set(labels).difference(indices)
    if unknown or not len(labels):
        raise ValueError(f"expected nonempty known action labels; unknown: {sorted(unknown)}")
    return np.array([indices[label] for label in labels], dtype=np.int64)


@dataclass(frozen=True)
class ActionAccuracy:
    categories: tuple[str, ...]
    classifier: dict[str, torch.Tensor]
    embed: MotionEmbedder

    def score_embeddings(self, embeddings: np.ndarray, targets: np.ndarray):
        if not np.isfinite(embeddings).all():
            raise ValueError("Guo produced non-finite embeddings")
        x = torch.as_tensor(embeddings, dtype=self.classifier["weight"].dtype)
        predicted = F.linear(x, **self.classifier).argmax(dim=1).numpy()
        return classification_scores(predicted, targets, self.categories)

    def score_generated(self, motions: Sequence[np.ndarray], labels: Sequence[str]):
        """Score raw 20 Hz HumanML3D-263 features; macro-average over requested classes."""
        targets = target_indices(labels, self.categories)
        if len(motions) != len(labels):
            raise ValueError("expected one action label per generated motion")
        return self.score_embeddings(self.embed(list(motions)), targets)


def guo_motion_embedder(encoder) -> MotionEmbedder:
    mean, std = checkpoint.load_guo_motion_normalization_stats(DEFAULT_STATS)
    kwargs = dict(guo_motion_mean=mean, guo_motion_std=std, device="cpu")
    return partial(guo.compute_guo_motion_embeddings, encoder, **kwargs)


def clip_embeddings(embed: MotionEmbedder, view: Path, clips: list[ActionClip]) -> np.ndarray:
    folder = view / FEATURES_DIR
    batches = []
    for start in range(0, len(clips), BATCH_SIZE):
        batches.append(
            embed([np.load(folder / f"{c.name}.npy") for c in clips[start : start + BATCH_SIZE]])
        )
    return np.concatenate(batches)


def load_action_accuracy(path: Path) -> ActionAccuracy:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    motion, _ = checkpoint.load_frozen_guo_embedding_encoders(DEFAULT_MATCHER)
    return ActionAccuracy(saved["categories"], saved["classifier"], guo_motion_embedder(motion))


def retrieval_scores(text, embeddings: np.ndarray, targets: np.ndarray, categories):
    build_inputs = build_guo_text_builder(DATA / "models" / "glove" / "glove")
    inputs = [
        build_inputs([f"{word}/NOUN" for word in re.findall(r"[a-z]+", category.lower())])
        for category in categories
    ]
    queries = guo.compute_guo_text_embeddings(text, inputs, "cpu")
    distances = np.linalg.norm(embeddings[:, None] - queries[None, :], axis=-1)
    return classification_scores(distances.argmin(axis=1), targets, categories)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit and evaluate a Guo-based BABEL action probe")
    parser.add_argument("--classes", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    train_ids, val_ids = split_recordings(VIEW, SplitRegistry(DATA / "splits" / "registry_v3"))
    index = DATA / "BABEL_120fps" / "babel_clips.csv"
    babel = DATA / "raw" / "babel" / "babel_v1.0_release"
    clips = indexed_actions(index, babel, train_ids | val_ids)
    train = [clip for clip in clips if clip.name in train_ids]
    categories = choose_categories(train, args.classes)
    train = [clip for clip in train if clip.category in categories]
    val = [clip for clip in clips if clip.name in val_ids and clip.category in categories]
    if missing := set(categories).difference(recording_counts(val)):
        raise ValueError(f"val_strict has no single-action clips for {sorted(missing)}")
    motion, text = checkpoint.load_frozen_guo_embedding_encoders(DEFAULT_MATCHER)
    embed = guo_motion_embedder(motion)
    train_targets = target_indices([c.category for c in train], categories)
    state = fit_classifier(clip_embeddings(embed, VIEW, train), train_targets, len(categories))
    val_x = clip_embeddings(embed, VIEW, val)
    val_y = target_indices([clip.category for clip in val], categories)
    report = {
        "chance": 1 / len(categories),
        "train_recordings": recording_counts(train),
        "val_recordings": recording_counts(val),
        "val_clips": len(val),
        "real_ceiling": ActionAccuracy(categories, state, embed).score_embeddings(val_x, val_y),
        "zero_shot_guo": retrieval_scores(text, val_x, val_y, categories),
    }
    atomic_torch_save({"categories": categories, "classifier": state, "report": report}, args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
