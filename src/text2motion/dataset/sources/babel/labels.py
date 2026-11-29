from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BABEL_TRAINING_SETS = ("train", "val", "extra_train", "extra_val")
SKIPPED_CATEGORIES = frozenset({"transition", "t pose", "a pose"})
TRANSITION_CATEGORY = "transition"
MIN_CLIP_SECONDS = 2.0
MAX_CLIP_SECONDS = 10.0
JOIN_TOLERANCE_SECONDS = 0.1
MAX_PAIR_OVERLAP_SECONDS = 1.0


############################################################
#       BabelLabel
############################################################
@dataclass(frozen=True)
class BabelLabel:
    sid: int
    feat_p: str
    start: float
    end: float
    text: str
    categories: tuple[str, ...]

    @property
    def seconds(self) -> float:
        return self.end - self.start

    @property
    def is_action(self) -> bool:
        return not SKIPPED_CATEGORIES.intersection(self.categories) and bool(self.text)

    @property
    def is_transition(self) -> bool:
        return TRANSITION_CATEGORY in self.categories


def read_sequences(root: Path) -> dict[int, dict[str, Any]]:
    sequences: dict[int, dict[str, Any]] = {}
    for name in BABEL_TRAINING_SETS:
        records = json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
        for record in records.values():
            known = sequences.setdefault(record["babel_sid"], {**record, "annotations": []})
            known["annotations"].extend(frame_annotations(record))
    return sequences


def frame_annotations(record: dict[str, Any]) -> list[dict[str, Any]]:
    if record.get("frame_anns"):
        return list(record["frame_anns"])
    return [record["frame_ann"]] if record.get("frame_ann") else []


def annotation_labels(record: dict[str, Any], annotation: dict[str, Any]) -> list[BabelLabel]:
    return [
        BabelLabel(
            sid=record["babel_sid"],
            feat_p=record["feat_p"],
            start=float(label["start_t"]),
            end=float(label["end_t"]),
            text=" ".join(str(label.get("raw_label") or "").split()).lower(),
            categories=tuple(label.get("act_cat") or ()),
        )
        for label in annotation["labels"]
        if label.get("start_t") is not None and label.get("end_t") is not None
    ]


def fits_clip(start: float, end: float) -> bool:
    return MIN_CLIP_SECONDS <= end - start <= MAX_CLIP_SECONDS


def action_segments(labels: Iterable[BabelLabel]) -> list[BabelLabel]:
    return [label for label in labels if label.is_action and fits_clip(label.start, label.end)]


def joined(first: BabelLabel, second: BabelLabel, labels: list[BabelLabel]) -> bool:
    if second.start <= first.end + JOIN_TOLERANCE_SECONDS:
        return first.end - second.start <= MAX_PAIR_OVERLAP_SECONDS
    return any(
        label.is_transition
        and label.start <= first.end + JOIN_TOLERANCE_SECONDS
        and label.end >= second.start - JOIN_TOLERANCE_SECONDS
        for label in labels
    )


def action_pairs(labels: list[BabelLabel]) -> list[BabelLabel]:
    actions = sorted((label for label in labels if label.is_action), key=lambda x: x.start)
    pairs = []
    for first, second in zip(actions, actions[1:], strict=False):
        ordered = first.start < second.start and first.end < second.end
        ordered = ordered and first.text != second.text
        if ordered and joined(first, second, labels) and fits_clip(first.start, second.end):
            text = f"{first.text}, then {second.text}"
            pairs.append(BabelLabel(first.sid, first.feat_p, first.start, second.end, text, ()))
    return pairs
