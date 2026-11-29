from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from text2motion.dataset.sources.amass.reader import amass_capture_key
from text2motion.dataset.sources.amass.trim import head_trim_frames
from text2motion.dataset.sources.babel.labels import (
    BabelLabel,
    action_pairs,
    action_segments,
    annotation_labels,
    fits_clip,
)
from text2motion.dataset.sources.base import HML3D_FPS
from text2motion.dataset.splits.plan import HELD_OUT, SplitPlan

ARCHIVE_FOLDERS = MappingProxyType(
    {
        "DFaust67": "DFaust",
        "MPIHDM05": "HDM05",
        "MPILimits": "PosePrior",
        "MPImosh": "MoSh",
        "SSMsynced": "SSM",
        "Transitionsmocap": "Transitions",
        "TCDhandMocap": "TCDHands",
    }
)
CLIP_PREFIX = "B"
CLIP_FIELDS = ("new_name", "sid", "kind", "source_path", "start", "end", "start_frame", "end_frame")


############################################################
#       BabelClip
############################################################
@dataclass(frozen=True)
class BabelClip:
    sid: int
    kind: str
    source_path: str
    start: float
    end: float
    start_frame: int
    end_frame: int


def recording_paths(plan: SplitPlan) -> tuple[frozenset[str], dict[str, str]]:
    held, train = set(), {}
    for name, split in plan.split_of.items():
        source = plan.source_of.get(name)
        if source is None or "humanact12" in source:
            continue
        key = amass_capture_key(source)
        if split in HELD_OUT:
            held.add(key)
        else:
            train[key] = source
    return frozenset(held), {key: path for key, path in train.items() if key not in held}


def archive_member(feat_p: str) -> str:
    parts = Path(feat_p).parts
    folder = ARCHIVE_FOLDERS.get(parts[0], parts[0])
    stem = Path(parts[-1]).stem.removesuffix("_poses")
    return f"{folder}/{parts[-2]}/{stem}_stageii.npz"


def pose_source_path(feat_p: str, train_paths: dict[str, str]) -> str:
    known = train_paths.get(amass_capture_key(feat_p))
    if known is not None:
        return known
    return "./pose_data/" + archive_member(feat_p).removesuffix(".npz") + ".npy"


def index_frames(source_path: str, start: float, end: float) -> tuple[int, int] | None:
    trim = head_trim_frames(source_path, HML3D_FPS) / HML3D_FPS
    first, last = max(start, trim), end
    if not fits_clip(first, last):
        return None
    return round((first - trim) * HML3D_FPS), round((last - trim) * HML3D_FPS)


def sequence_clips(
    record: dict, source_path: str
) -> dict[tuple[str, int, int], tuple[BabelClip, set[str]]]:
    clips: dict[tuple[str, int, int], tuple[BabelClip, set[str]]] = {}
    for annotation in record["annotations"]:
        labels = annotation_labels(record, annotation)
        kinds = (("segment", action_segments(labels)), ("pair", action_pairs(labels)))
        for kind, chosen in kinds:
            for label in chosen:
                add_clip(clips, kind, label, source_path)
    return clips


def add_clip(clips: dict, kind: str, label: BabelLabel, source_path: str) -> None:
    frames = index_frames(source_path, label.start, label.end)
    if frames is None:
        return
    key = (kind, *frames)
    clip = BabelClip(label.sid, kind, source_path, label.start, label.end, *frames)
    clips.setdefault(key, (clip, set()))[1].add(label.text)


def babel_clips(
    sequences: dict[int, dict], plan: SplitPlan
) -> tuple[list[tuple[BabelClip, list[str]]], dict[str, int]]:
    held, train_paths = recording_paths(plan)
    counts: dict[str, int] = defaultdict(int)
    chosen = []
    for sid in sorted(sequences):
        record = sequences[sid]
        key = amass_capture_key(record["feat_p"])
        if key in held:
            counts["sequences_held_out"] += 1
            continue
        counts["sequences_in_train" if key in train_paths else "sequences_new"] += 1
        source_path = pose_source_path(record["feat_p"], train_paths)
        for clip, texts in sequence_clips(record, source_path).values():
            chosen.append((clip, sorted(texts)))
            counts[f"{clip.kind}s"] += 1
    return chosen, dict(counts)


def write_clip_table(path: Path, clips: list[tuple[BabelClip, list[str]]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow((*CLIP_FIELDS, "texts"))
        for number, (clip, texts) in enumerate(clips):
            name = f"{CLIP_PREFIX}{number:06d}"
            row = (clip.sid, clip.kind, clip.source_path, clip.start, clip.end)
            writer.writerow((name, *row, clip.start_frame, clip.end_frame, "|".join(texts)))


SIDE_SWAP = MappingProxyType({"left": "right", "right": "left"})
SIDE_WORD = re.compile(r"\b(left|right)\b")
INDEX_FIELDS = ("source_path", "start_frame", "end_frame", "new_name")


def swap_sides(text: str) -> str:
    return SIDE_WORD.sub(lambda match: SIDE_SWAP[match.group(0)], text)


def read_clip_table(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def caption_lines(texts: list[str]) -> str:
    return "".join(f"{text}##0.0#0.0\n" for text in texts)


def write_babel_index(out_dir: Path, rows: list[dict[str, str]]) -> list[str]:
    texts_dir = out_dir / "texts"
    texts_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "index.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(INDEX_FIELDS)
        for row in rows:
            name = row["new_name"]
            writer.writerow(
                (row["source_path"], row["start_frame"], row["end_frame"], f"{name}.npy")
            )
            texts = row["texts"].split("|")
            (texts_dir / f"{name}.txt").write_text(caption_lines(texts), encoding="utf-8")
            mirrored = caption_lines([swap_sides(text) for text in texts])
            (texts_dir / f"M{name}.txt").write_text(mirrored, encoding="utf-8")
    return [row["new_name"] for row in rows]


def write_split_lists(out_dir: Path, names: list[str], allowed_file: str) -> None:
    listed = [f"{prefix}{name}" for name in names for prefix in ("", "M")]
    (out_dir / "train.txt").write_text("".join(f"{n}\n" for n in listed), encoding="utf-8")
    (out_dir / allowed_file).write_text("".join(f"{n}\n" for n in names), encoding="utf-8")
    for held_out in ("val.txt", "test.txt"):
        (out_dir / held_out).write_text("", encoding="utf-8")
