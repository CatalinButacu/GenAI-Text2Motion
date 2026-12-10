from __future__ import annotations

from pathlib import Path

from text2motion.dataset.sources.amass.reader import amass_capture_key

HUMANACT = "humanact12"
HUMMAN = "humman"
PERFORMER_CODE = 3


def source_keys(source: str) -> tuple[str, str]:
    text = source.replace("\\", "/")
    if HUMANACT in text.lower():
        stem = Path(text).stem
        return f"{HUMANACT}/{stem.lower()}", f"{HUMANACT}/{stem[:PERFORMER_CODE].lower()}"
    key = amass_capture_key(text)
    dataset, subject, _ = key.split("/", 2)
    if not subject:
        raise ValueError(f"{source}: no subject folder, so no person key")
    return key, f"{dataset}/{subject}"


def humman_keys(motion: str) -> tuple[str, str]:
    person, _, take = motion.partition("_")
    if not person or not take:
        raise ValueError(f"{motion}: expected <person>_<action> as a HuMMan motion id")
    return f"{HUMMAN}/{motion}", f"{HUMMAN}/{person}"


def base_clip(name: str) -> str:
    return name.removeprefix("M")
