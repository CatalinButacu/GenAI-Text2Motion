from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

from text2motion.app.config.loading import merge_sections, read_yaml

BASE_CONFIG = Path("configs/base.yaml")
PARTS_DIR = Path("configs/parts")
MERGED_DIR = Path("runs/configs")
PARTS_FLAG = "--parts"
CONFIG_FLAG = "--config"
PART_SECTIONS = MappingProxyType(
    {
        "data": frozenset({"data", "paths"}),
        "tokenizer": frozenset({"tokenizer", "rvq_baseline"}),
        "generator": frozenset({"generator", "text_encoder"}),
        "train": frozenset({"train"}),
    }
)


def part_role(name: str) -> str:
    pieces = Path(name).parts
    if len(pieces) < 2 or pieces[0] not in PART_SECTIONS:
        raise ValueError(
            f"part {name!r} must be <role>/<name> with a role in {sorted(PART_SECTIONS)}"
        )
    return pieces[0]


def read_part(name: str, parts_dir: Path) -> dict:
    role = part_role(name)
    data = read_yaml(parts_dir / Path(name).with_suffix(".yaml"))
    foreign = sorted(set(data) - PART_SECTIONS[role])
    if foreign:
        raise ValueError(
            f"part {name} may set only {sorted(PART_SECTIONS[role])}, but it sets {foreign}"
        )
    return data


def values_in_base(base: Mapping[str, Any], part: Mapping[str, Any], prefix: str = "") -> list[str]:
    repeated: list[str] = []
    for key, value in part.items():
        if key not in base:
            continue
        if isinstance(value, Mapping) and isinstance(base[key], Mapping):
            repeated += values_in_base(base[key], value, f"{prefix}{key}.")
        elif value == base[key]:
            repeated.append(f"{prefix}{key}")
    return repeated


def merged_config(parts: Sequence[str], base: Path, parts_dir: Path) -> dict:
    roles = [part_role(name) for name in parts]
    repeated = sorted({role for role in roles if roles.count(role) > 1})
    if repeated:
        raise ValueError(f"one part per role; repeated roles: {repeated}")
    base_data = read_yaml(base)
    merged = base_data
    for name in parts:
        part = read_part(name, parts_dir)
        same = values_in_base(base_data, part)
        if same:
            raise ValueError(f"part {name} sets values already in base: {same}")
        merged = merge_sections(merged, part)
    return merged


def write_merged_config(
    parts: Sequence[str],
    base: Path = BASE_CONFIG,
    parts_dir: Path = PARTS_DIR,
    folder: Path = MERGED_DIR,
) -> Path:
    text = yaml.safe_dump(merged_config(parts, base, parts_dir), sort_keys=False)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"parts_{digest}.yaml"
    path.write_text(f"# base {base.as_posix()} parts {' '.join(parts)}\n{text}", encoding="utf-8")
    return path


def split_parts(arguments: Sequence[str]) -> tuple[list[str], tuple[str, ...]]:
    if PARTS_FLAG not in arguments:
        return list(arguments), ()
    start = list(arguments).index(PARTS_FLAG)
    end = next(
        (index for index in range(start + 1, len(arguments)) if arguments[index].startswith("--")),
        len(arguments),
    )
    parts = tuple(arguments[start + 1 : end])
    if not parts:
        raise ValueError(f"{PARTS_FLAG} needs at least one <role>/<name>")
    if any(argument.split("=")[0] == CONFIG_FLAG for argument in arguments):
        raise ValueError(f"pass {CONFIG_FLAG} or {PARTS_FLAG}, not both")
    return [*arguments[:start], *arguments[end:]], parts


def with_parts_config(arguments: Sequence[str]) -> list[str]:
    remaining, parts = split_parts(arguments)
    if not parts:
        return remaining
    return [*remaining, CONFIG_FLAG, write_merged_config(parts).as_posix()]
