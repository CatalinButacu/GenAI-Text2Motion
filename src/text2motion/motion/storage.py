from __future__ import annotations

import hashlib
import logging
import os
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import torch

from text2motion.motion.contracts import EvalProtocol, Split, TextAnnotation

FEATURES_DIR = "new_joint_vecs"
TEXTS_DIR = "texts"
MEAN_FILE = "Mean.npy"
STD_FILE = "Std.npy"
STATS_PROVENANCE_FILE = "stats_provenance.json"
RESUME_VERSION = 2
FAILURE_DUMP_FILE = "failure_dump.pt"

logger = logging.getLogger(__name__)


SPLIT_FILES = MappingProxyType({split: f"{split.value}.txt" for split in Split})
STRICT_SPLIT_FILES = MappingProxyType(
    {
        Split.TRAIN: SPLIT_FILES[Split.TRAIN],
        Split.VALIDATION: "val_strict.txt",
        Split.TEST: "test_strict.txt",
    }
)
PROTOCOL_SPLIT_FILES = MappingProxyType(
    {EvalProtocol.OFFICIAL: SPLIT_FILES, EvalProtocol.STRICT: STRICT_SPLIT_FILES}
)


def split_file_name(
    split: Split | str, protocol: EvalProtocol | str = EvalProtocol.OFFICIAL
) -> str:
    return PROTOCOL_SPLIT_FILES[EvalProtocol(protocol)][Split(split)]


def base_clip_ids(
    root: Path, split: Split | str, protocol: EvalProtocol | str = EvalProtocol.OFFICIAL
) -> list[str]:
    split_path = Path(root) / split_file_name(split, protocol)
    if not split_path.is_file():
        raise FileNotFoundError(
            f"split file not found: {split_path} (copy the official {split} list there)"
        )
    listed = [name.strip() for name in split_path.read_text(encoding="utf-8").splitlines()]
    return list(dict.fromkeys(name.removeprefix("M") for name in listed if name))


def listed_clip_ids(split_path: Path) -> list[str]:
    if not split_path.is_file():
        raise FileNotFoundError(f"{split_path} missing: every listed id is needed")
    return [
        name.strip() for name in split_path.read_text(encoding="utf-8").splitlines() if name.strip()
    ]


def atomic_torch_save(state: Any, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        torch.save(state, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_numpy_save(array: np.ndarray, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.save(handle, array)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture_rng_state() -> dict[str, Any]:
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    return {"torch": torch.get_rng_state(), "cuda": cuda_states}


def non_finite_names(module: torch.nn.Module) -> list[str]:
    names = []
    for name, parameter in module.named_parameters():
        if not torch.isfinite(parameter).all():
            names.append(name)
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            names.append(f"{name}.grad")
    return names


def write_failure_dump(
    path: str | Path | None,
    state: dict[str, Any],
    inputs: dict[str, Any],
    epoch_step: int,
    module: torch.nn.Module,
    error: BaseException,
) -> None:
    if path is None:
        return
    dump = state | {
        "inputs": inputs,
        "epoch_step": epoch_step,
        "non_finite": non_finite_names(module),
        "error": "".join(traceback.format_exception(error)),
    }
    atomic_torch_save(dump, path)
    logger.error(f"wrote a failure dump to {path}; non-finite tensors: {dump['non_finite']}")


@contextmanager
def dump_on_failure(
    path: str | Path | None,
    capture: Callable[[], tuple[dict[str, Any], dict[str, Any], int, torch.nn.Module]],
) -> Iterator[None]:
    try:
        yield
    except Exception as error:
        if path is not None:
            write_failure_dump(path, *capture(), error)
        raise


def restore_rng_state(state: dict[str, Any]) -> None:
    torch.set_rng_state(state["torch"].cpu())
    if not state["cuda"]:
        return
    if not torch.cuda.is_available():
        raise ValueError("the resume file has a CUDA RNG state, but CUDA is not available")
    torch.cuda.set_rng_state_all([cuda_state.cpu() for cuda_state in state["cuda"]])


def is_legacy_resume(state: dict[str, Any], path: Path, kind: str, accept_legacy: bool) -> bool:
    version = state.get("version", 1)
    if version == RESUME_VERSION and state.get("format") == kind:
        return False
    if version == RESUME_VERSION:
        raise ValueError(f"{path} is a {state.get('format')!r} resume file, not {kind!r}")
    if version != 1:
        raise ValueError(f"{path}: resume version {version} is not supported")
    if not accept_legacy:
        raise ValueError(
            f"{path} is an old resume file (version 1) without the RNG and schedule state; "
            "pass --accept_legacy_resume to load it anyway"
        )
    return True


def parse_text_file(path: Path) -> list[TextAnnotation]:
    annotations: list[TextAnnotation] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("#")
        if len(parts) < 4:
            raise ValueError(f"malformed caption line in {path}: {raw_line!r}")
        caption, tokens, start, end = parts[0], parts[1], parts[2], parts[3]
        start_time = float(start)
        end_time = float(end)
        if np.isinf(start_time) or np.isinf(end_time) or start_time < 0 or end_time < 0:
            raise ValueError(
                f"caption times must be finite and not negative in {path}: {raw_line!r}"
            )
        annotations.append(
            TextAnnotation(
                caption=caption,
                tokens=tokens.split(" ") if tokens else [],
                start_time=0.0 if np.isnan(start_time) else start_time,
                end_time=0.0 if np.isnan(end_time) else end_time,
            )
        )
    if not annotations:
        raise ValueError(f"no captions found in {path}")
    return annotations
