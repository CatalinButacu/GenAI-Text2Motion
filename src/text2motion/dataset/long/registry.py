from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

from text2motion.dataset.long.gluers import BlendBridge, HardCut, RestBridge
from text2motion.dataset.long.matching import NearestStart, RandomNext
from text2motion.dataset.long.weights import RealTransitions, SoftSeams, UniformWeighting

GLUERS: Mapping[str, Callable[..., Any]] = MappingProxyType(
    {"cut": HardCut, "blend": BlendBridge, "rest": RestBridge}
)
MATCHERS: Mapping[str, Callable[..., Any]] = MappingProxyType(
    {"random": RandomNext, "nearest": NearestStart}
)
WEIGHTINGS: Mapping[str, Callable[..., Any]] = MappingProxyType(
    {"uniform": UniformWeighting, "soft_seams": SoftSeams, "real_transitions": RealTransitions}
)


def make(family: Mapping[str, Callable[..., Any]], name: str, **options: Any) -> Any:
    if name not in family:
        raise KeyError(f"unknown strategy {name!r}; known: {sorted(family)}")
    return family[name](**options)
