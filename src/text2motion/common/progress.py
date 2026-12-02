from __future__ import annotations

import sys
from collections.abc import Iterable
from typing import TextIO

from tqdm import tqdm

FILE_UPDATE_SECONDS = 60.0


def progress[T](
    items: Iterable[T], desc: str, total: int | None = None, stream: TextIO | None = None
) -> Iterable[T]:
    target = sys.stderr if stream is None else stream

    if target.isatty():
        return tqdm(items, desc=desc, total=total, file=target)

    return tqdm(
        items, desc=desc, total=total, file=target, mininterval=FILE_UPDATE_SECONDS, ascii=True
    )
