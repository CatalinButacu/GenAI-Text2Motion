from __future__ import annotations

import hashlib
from collections.abc import Callable

import numpy as np

from text2motion.evaluation.metrics import fid

type MotionEmbedder = Callable[[list[np.ndarray]], np.ndarray]


def motion_digest(motions: list[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for motion in motions:
        digest.update(f"{motion.dtype.str}{motion.shape}".encode())
        digest.update(np.ascontiguousarray(motion).tobytes())
    return digest.hexdigest()


############################################################
#       CachedReferenceFid
############################################################
class CachedReferenceFid:
    def __init__(self, embed: MotionEmbedder) -> None:
        self.embed = embed
        self.digest = ""
        self.embeddings = np.empty((0, 0))

    def reference_embeddings(self, reference: list[np.ndarray]) -> np.ndarray:
        digest = motion_digest(reference)
        if digest != self.digest:
            self.embeddings = self.embed(reference)
            self.digest = digest
        return self.embeddings

    def __call__(self, reference: list[np.ndarray], reconstruction: list[np.ndarray]) -> float:
        return fid(self.reference_embeddings(reference), self.embed(reconstruction))
