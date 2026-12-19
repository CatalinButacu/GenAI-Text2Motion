import numpy as np
from numpy.typing import NDArray


def unit_key(key: NDArray[np.float32]) -> NDArray[np.float32]:
    if key.shape != (512,) or key.dtype != np.float32:
        raise ValueError("Expected 512 float32 features")
    norm = float(np.linalg.norm(key))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid key norm")
    return key / norm


############################################################
#       EventMemory
############################################################
class EventMemory:
    def __init__(self, capacity: int = 8) -> None:
        if capacity <= 0:
            raise ValueError("Expected positive capacity")
        self.keys = np.zeros((capacity, 512), dtype=np.float32)
        self.motion = np.zeros((capacity, 40, 8), dtype=np.uint16)
        self.ticks = np.full(capacity, -1, dtype=np.int64)
        self.cursor = 0

    @property
    def payload_bytes(self) -> int:
        return self.keys.nbytes + self.motion.nbytes + self.ticks.nbytes

    def write(self, tick: int, key: NDArray[np.float32], tokens: NDArray[np.integer]) -> None:
        if not isinstance(tick, int) or tick <= int(self.ticks.max()) or tick >= 2**63:
            raise ValueError("Expected increasing nonnegative event end ticks")
        if (
            tokens.shape != (40, 8)
            or tokens.dtype.kind not in "iu"
            or tokens.min() < 0
            or tokens.max() >= 1024
        ):
            raise ValueError("Invalid RVQ motion")
        self.keys[self.cursor] = unit_key(key)
        self.motion[self.cursor] = tokens
        self.ticks[self.cursor] = tick
        self.cursor = (self.cursor + 1) % len(self.ticks)

    def retrieve(
        self, now: int, query: NDArray[np.float32], minimum: float, margin: float = 0.0
    ) -> tuple[int, float, NDArray[np.uint16]] | None:
        if not -1 <= minimum <= 1 or not 0 <= margin <= 2:
            raise ValueError("Invalid retrieval thresholds")
        scores = np.clip(self.keys @ unit_key(query), -1, 1)
        eligible = np.flatnonzero((self.ticks >= 0) & (self.ticks < now))
        if not eligible.size:
            return None
        ranked = eligible[np.lexsort((self.ticks[eligible], scores[eligible]))]
        best = ranked[-1]
        score = float(scores[best])
        if score < minimum or (len(ranked) > 1 and score - float(scores[ranked[-2]]) < margin):
            return None
        return int(self.ticks[best]), score, self.motion[best].copy()
