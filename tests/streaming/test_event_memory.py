import numpy as np
import pytest

from text2motion.generation.memory.events import EventMemory


def test_bounded_stream():
    bank = EventMemory()
    keys = np.eye(8, 512, dtype=np.float32)
    tokens = np.zeros((40, 8), dtype=np.int64)
    for i in range(6000):
        tokens.fill(i % 1024)
        bank.write(i, keys[i % 8], tokens)
    assert bank.payload_bytes == 21568
    assert sorted(bank.ticks) == list(range(5992, 6000))
    assert bank.retrieve(5992, keys[0], 0) is None
    hit = bank.retrieve(6000, keys[7], 0.5)
    assert hit is not None and hit[0] == 5999 and (hit[2] == 5999 % 1024).all()
    hit[2].fill(0)
    assert bank.motion[7, 0, 0] == 5999 % 1024
    assert EventMemory().retrieve(6000, keys[7], 0) is None


def test_eviction_and_abstention():
    bank = EventMemory(2)
    a, b = np.eye(2, 512, dtype=np.float32)
    tokens = np.zeros((40, 8), dtype=np.int64)
    bank.write(1, a, tokens)
    bank.write(2, b, tokens)
    bank.write(3, b, tokens)
    assert bank.retrieve(4, a, 0.5) is None
    assert bank.retrieve(4, b, 0.5, 0.01) is None
    hit = bank.retrieve(4, b, 0.5)
    assert hit is not None and hit[0] == 3
    with pytest.raises(ValueError):
        bank.write(3, b, tokens)
    with pytest.raises(ValueError):
        bank.write(4, b, tokens + 1024)
    with pytest.raises(ValueError):
        bank.write(4, b * 0, tokens)
