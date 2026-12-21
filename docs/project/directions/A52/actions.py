import numpy as np
from scripts.evaluation.recall_probe import forward_velocity

NAMES = ("stand", "walk", "run", "turn", "wave")
PROMPTS = (
    "a person stands completely still",
    "a person walks forward in a straight line",
    "a person runs forward quickly",
    "a person turns around in place",
    "a person waves their right hand repeatedly",
)


def features(joints):
    assert len(joints) == 80 and np.isfinite(joints).all()
    mid = joints[10:70]
    speed = np.linalg.norm(np.diff(mid[:, 0][:, [0, 2]], axis=0), axis=1).mean() * 20
    forward = forward_velocity(mid, 20)
    across = joints[:, 17] - joints[:, 16]
    heading = np.unwrap(np.arctan2(across[:, 2], across[:, 0]))
    angle = abs(np.degrees(heading[-8:].mean() - heading[:8].mean()))
    right = mid[:, 21] - mid[:, 17]
    raised = right[:, 1] > 0
    lateral = (right * across[10:70]).sum(1) / np.linalg.norm(across[10:70], axis=1)
    reversals = 0
    for segment in np.split(lateral, np.flatnonzero(~raised) + 1):
        if len(segment) < 6:
            continue
        side = segment[:-1]
        centered = side - (side.max() + side.min()) / 2
        signs = np.sign(centered[abs(centered) > 0.05])
        reversals = max(reversals, int(np.count_nonzero(np.diff(signs))))
    return dict(
        speed=float(speed),
        forward=float(forward),
        angle=float(angle),
        raised=int(raised.sum()),
        reversals=reversals,
    )


def hits(f):
    return (
        f["speed"] < 0.30,
        0.50 < f["forward"] < 2.0,
        f["forward"] >= 2.0,
        f["angle"] >= 90 and f["speed"] < 0.5,
        f["raised"] >= 10 and f["reversals"] >= 2,
    )
