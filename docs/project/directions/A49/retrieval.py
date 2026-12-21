import time

import numpy as np
from library import PARENTS, ROOT, VIEW, heading, read


def frame(front):
    x, z = front
    return np.array([[z, 0, x], [0, 1, 0], [-x, 0, z]])


def local(joints):
    return joints[:, 1:] - joints[:, PARENTS]


def unit(v):
    lengths = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.min(lengths) < 1e-7:
        raise ValueError("Degenerate bone")
    return v / lengths


def descriptor(joints):
    f = frame(heading(joints)[-1])
    pose = (joints[-1] - joints[-1, 0]) @ f
    velocity = ((joints[-1] - joints[-5]) * 5) @ f
    return pose, velocity


class Bank:
    def __init__(self):
        self.rows = read(ROOT / "library.csv")
        self.windows = []
        for r in self.rows:
            k = int(r["cut"])
            data = np.load(VIEW / "new_joints" / (r["clip"] + ".npy"))
            self.windows.append(data[k - 6 : k + 80].astype(np.float64))
        self.walk = np.array([int(r["walk"]) for r in self.rows])
        self.move = np.array([int(r["move"]) for r in self.rows])
        self.quality = np.array([float(r["cost"]) for r in self.rows])
        self.pose, self.velocity = map(np.stack, zip(*(descriptor(x[:6]) for x in self.windows)))

    def retrieve(self, past, walk):
        pose, velocity = descriptor(past)
        movement = np.linalg.norm(np.diff(past[-21:, 0], axis=0)[:, [0, 2]], axis=1).mean() * 20
        mask = (self.walk == int(walk)) & (self.move == int(movement > 0.4))
        if not mask.any():
            raise ValueError("No matching action")
        cost = np.linalg.norm(self.pose - pose, axis=2).mean(1) * 3
        cost += np.linalg.norm(self.velocity - velocity, axis=2).mean(1) * 0.25
        cost += np.linalg.norm(self.velocity[:, 0] - velocity[0], axis=1) * 0.4
        cost += self.quality * 0.65
        return int(np.argmin(np.where(mask, cost, np.inf)))

    def run(self, past, walk, generated=None):
        start = time.perf_counter()
        if past.shape != (32, 22, 3) or not np.isfinite(past).all():
            raise ValueError("Expected 32 finite frames")
        idx = self.retrieve(past, walk)
        future = blend(past, self.windows[idx], generated)
        return future, self.rows[idx], (time.perf_counter() - start) * 1000


def blend(past, source, generated=None):
    f = frame(heading(past)[-1])
    rot = frame(heading(source[5:6])[0]) @ f.T
    donor = (source - source[5, 0]) @ rot + past[-1, 0]
    target = donor[6:].copy()
    phase = np.minimum(np.arange(1, 81) / 10.0, 1.0)
    fade = 1 - phase**3 * (10 + phase * (-15 + 6 * phase))
    v0 = (past[-1, 0] - past[-4, 0]) / 3
    v = np.diff(donor[5:, 0], axis=0)
    v += fade[:, None] * (v0 - v[0])
    target[:, 0] = past[-1, 0] + np.cumsum(v, axis=0)
    target[:, 0, 1] = source[6:, 0, 1] + fade * (past[-1, 0, 1] - source[5, 0, 1])
    bones = local(donor[6:])
    history = local(past[-8:])
    lengths = np.median(np.linalg.norm(history, axis=-1), axis=0)[:, None]
    if generated is not None:
        if generated.shape != (80, 22, 3) or not np.isfinite(generated).all():
            raise ValueError("Expected 80 generated frames")
        orient = np.stack(
            [
                frame(a) @ frame(b).T
                for a, b in zip(heading(generated), heading(donor[6:]), strict=True)
            ]
        )
        arm = local(generated) @ orient
        bones[:, 17:21] = 0.65 * bones[:, 17:21] + 0.35 * arm[:, 17:21]
    dv = (history[-1] - history[-3]) / 2 - (bones[1] - bones[0])
    delta = history[-1] - bones[0] + (history[-1] - history[-3]) / 2
    correction = delta + np.arange(80)[:, None, None] * dv
    bones = unit(bones + fade[:, None, None] * correction) * lengths
    for child, parent in enumerate(PARENTS, 1):
        target[:, child] = target[:, parent] + bones[:, child - 1]
    target[:, :, 1] += floor_lift(target)[:, None]
    return np.concatenate((past, target))


def floor_lift(joints):
    depth = np.maximum(0.0, -joints[:, (7, 8, 10, 11), 1].min(axis=1))
    steps = np.arange(len(depth))
    envelope = np.exp(-0.5 * ((steps[:, None] - steps[None, :]) / 2.5) ** 2)
    return (envelope * depth).max(axis=1)
