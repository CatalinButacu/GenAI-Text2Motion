import numpy as np

FEET = (7, 8, 10, 11)


def solve(joints, path):
    feet = joints[31:, FEET]
    y = feet[:, :, 1]
    floor = np.percentile(y.min(axis=1), 5)
    stance = (y[1:] < floor + 0.05) & (np.abs(np.diff(y, axis=0)) * 20 < 0.25)
    local = (feet - joints[31:, 0:1])[:, :, [0, 2]]
    cancel = -np.diff(local, axis=0) * 20
    weights = stance * 6.0 / np.maximum(1, stance.sum(axis=1, keepdims=True))
    previous = (joints[31, 0] - joints[30, 0])[[0, 2]] * 20
    diff = np.eye(len(path)) - np.eye(len(path), k=-1)
    lhs = np.diag(1 + weights.sum(1)) + 1.5 * diff.T @ diff
    rhs = path + (cancel * weights[:, :, None]).sum(1)
    rhs[0] += 1.5 * previous
    return np.linalg.solve(lhs, rhs)


def translate(joints, velocity):
    result = joints.astype(np.float64, copy=True)
    desired = result[31, 0, [0, 2]] + np.cumsum(velocity, axis=0) / 20
    shift = desired - result[32:, 0][:, [0, 2]]
    result[32:, :, 0] += shift[:, 0, None]
    result[32:, :, 2] += shift[:, 1, None]
    return result


def facing(joints):
    across = joints[:, 17] - joints[:, 16]
    heading = across[:, [2, 0]] * np.array([1.0, -1.0])
    length = np.linalg.norm(heading, axis=1, keepdims=True)
    assert np.min(length) > 1e-6
    return heading / length


def alternations(joints):
    relative = (joints[:, 7] - joints[:, 8])[:, [0, 2]]
    offset = (relative * facing(joints)).sum(1)
    signs = np.sign(offset[np.abs(offset) > 0.10])
    return int(np.count_nonzero(np.diff(signs)))


def score(joints):
    tail = joints[48:]
    delta = np.diff(tail[:, 0][:, [0, 2]], axis=0) * 20
    forward = float((delta * facing(tail)[1:]).sum(1).mean())
    speed = float(np.linalg.norm(delta, axis=1).mean())
    jerk = float(np.linalg.norm(np.diff(joints, n=3, axis=0), axis=-1)[29:32].mean() * 100)
    feet = joints[32:, FEET]
    mask = feet[1:, :, 1] < np.percentile(feet[:, :, 1].min(axis=1), 5) + 0.05
    assert mask.any()
    skate = float(np.linalg.norm(np.diff(feet[:, :, [0, 2]], axis=0), axis=2)[mask].mean() * 20)
    steps = alternations(tail)
    return dict(
        forward=forward,
        speed=speed,
        jerk=jerk,
        skate=skate,
        alternations=steps,
        gait=int(forward > 0.5 and steps >= 2 and skate <= 0.25),
    )
