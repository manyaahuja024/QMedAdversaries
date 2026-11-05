"""Random controls for sparse attacks.
 control 1 (relocate): same signed perturbation multiset moved to random FEASIBLE pixels (x_j + d stays in [0,1]).
 control 2 (sign)    : same coordinates, same |d|, random feasible sign.
They separate location-specific adversarial effects from the mere effect of changing k pixels."""
import numpy as np


def relocate(x_flat, idx, val, rng):
    d = np.asarray(val, np.float32) - x_flat[np.asarray(idx)]; xa = x_flat.copy(); free = list(rng.permutation(784))
    taken = set()
    for dd in d:
        for c in free:
            if c in taken: continue
            if 0.0 <= x_flat[c] + dd <= 1.0:
                xa[c] = x_flat[c] + dd; taken.add(c); break
        else:
            c = next(c for c in free if c not in taken); taken.add(c); xa[c] = np.clip(x_flat[c] + dd, 0, 1)
    return xa


def random_sign(x_flat, idx, val, rng):
    idx = np.asarray(idx); mag = np.abs(np.asarray(val, np.float32) - x_flat[idx]); xa = x_flat.copy()
    for c, m in zip(idx, mag):
        s = rng.choice([-1.0, 1.0])
        if not (0 <= x_flat[c] + s * m <= 1): s = -s
        xa[c] = np.clip(x_flat[c] + s * m, 0, 1)
    return xa
