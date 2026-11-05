import numpy as np


def stratified_cohort(y, size, seed):
    """Presample `size` test indices, stratified by class (deterministic given seed)."""
    rng = np.random.default_rng([seed, 7919]); size = min(size, len(y)); out = []
    classes = np.unique(y)
    for i, c in enumerate(classes):
        ci = np.where(y == c)[0]
        k = int(round(size * len(ci) / len(y))) if i < len(classes) - 1 else size - len(out)
        out.extend(rng.choice(ci, size=min(max(k, 1), len(ci)), replace=False).tolist())
    return np.sort(np.array(out[:size] if len(out) > size else out))
