"""Load official-split MedMNIST arrays and convert to model-ready tensors."""
from dataclasses import dataclass
import numpy as np
import torch
from src.config import Paths
from src.utils.io import load_json


@dataclass
class Split:
    x_u8: np.ndarray          # [N,28,28] uint8
    y: np.ndarray             # [N] int64

    def x(self):              # float32 in [0,1]
        return normalize(self.x_u8)

    def __len__(self): return len(self.y)


def normalize(x_u8):
    return (np.asarray(x_u8).astype(np.float32) / 255.0)


@dataclass
class Data:
    name: str
    train: Split
    val: Split
    test: Split
    n_classes: int
    labels: list
    meta: dict


def stratified_subsample(split, n, seed):
    rng = np.random.default_rng(seed); idx = []
    for c in np.unique(split.y):
        ci = np.where(split.y == c)[0]; k = max(1, int(round(n * len(ci) / len(split.y))))
        idx.extend(rng.choice(ci, size=min(k, len(ci)), replace=False))
    idx = np.sort(np.array(idx)); return Split(split.x_u8[idx], split.y[idx])


def load_data(dataset, cfg):
    P = Paths(cfg, dataset)
    if not P.raw().exists():
        raise FileNotFoundError(f"{P.raw()} missing - run: python scripts/01_download_data.py --dataset {dataset}")
    d = np.load(P.raw()); meta = load_json(P.meta()) if P.meta().exists() else {}
    sp = {s: Split(d[f"{s}_images"].reshape(-1, 28, 28), d[f"{s}_labels"].reshape(-1).astype(np.int64))
          for s in ("train", "val", "test")}
    if cfg.get("max_train"):
        sp["train"] = stratified_subsample(sp["train"], int(cfg["max_train"]), 0)
    K = int(max(int(sp[s].y.max()) for s in sp) + 1)
    return Data(dataset, sp["train"], sp["val"], sp["test"], meta.get("n_classes", K),
                meta.get("labels", [str(i) for i in range(K)]), meta)


def class_weights(y, K):
    """w_c = N / (K N_c), computed from the TRAIN split only."""
    cnt = np.bincount(y, minlength=K).astype(np.float64)
    return torch.tensor(len(y) / (K * np.maximum(cnt, 1)), dtype=torch.float32)
