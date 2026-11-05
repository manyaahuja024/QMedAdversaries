"""Dataset preprocessing report: statistics, leakage check, figures, optional processed arrays."""
import hashlib
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from src.config import Paths
from src.data.datasets import load_data, class_weights
from src.data.patches import extract_patches, extract_patches_loop
from src.utils.io import save_json


def run_report(dataset, cfg, save_processed=True):
    D = load_data(dataset, cfg); P = Paths(cfg, dataset); out = P.prep(); K = D.n_classes
    rows, rep = [], dict(dataset=dataset, n_classes=K, labels=D.labels, synthetic=D.meta.get("synthetic", False))
    for name in ("train", "val", "test"):
        s = getattr(D, name); cnt = np.bincount(s.y, minlength=K); x = s.x()
        rows.append(dict(split=name, n=len(s), **{f"n_class{c}": int(cnt[c]) for c in range(K)},
                         **{f"frac_class{c}": float(cnt[c] / len(s)) for c in range(K)},
                         pixel_mean=float(x.mean()), pixel_std=float(x.std()), pixel_min=float(x.min()),
                         pixel_max=float(x.max()), dtype_raw=str(s.x_u8.dtype)))
    pd.DataFrame(rows).to_csv(out / "split_statistics.csv", index=False)
    rep["class_weights_train"] = class_weights(D.train.y, K).tolist()
    rep["imbalance_ratio_train"] = float(np.bincount(D.train.y).max() / max(np.bincount(D.train.y).min(), 1))
    rep["range_ok"] = bool(all(getattr(D, s).x().min() >= 0 and getattr(D, s).x().max() <= 1 for s in ("train", "val", "test")))
    # leakage check: exact duplicate images across splits
    h = lambda a: hashlib.md5(a.tobytes()).hexdigest()
    hs = {s: {h(im) for im in getattr(D, s).x_u8} for s in ("train", "val", "test")}
    rep["exact_duplicates"] = dict(train_val=len(hs["train"] & hs["val"]), train_test=len(hs["train"] & hs["test"]),
                                   val_test=len(hs["val"] & hs["test"]))
    xs = D.test.x()[:8]; pv = extract_patches(torch.tensor(xs)).numpy()
    rep["patch_vectorised_equals_loop"] = bool(np.array_equal(pv, extract_patches_loop(xs)))
    rep["patches_per_image"] = 196; rep["features_after_representation"] = 784
    save_json(rep, out / "preprocessing_report.json")
    if save_processed:
        pdir = P.processed(); pdir.mkdir(parents=True, exist_ok=True)
        for s in ("train", "val", "test"):
            sp = getattr(D, s)
            np.save(pdir / f"{s}_x_float32.npy", sp.x()); np.save(pdir / f"{s}_y.npy", sp.y)
    fig, ax = plt.subplots(K, 8, figsize=(12, 1.6 * K + 0.6), squeeze=False)
    for c in range(K):
        idx = np.where(D.train.y == c)[0][:8]
        for j in range(8):
            ax[c, j].axis("off")
            if j < len(idx): ax[c, j].imshow(D.train.x()[idx[j]], cmap="gray", vmin=0, vmax=1)
        ax[c, 0].set_title(D.labels[c], fontsize=8, loc="left")
    fig.suptitle(f"{dataset}: train samples per class"); fig.tight_layout(); fig.savefig(out / "samples.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(1, K + 1, figsize=(2.6 * (K + 1), 2.8))
    for c in range(K):
        ax[c].imshow(D.train.x()[D.train.y == c].mean(0), cmap="magma"); ax[c].set_title(f"mean: {D.labels[c]}", fontsize=8); ax[c].axis("off")
    ax[K].imshow(D.train.x().std(0), cmap="viridis"); ax[K].set_title("pixel std", fontsize=8); ax[K].axis("off")
    fig.tight_layout(); fig.savefig(out / "class_mean_images.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    for s in ("train", "val", "test"):
        ax[0].hist(getattr(D, s).x().ravel(), bins=50, alpha=.5, label=s, density=True)
    ax[0].set_title("pixel intensity distribution"); ax[0].legend()
    w = 0.25
    for i, s in enumerate(("train", "val", "test")):
        ax[1].bar(np.arange(K) + i * w, np.bincount(getattr(D, s).y, minlength=K) / len(getattr(D, s)), w, label=s)
    ax[1].set_xticks(np.arange(K) + w); ax[1].set_xticklabels(D.labels, fontsize=7); ax[1].set_title("class balance"); ax[1].legend()
    fig.tight_layout(); fig.savefig(out / "intensity_and_class_balance.png", dpi=150); plt.close(fig)
    img = D.test.x()[0]; fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    ax[0].imshow(img, cmap="gray"); ax[0].set_title("28x28 input")
    ax[1].imshow(img, cmap="gray")
    for t in np.arange(-.5, 28, 2): ax[1].axhline(t, c="r", lw=.5); ax[1].axvline(t, c="r", lw=.5)
    ax[1].set_title("2x2 stride-2 patches (196)")
    for a in ax: a.axis("off")
    fig.tight_layout(); fig.savefig(out / "patch_grid.png", dpi=150); plt.close(fig)
    print(f"[ok] preprocessing report -> {out}")
    return rep
