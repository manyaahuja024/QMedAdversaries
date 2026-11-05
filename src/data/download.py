"""Download the exact official MedMNIST v3 (28x28) .npz files from Zenodo, verify, and save.
Also builds a clearly-labelled SYNTHETIC dataset used ONLY for pipeline smoke tests."""
import shutil, time, urllib.request
from pathlib import Path
import numpy as np
from src.config import ROOT, Paths
from src.utils.io import md5_file, save_json

ZENODO_V3 = "https://zenodo.org/records/10519652/files/{n}.npz?download=1"
ZENODO_V2 = "https://zenodo.org/record/6496656/files/{n}.npz?download=1"   # older MedMNIST v2 mirror

DATASETS = {
    "pneumoniamnist": dict(md5="28209eda62fecd6e6a2d98b1501bb15f", n_classes=2, task="binary-class",
                           labels=["normal", "pneumonia"], modality="Chest X-Ray",
                           expected=dict(train=4708, val=524, test=624)),
    "breastmnist": dict(md5="750601b1f35ba3300ea97c75c52ff8f6", n_classes=2, task="binary-class",
                        labels=["malignant", "normal/benign"], modality="Breast Ultrasound",
                        expected=dict(train=546, val=78, test=156)),
    "octmnist": dict(md5="c68d92d5b585d8d81f7112f81e2d0842", n_classes=4, task="multi-class",
                     labels=["CNV", "DME", "drusen", "normal"], modality="Retinal OCT",
                     expected=dict(train=97477, val=10832, test=1000)),
    "synthetic": dict(md5=None, n_classes=2, task="binary-class", labels=["class0", "class1"],
                      modality="SYNTHETIC (smoke-test only - NOT medical data)",
                      expected=dict(train=600, val=100, test=150)),
}


def make_synthetic(path, seed=0):
    rng = np.random.default_rng(seed)
    def gen(n):
        y = rng.integers(0, 2, n); x = np.zeros((n, 28, 28), np.float32)
        yy, xx = np.mgrid[:28, :28]
        for i in range(n):
            cy, cx = rng.uniform(9, 19, 2); s = rng.uniform(3, 6)
            img = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s)))
            if y[i] == 1:
                img = img + 0.45 * (np.sin(xx * 1.3 + rng.uniform(0, 6)) > 0.2) * (0.4 + img)
            x[i] = img + rng.normal(0, 0.05, (28, 28))
        x = (np.clip(x, 0, None) / max(x.max(), 1e-6) * 255).astype(np.uint8)
        return x, y.reshape(-1, 1).astype(np.uint8)
    d = {}
    for sp, n in dict(train=600, val=100, test=150).items():
        d[f"{sp}_images"], d[f"{sp}_labels"] = gen(n)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **d)


def _fetch(url, dest, retries=3):
    for a in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "qmedadv/2.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                total = int(r.headers.get("Content-Length", 0)); got = 0
                while True:
                    b = r.read(1 << 20)
                    if not b: break
                    f.write(b); got += len(b)
                    if total: print(f"\r   {got/1e6:6.1f}/{total/1e6:.1f} MB", end="", flush=True)
            print(); return True
        except Exception as e:  # noqa
            print(f"   attempt {a+1} failed: {e}"); time.sleep(3 * (a + 1))
    return False


def download(dataset, cfg, force=False):
    P = Paths(cfg, dataset); raw = P.raw(); info = DATASETS[dataset]
    raw.parent.mkdir(parents=True, exist_ok=True)
    if dataset == "synthetic":
        if force or not raw.exists(): make_synthetic(raw)
        print("[synthetic] generated smoke-test data (NOT real medical data)")
    elif force or not raw.exists():
        tmp = raw.with_suffix(".part"); ok = False
        for tpl in (ZENODO_V3, ZENODO_V2):
            url = tpl.format(n=dataset); print(f"[download] {url}")
            if _fetch(url, tmp): ok = True; break
        if not ok:
            raise RuntimeError(f"Could not download {dataset}. Download manually from "
                               f"{ZENODO_V3.format(n=dataset)} and place it at {raw}")
        shutil.move(tmp, raw)
    md5 = md5_file(raw)
    match = (info["md5"] is None) or (md5 == info["md5"])
    if not match:
        print(f"[WARN] md5 mismatch for {dataset}: got {md5}, expected {info['md5']} "
              f"(file may be from another MedMNIST release; split sizes are verified below)")
    d = np.load(raw)
    sizes = {sp: int(d[f"{sp}_images"].shape[0]) for sp in ("train", "val", "test")}
    sizes_ok = sizes == info["expected"]
    meta = dict(dataset=dataset, path=str(raw), bytes=raw.stat().st_size, md5=md5, md5_expected=info["md5"],
                md5_match=match, split_sizes=sizes, split_sizes_expected=info["expected"],
                split_sizes_match=sizes_ok, image_shape=list(d["train_images"].shape[1:]),
                dtype=str(d["train_images"].dtype), n_classes=info["n_classes"], task=info["task"],
                labels=info["labels"], modality=info["modality"], source="MedMNIST v3 (Zenodo 10519652)",
                synthetic=(dataset == "synthetic"))
    save_json(meta, P.meta())
    print(f"[ok] {dataset}: sizes={sizes} md5_match={match} sizes_match={sizes_ok} -> {P.meta()}")
    if not sizes_ok and dataset != "synthetic":
        print("[WARN] split sizes differ from the official ones - check the file!")
    return meta
