"""Spatial vulnerability: P(r,c) = successful attacks modifying pixel (r,c) / total successful attacks."""
import json
import numpy as np, pandas as pd

H = np.log(784)
_rr, _cc = np.mgrid[:28, :28]
CENTER_DIST = np.sqrt((_rr - 13.5) ** 2 + (_cc - 13.5) ** 2)


def heatmap(rows, n_classes):
    n = len(rows); hm = np.zeros((28, 28)); cls = np.zeros((n_classes, 28, 28)); ncls = np.zeros(n_classes)
    for r in rows.itertuples():
        for i in json.loads(r.idx):
            hm[i // 28, i % 28] += 1; cls[r.label, i // 28, i % 28] += 1
        ncls[r.label] += 1
    return hm, cls, n, ncls


def spatial_metrics(hm, n):
    if hm.sum() == 0: return dict(n_success=n, entropy=np.nan, entropy_norm=np.nan, top10_concentration=np.nan, mean_center_dist=np.nan)
    p = hm.ravel() / hm.sum(); nz = p > 0; ent = float(-(p[nz] * np.log(p[nz])).sum())
    top = np.sort(p)[::-1][: int(round(0.1 * 784))].sum()
    return dict(n_success=n, entropy=ent, entropy_norm=ent / H, top10_concentration=float(top),
                mean_center_dist=float((p * CENTER_DIST.ravel()).sum()))


def compute_spatial(df, models, attacks, n_classes, seed):
    rows, maps = [], {}
    for m in models:
        for a in attacks + ["all"]:
            sub = df[(df.model == m) & df.success]
            if a != "all": sub = sub[sub.attack == a]
            hm, cls, n, ncls = heatmap(sub, n_classes)
            rows.append(dict(seed=seed, model=m, attack=a, **spatial_metrics(hm, n)))
            maps[f"{m}|{a}|all"] = hm / max(n, 1)
            for c in range(n_classes): maps[f"{m}|{a}|class{c}"] = cls[c] / max(ncls[c], 1)
    base = dict(uniform_entropy_norm=1.0, uniform_mean_center_dist=float(CENTER_DIST.mean()))
    return pd.DataFrame(rows).assign(**base), maps
