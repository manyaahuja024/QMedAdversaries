"""Transferability  T(i->j) = (successful attacks on i that also fool j) / (successful attacks on i).
Computed on the COMMON-correct cohort, so every target classifies the clean image correctly."""
import numpy as np, pandas as pd, torch
from src.analysis.loaders import load_sparse, adv_images


@torch.no_grad()
def _pred(model, x, dev, bs=256):
    out = []
    for i in range(0, len(x), bs):
        out.append(model(torch.as_tensor(x[i:i + bs], dtype=torch.float32, device=dev)).argmax(1).cpu())
    return torch.cat(out).numpy() if out else np.zeros(0, int)


def compute_transfer(P, cfg, xt, seed, models, loaded, dev):
    rows = []; atks = cfg["attack"]["attacks"]
    df = load_sparse(P, [seed], models, atks, "common"); df = df[df.success]
    for src in models:
        for atk, k in [(a, k) for a in atks for k in cfg["attack"]["l0_budgets"]] + [("any", "all")]:
            sub = df[(df.model == src)]
            if atk != "any": sub = sub[(sub.attack == atk) & (sub.k == k)]
            if not len(sub):
                continue
            adv, y = adv_images(xt, sub), sub.label.values
            for tgt in models:
                fooled = _pred(loaded[tgt], adv, dev) != y
                rows.append(dict(seed=seed, kind="sparse", source=src, target=tgt, attack=atk, k=k, eps=np.nan,
                                 n_success=len(sub), n_transfer=int(fooled.sum()), T=float(fooled.mean())))
    # PGD (L-inf) transfer from stored adversarial images
    for src in models:
        f = P.attacks(seed) / f"pgd_{src}.csv"; z = P.attacks(seed) / f"pgd_adv_{src}.npz"
        if not f.exists(): continue
        d = pd.read_csv(f); zz = np.load(z)
        for eps in cfg["attack"]["pgd"]["eps"]:
            sub = d[d.eps == eps].reset_index(drop=True); adv = zz[f"eps_{eps}"]
            keep = (sub.in_common & sub.success).values
            if keep.sum() == 0: continue
            a_, y = adv[keep], sub.label.values[keep]
            for tgt in models:
                fooled = _pred(loaded[tgt], a_, dev) != y
                rows.append(dict(seed=seed, kind="pgd", source=src, target=tgt, attack="pgd", k=np.nan, eps=eps,
                                 n_success=int(keep.sum()), n_transfer=int(fooled.sum()), T=float(fooled.mean())))
    return pd.DataFrame(rows, columns=["seed", "kind", "source", "target", "attack", "k", "eps", "n_success", "n_transfer", "T"])
