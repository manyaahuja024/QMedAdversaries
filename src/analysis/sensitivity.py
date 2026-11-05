"""Local first-order sensitivity (NOT global robustness guarantees).
For margin m(x)=z_y - max_{c!=y} z_c:  g = dm/dx.  First-order predicted margin drop from setting pixel j to its
best endpoint = max(0, -min(g_j (1-x_j), g_j (0-x_j))); summing the top-k gives the k-sparse first-order vulnerability."""
import json
import numpy as np, pandas as pd, torch
from src.attacks.base import margins


def input_gradients(model, x, y, dev, bs=64):
    model.eval(); G, M = [], []
    for i in range(0, len(x), bs):
        xb = torch.as_tensor(x[i:i + bs], dtype=torch.float32, device=dev).requires_grad_(True)
        yb = y[i:i + bs]; lg = model(xb)
        m = torch.stack([margins(lg[j:j + 1], int(yb[j]))[0] for j in range(len(yb))])
        g, = torch.autograd.grad(m.sum(), xb); G.append(g.detach().cpu()); M.append(m.detach().cpu())
    return torch.cat(G).numpy(), torch.cat(M).numpy()


def sensitivity_table(model, name, x, y, idx, budgets, dev, seed):
    g, m = input_gradients(model, x, y, dev); gf = g.reshape(len(x), -1); xf = x.reshape(len(x), -1)
    up, dn = gf * (1 - xf), gf * (0 - xf); drop = np.maximum(0, -np.minimum(up, dn)); srt = -np.sort(-drop, 1)
    rows = []
    for i in range(len(x)):
        r = dict(seed=seed, model=name, test_index=int(idx[i]), label=int(y[i]), margin=float(m[i]),
                 grad_l1=float(np.abs(gf[i]).sum()), grad_l2=float(np.linalg.norm(gf[i])), grad_linf=float(np.abs(gf[i]).max()),
                 top10pct_mass=float(np.sort(np.abs(gf[i]))[::-1][:78].sum() / max(np.abs(gf[i]).sum(), 1e-12)))
        for k in budgets: r[f"pred_drop_k{k}"] = float(srt[i, :k].sum()); r[f"pred_flip_k{k}"] = bool(srt[i, :k].sum() > m[i])
        rows.append(r)
    return pd.DataFrame(rows), np.abs(g).mean(0), g


def saliency_overlap(sparse_df, grads_by_img, top_frac=0.10):
    """Fraction of attacked pixels that fall inside the top-`top_frac` |gradient| pixels of that image (chance = top_frac)."""
    rows = []
    for r in sparse_df[sparse_df.success].itertuples():
        g = grads_by_img.get(int(r.test_index))
        if g is None: continue
        thr = np.sort(np.abs(g).ravel())[::-1][int(top_frac * 784) - 1]; idx = json.loads(r.idx)
        if idx: rows.append(dict(model=r.model, attack=r.attack, k=r.k, test_index=r.test_index,
                                 overlap=float(np.mean([abs(g.ravel()[i]) >= thr for i in idx]))))
    return pd.DataFrame(rows)
