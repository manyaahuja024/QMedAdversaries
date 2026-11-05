"""Query-counting model wrapper and shared attack helpers. All attacks work in ORIGINAL 28x28 pixel space."""
import numpy as np
import torch


class QueryModel:
    def __init__(self, model, device):
        self.model, self.device, self.queries = model.eval(), device, 0

    def reset(self): self.queries = 0

    @torch.no_grad()
    def logits(self, x):                       # x: [n,28,28]; every row counts as one query
        self.queries += x.shape[0]
        return self.model(x)

    def grad_margin(self, x, y):               # white-box: one forward+backward counts as one query
        self.queries += 1
        x = x.clone().requires_grad_(True); lg = self.model(x)
        m = margins(lg, y); m.sum().backward()
        return lg.detach(), m.detach(), x.grad.detach()


def margins(logits, y):
    """z_y - max_{c != y} z_c   (< 0  <=>  misclassified, for K>=2)."""
    zy = logits[:, y]; other = logits.clone(); other[:, y] = -float("inf")
    return zy - other.max(1).values


def dedupe_flat(flat, size=784):
    """Deterministic duplicate repair: advance (mod size) to the next free coordinate."""
    used, out = set(), []
    for f in flat:
        f = int(f) % size
        while f in used: f = (f + 1) % size
        used.add(f); out.append(f)
    return out


def finish(x_flat, idx, val, success, queries, t0, margin_final, extra=None):
    import time
    idx = np.asarray(idx, dtype=np.int64); val = np.asarray(val, dtype=np.float32)
    delta = val - x_flat[idx]; nz = np.abs(delta) > 1e-6
    r = dict(success=bool(success), queries=int(queries), runtime_s=time.perf_counter() - t0, final_margin=float(margin_final),
             idx=idx[nz].tolist(), val=val[nz].round(6).tolist(),
             l0=int(nz.sum()), linf=float(np.abs(delta).max()) if len(delta) else 0.0,
             l2=float(np.sqrt((delta ** 2).sum())), mean_abs=float(np.abs(delta[nz]).mean()) if nz.any() else 0.0)
    if extra: r.update(extra)
    return r


def build_adv(x_img, idx, val):
    """x_img [28,28] numpy; returns adversarial image with pixels `idx` set to `val` (clipped to [0,1])."""
    a = x_img.reshape(-1).copy(); a[np.asarray(idx, dtype=np.int64)] = np.clip(val, 0, 1); return a.reshape(28, 28)
