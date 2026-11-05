"""SparseFool/JSMA-style gradient-guided L0 attack (WHITE-BOX; serves as a strong first-order sparse reference).
At each step the margin is linearised; the k pixels whose move to an endpoint (0 or 1, relative to the ORIGINAL
pixel) gives the largest predicted margin drop are selected (projection onto the k-sparse set). On stagnation the
selection is randomised (Gumbel noise) to escape cycles. One forward+backward = one query."""
import time
import numpy as np
import torch
from src.attacks.base import finish


class SparseFoolAttack:
    name = "sparsefool"

    def __init__(self, max_iters=200, patience=3, noise=1.0, max_queries=2000):
        self.iters, self.patience, self.noise, self.maxq = min(max_iters, max_queries), patience, noise, max_queries

    def attack(self, qm, x, y, k, rng):
        t0 = time.perf_counter(); qm.reset(); xo = x.reshape(-1).clone(); xn = xo.cpu().numpy()
        xa, best, stall = xo.clone(), (np.inf, None, None), 0
        for it in range(self.iters):
            lg, m, g = qm.grad_margin(xa.view(1, 28, 28), y); m = float(m[0]); g = g.reshape(-1)
            if int(lg.argmax(1)) != y:
                S = (xa != xo).nonzero().flatten().cpu().numpy()
                return finish(xn, S, xa.cpu().numpy()[S], True, qm.queries, t0, m)
            if m < best[0]:
                S = (xa != xo).nonzero().flatten().cpu().numpy(); best = (m, S, xa.cpu().numpy()[S]); stall = 0
            else: stall += 1
            up, dn = g * (1 - xo), g * (0 - xo); gain = torch.minimum(up, dn); val = torch.where(up < dn, 1.0, 0.0)
            score = -gain.cpu().numpy()
            if stall >= self.patience:
                score = score + self.noise * (score.std() + 1e-8) * rng.gumbel(size=784)
            S = np.argsort(-score)[:k]
            xa = xo.clone(); xa[torch.as_tensor(S, device=xo.device)] = val[torch.as_tensor(S, device=xo.device)]
        if best[1] is None: best = (np.inf, np.array([0]), xn[:1])
        return finish(xn, best[1], best[2], False, qm.queries, t0, best[0])
