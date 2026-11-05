"""Batched generational Differential Evolution (DE/rand/1/bin) for k-sparse pixel attacks (black-box, score-based)."""
import time
import numpy as np
import torch
from src.attacks.base import margins, dedupe_flat, finish


class DEAttack:
    name = "de"

    def __init__(self, population=32, F=0.8, CR=0.7, restarts=2, max_queries=2000):
        self.P, self.F, self.CR, self.R, self.maxq = population, F, CR, restarts, max_queries

    def _decode(self, genes):                       # genes [P,k,2] in [0,1]: (position, value)
        flat = np.clip(np.floor(genes[..., 0] * 784), 0, 783).astype(np.int64)
        idx = np.stack([dedupe_flat(r) for r in flat]); val = genes[..., 1].astype(np.float32)
        return idx, val

    def _evaluate(self, qm, xf, y, genes):
        idx, val = self._decode(genes); P = len(idx)
        cand = xf.unsqueeze(0).repeat(P, 1)
        cand.scatter_(1, torch.as_tensor(idx, device=xf.device), torch.as_tensor(val, device=xf.device))
        lg = qm.logits(cand.view(P, 28, 28)); m = margins(lg, y).cpu().numpy()
        return idx, val, m, (lg.argmax(1) != y).cpu().numpy()

    def attack(self, qm, x, y, k, rng):
        t0 = time.perf_counter(); qm.reset(); xf = x.reshape(-1); xn = xf.cpu().numpy()
        best = (np.inf, None, None); P = self.P
        for r in range(self.R):
            remaining = self.maxq - qm.queries
            if remaining < P: break
            r_budget = max(remaining // (self.R - r), P); q0 = qm.queries
            pop = rng.random((P, k, 2)); idx, val, fit, ok = self._evaluate(qm, xf, y, pop)
            if ok.any():
                j = int(np.argmax(ok)); return finish(xn, idx[j], val[j], True, q0 + j + 1, t0, fit[j])
            i0 = int(np.argmin(fit))
            if fit[i0] < best[0]: best = (fit[i0], idx[i0], val[i0])
            while qm.queries - q0 + P <= r_budget and qm.queries + P <= self.maxq:
                rr = rng.random((P, P)); np.fill_diagonal(rr, 2.0); abc = np.argsort(rr, 1)[:, :3]
                mut = np.clip(pop[abc[:, 0]] + self.F * (pop[abc[:, 1]] - pop[abc[:, 2]]), 0, 1)
                cross = rng.random(pop.shape) < self.CR
                flat = cross.reshape(P, -1); flat[np.arange(P), rng.integers(0, flat.shape[1], P)] = True
                trial = np.where(flat.reshape(pop.shape), mut, pop)
                qb = qm.queries; idx, val, tf, ok = self._evaluate(qm, xf, y, trial)
                if ok.any():
                    j = int(np.argmax(ok)); return finish(xn, idx[j], val[j], True, qb + j + 1, t0, tf[j])
                better = tf < fit; pop[better] = trial[better]; fit[better] = tf[better]
                i0 = int(np.argmin(tf))
                if tf[i0] < best[0]: best = (tf[i0], idx[i0], val[i0])
        if best[1] is None:      # budget too small to run anything
            best = (np.inf, np.array([0]), np.array([xn[0]], np.float32))
        return finish(xn, best[1], best[2], False, min(qm.queries, self.maxq), t0, best[0])
