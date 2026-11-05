"""SimBA-inspired sparse attack: score-based +/-step / endpoint value moves and coordinate swaps on a k-sparse support.
Mechanistically different from DE (single-solution stochastic hill-climbing, no population/recombination)."""
import time
import numpy as np
import torch
from src.attacks.base import margins, finish


class SimBAAttack:
    name = "simba"

    def __init__(self, step=0.25, restarts=2, proposals=8, p_swap=0.5, max_queries=2000):
        self.step, self.R, self.m, self.p_swap, self.maxq = step, restarts, proposals, p_swap, max_queries

    def _cands(self, xn, S, V, rng, m, k):
        Ss, Vs = np.repeat(S[None], m, 0), np.repeat(V[None], m, 0)
        for i in range(m):
            j = rng.integers(k)
            if rng.random() < self.p_swap and k < 784:
                c = int(rng.integers(784))
                while c in S: c = int(rng.integers(784))
                Ss[i, j] = c
                Vs[i, j] = rng.choice([0.0, 1.0]) if rng.random() < 0.5 else np.clip(xn[c] + rng.choice([-1, 1]) * self.step, 0, 1)
            else:
                mode = rng.integers(4)
                Vs[i, j] = [np.clip(V[j] + self.step, 0, 1), np.clip(V[j] - self.step, 0, 1), 0.0, 1.0][mode]
        return Ss, Vs.astype(np.float32)

    def _eval(self, qm, xf, y, S, V):
        n = len(S); cand = xf.unsqueeze(0).repeat(n, 1)
        cand.scatter_(1, torch.as_tensor(S, device=xf.device), torch.as_tensor(V, device=xf.device))
        lg = qm.logits(cand.view(n, 28, 28)); return margins(lg, y).cpu().numpy(), (lg.argmax(1) != y).cpu().numpy()

    def attack(self, qm, x, y, k, rng):
        t0 = time.perf_counter(); qm.reset(); xf = x.reshape(-1); xn = xf.cpu().numpy(); best = (np.inf, None, None)
        for r in range(self.R):
            remaining = self.maxq - qm.queries
            if remaining < 1: break
            r_budget = remaining // (self.R - r); q0 = qm.queries
            S = rng.choice(784, k, replace=False); V = rng.integers(0, 2, k).astype(np.float32)
            cur, ok = self._eval(qm, xf, y, S[None], V[None]); cur = cur[0]
            if ok[0]: return finish(xn, S, V, True, q0 + 1, t0, cur)
            while qm.queries - q0 < r_budget:
                m = min(self.m, r_budget - (qm.queries - q0))
                if m < 1: break
                Ss, Vs = self._cands(xn, S, V, rng, m, k); qb = qm.queries
                mm, ok = self._eval(qm, xf, y, Ss, Vs)
                if ok.any():
                    j = int(np.argmax(ok)); return finish(xn, Ss[j], Vs[j], True, qb + j + 1, t0, mm[j])
                j = int(np.argmin(mm))
                if mm[j] < cur: S, V, cur = Ss[j], Vs[j], mm[j]
            if cur < best[0]: best = (cur, S.copy(), V.copy())
        return finish(xn, best[1], best[2], False, min(qm.queries, self.maxq), t0, best[0])
