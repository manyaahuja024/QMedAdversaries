import time
import torch
import torch.nn.functional as F


def pgd_linf(model, x, y, eps, iters=20, random_start=True, seed=0):
    """Batched L-inf PGD. x:[n,28,28], y:[n]; step = eps/4; stays in [0,1]. Returns x_adv, success mask, runtime."""
    t0 = time.perf_counter(); model.eval(); g = torch.Generator(device="cpu").manual_seed(seed); alpha = eps / 4
    xa = x.clone()
    if random_start:
        xa = (x + (torch.rand(x.shape, generator=g) * 2 - 1).to(x.device) * eps).clamp(0, 1)
    for _ in range(iters):
        xa.requires_grad_(True); loss = F.cross_entropy(model(xa), y)
        gr, = torch.autograd.grad(loss, xa)
        xa = xa.detach() + alpha * gr.sign()
        xa = torch.min(torch.max(xa, x - eps), x + eps).clamp(0, 1).detach()
    with torch.no_grad():
        succ = model(xa).argmax(1) != y
    return xa, succ, time.perf_counter() - t0
