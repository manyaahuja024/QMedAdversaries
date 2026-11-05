"""Run the sparse L0 attacks, random controls and PGD for one trained model."""
import json, time
import numpy as np, pandas as pd, torch
from src.attacks.base import QueryModel, build_adv, margins
from src.attacks.de_attack import DEAttack
from src.attacks.simba_attack import SimBAAttack
from src.attacks.sparsefool_attack import SparseFoolAttack
from src.attacks.controls import relocate, random_sign
from src.attacks.pgd import pgd_linf

ATTACK_ID = {"de": 1, "simba": 2, "sparsefool": 3}


def make_attack(name, acfg):
    q = acfg["max_queries"]
    if name == "de": return DEAttack(max_queries=q, **acfg["de"])
    if name == "simba": return SimBAAttack(max_queries=q, **acfg["simba"])
    if name == "sparsefool": return SparseFoolAttack(max_queries=q, **acfg["sparsefool"])
    raise KeyError(name)


@torch.no_grad()
def _control_success(model, x_flat, res, y, reps, rng, device):
    cands = []
    for _ in range(reps):
        cands.append(relocate(x_flat, res["idx"], res["val"], rng))
    for _ in range(reps):
        cands.append(random_sign(x_flat, res["idx"], res["val"], rng))
    lg = model(torch.as_tensor(np.stack(cands).reshape(-1, 28, 28), dtype=torch.float32, device=device))
    bad = (lg.argmax(1) != y).cpu().numpy()
    return float(bad[:reps].mean()), float(bad[reps:].mean())


def run_sparse(model, name, attack_name, x, y, test_idx, in_common, cfg, seed, device, log=print):
    """x: [n,28,28] float tensor (own-correct cohort). Returns DataFrame (one row per image x budget)."""
    acfg = cfg["attack"]; atk = make_attack(attack_name, acfg); qm = QueryModel(model, device); rows = []
    xs = x.to(device); reps = acfg["controls"]["repeats"]; t0 = time.perf_counter()
    for k in acfg["l0_budgets"]:
        for i in range(len(xs)):
            rng = np.random.default_rng([seed, int(test_idx[i]), k, ATTACK_ID[attack_name]])
            with torch.no_grad():
                cm = float(margins(model(xs[i:i + 1]), int(y[i]))[0])
            res = atk.attack(qm, xs[i], int(y[i]), k, rng)
            c1 = c2 = float("nan")
            if res["success"]:
                c1, c2 = _control_success(model, xs[i].reshape(-1).cpu().numpy(), res, int(y[i]), reps,
                                          np.random.default_rng([seed, int(test_idx[i]), k, 99]), device)
            rows.append(dict(model=name, attack=attack_name, k=k, test_index=int(test_idx[i]), label=int(y[i]),
                             in_common=bool(in_common[i]), clean_margin=cm, success=res["success"], queries=res["queries"],
                             runtime_s=res["runtime_s"], l0=res["l0"], linf=res["linf"], l2=res["l2"], mean_abs=res["mean_abs"],
                             final_margin=res["final_margin"], ctrl_relocate=c1, ctrl_sign=c2,
                             idx=json.dumps(res["idx"]), val=json.dumps(res["val"])))
        sub = [r for r in rows if r["k"] == k]
        log(f"      {name:14s} {attack_name:10s} k={k:2d} ASR={np.mean([r['success'] for r in sub]):.3f} "
            f"({time.perf_counter()-t0:.0f}s)")
    return pd.DataFrame(rows)


def run_pgd(model, name, x, y, test_idx, in_common, cfg, device):
    p = cfg["attack"]["pgd"]; xs, ys = x.to(device), torch.as_tensor(y, device=device); rows, advs = [], {}
    for eps in p["eps"]:
        adv, succ, rt = pgd_linf(model, xs, ys, eps, p["iters"], p["random_start"])
        d = (adv - xs).reshape(len(xs), -1)
        advs[f"eps_{eps}"] = adv.detach().cpu().numpy()
        for i in range(len(xs)):
            rows.append(dict(model=name, eps=eps, test_index=int(test_idx[i]), label=int(y[i]), in_common=bool(in_common[i]),
                             success=bool(succ[i]), linf=float(d[i].abs().max()), l2=float(d[i].norm()),
                             mean_abs=float(d[i].abs().mean()), runtime_s=rt / len(xs)))
    return pd.DataFrame(rows), advs
