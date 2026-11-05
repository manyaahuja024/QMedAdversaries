"""Sparse L0 attacks (DE, SimBA-style, SparseFool-style) + random controls + L-inf PGD on the presampled cohort."""
import time
import numpy as np, pandas as pd, torch
from _common import parse
from src.config import Paths, all_models
from src.data.datasets import load_data
from src.attacks.cohort import stratified_cohort
from src.attacks.runner import run_sparse, run_pgd
from src.models.registry import build_model
from src.training.evaluation import predict_logits
from src.utils.io import save_json, load_json, get_device


def load_trained(P, ds, seed, m, K, cfg, dev):
    ck = torch.load(P.exp(seed, m) / "best.pt", map_location="cpu", weights_only=False)
    model = build_model(m, K, seed, cfg); model.load_state_dict(ck["state_dict"]); return model.to(dev).eval()


a, cfg = parse("Run attacks")
dev = get_device(a.device); models = a.model_list
for ds in a.datasets:
    D = load_data(ds, cfg); P = Paths(cfg, ds); K = D.n_classes; xt, yt = D.test.x(), D.test.y
    for seed in a.seed_list:
        out = P.attacks(seed); t_seed = time.time()
        coh = stratified_cohort(yt, cfg["attack"]["cohort_size"], seed)
        pred = {m: np.load(P.exp(seed, m) / "clean_predictions.npz")["logits"].argmax(1) for m in models}
        correct = {m: set(coh[pred[m][coh] == yt[coh]].tolist()) for m in models}
        common = sorted(set(coh.tolist()).intersection(*correct.values()))
        save_json(dict(cohort_indices=coh.tolist(), cohort_labels=yt[coh].tolist(), common_correct=common,
                       n_cohort=len(coh), n_common=len(common), own_correct={m: len(correct[m]) for m in models}), out / "cohort.json")
        pd.DataFrame([dict(model=m, initial_cohort=len(coh), correct=len(correct[m]), accuracy=len(correct[m]) / len(coh),
                           in_common=len(common)) for m in models]).to_csv(out / "cohort_summary.csv", index=False)
        print(f"[attacks] {ds} seed{seed}: cohort={len(coh)} common-correct={len(common)}")
        if len(common) < 10: print("   [WARN] very small common-correct cohort; consider the per-model cohort as primary")
        for m in models:
            model = load_trained(P, ds, seed, m, K, cfg, dev)
            own = np.array(sorted(correct[m])); in_c = np.array([i in set(common) for i in own])
            if len(own) == 0: continue
            xc = torch.tensor(xt[own]); yc = yt[own]
            # integrity: reloaded checkpoint reproduces saved predictions
            assert (predict_logits(model, xt[own], dev).argmax(1).numpy() == yc).all(), f"{m}: checkpoint mismatch"
            f = out / f"pgd_{m}.csv"
            if a.force or not f.exists():
                df, advs = run_pgd(model, m, xc, yc, own, in_c, cfg, dev); df.to_csv(f, index=False)
                np.savez_compressed(out / f"pgd_adv_{m}.npz", test_index=own, **advs)
                print(f"      {m:14s} PGD ASR by eps: " + ", ".join(f"{e}:{g.success.mean():.2f}" for e, g in df.groupby("eps")))
            for atk in cfg["attack"]["attacks"]:
                f = out / f"sparse_{m}_{atk}.csv"
                if f.exists() and not a.force: continue
                run_sparse(model, m, atk, xc, yc, own, in_c, cfg, seed, dev).to_csv(f, index=False)
        print(f"[attacks] seed{seed} done in {(time.time()-t_seed)/60:.1f} min")
