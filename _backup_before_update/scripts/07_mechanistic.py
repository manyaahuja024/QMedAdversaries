"""Spatial vulnerability, input sensitivity, frequency analysis, CKA, explainability."""
import json
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from _common import parse
from src.config import Paths
from src.data.datasets import load_data
from src.analysis.loaders import load_sparse, cohort_info, adv_images
from src.analysis.spatial import compute_spatial
from src.analysis.sensitivity import sensitivity_table, saliency_overlap
from src.analysis import frequency as FQ
from src.analysis.cka import linear_cka, penultimate_features
from src.analysis.explain import saliency, gradcam
from src.models.registry import build_model
from src.utils.io import get_device

a, cfg = parse("Mechanistic analyses"); dev = get_device(a.device); A = cfg["analysis"]; atks = cfg["attack"]["attacks"]
budgets = cfg["attack"]["l0_budgets"]
for ds in a.datasets:
    D = load_data(ds, cfg); P = Paths(cfg, ds); K = D.n_classes; xt, yt = D.test.x(), D.test.y
    for seed in a.seed_list:
        out = P.mech() / f"seed_{seed}"; out.mkdir(parents=True, exist_ok=True)
        coh = cohort_info(P, seed); common = np.array(coh["common_correct"], dtype=int)
        if len(common) == 0: print(f"[mech] {ds} seed{seed}: empty common cohort - skipped"); continue
        sp_all = load_sparse(P, [seed], a.model_list, atks, "common")
        loaded = {}
        for m in a.model_list:
            ck = torch.load(P.exp(seed, m) / "best.pt", map_location="cpu", weights_only=False)
            mod = build_model(m, K, seed, cfg); mod.load_state_dict(ck["state_dict"]); loaded[m] = mod.to(dev).eval()
        xc, yc = xt[common], yt[common]
        # ---------- spatial ----------
        sp_df, maps = compute_spatial(sp_all, a.model_list, atks, K, seed)
        sp_df.to_csv(out / "spatial_metrics.csv", index=False); np.savez_compressed(out / "spatial_maps.npz", **maps)
        # ---------- sensitivity ----------
        sens, mean_maps, grads, ov = [], {}, {}, []
        for m in a.model_list:
            t, mm, g = sensitivity_table(loaded[m], m, xc, yc, common, budgets, dev, seed)
            sens.append(t); mean_maps[m] = mm; gd = {int(i): g[j] for j, i in enumerate(common)}
            o = saliency_overlap(sp_all[sp_all.model == m], gd, A["sensitivity_top_frac"]); o["seed"] = seed; ov.append(o)
        sens = pd.concat(sens); sens.to_csv(out / "sensitivity_images.csv", index=False)
        np.savez_compressed(out / "mean_abs_gradient_maps.npz", **mean_maps)
        ovdf = pd.concat(ov) if ov else pd.DataFrame()
        if len(ovdf):
            ovdf.groupby(["seed", "model", "attack", "k"]).overlap.agg(["mean", "count"]).reset_index().assign(chance=A["sensitivity_top_frac"]).to_csv(out / "saliency_attack_overlap.csv", index=False)
        # does the first-order k-sparse prediction rank real attack success?  (Spearman of pred_drop/margin vs any-attack success@k)
        rows = []
        for m in a.model_list:
            for k in budgets:
                s = sp_all[(sp_all.model == m) & (sp_all.k <= k)].groupby("test_index").success.any()
                t = sens[sens.model == m].set_index("test_index"); j = t.index.intersection(s.index)
                if len(j) > 3 and s.loc[j].nunique() > 1:
                    r, p = spearmanr(t.loc[j, f"pred_drop_k{k}"] / t.loc[j, "margin"].clip(lower=1e-6), s.loc[j].astype(float))
                else: r = p = np.nan
                rows.append(dict(seed=seed, model=m, k=k, spearman_r=r, p=p, n=len(j)))
        pd.DataFrame(rows).to_csv(out / "firstorder_vs_attack_success.csv", index=False)
        # ---------- frequency ----------
        sp_spec = FQ.sparse_perturbation_spectra(sp_all, xt, A["freq"]["bands"])
        if len(sp_spec): sp_spec.groupby(["model", "attack", "k"]).mean().reset_index().assign(seed=seed).to_csv(out / "freq_sparse_perturbation_energy.csv", index=False)
        fr, spp = [], []
        for m in a.model_list:
            r = FQ.band_response(loaded[m], xc, yc, A["freq"]["bands"], A["freq"]["rho"], A["freq"]["directions"], dev, seed); r.insert(0, "model", m); r.insert(0, "seed", seed); fr.append(r)
            pr = FQ.single_pixel_probe(loaded[m], xc, yc, A["single_pixel_probe"]["images"], A["single_pixel_probe"]["pixels"], A["single_pixel_probe"]["steps"], dev, seed)
            spp.append(dict(seed=seed, model=m, **pr))
        pd.concat(fr).to_csv(out / "freq_band_response.csv", index=False); pd.DataFrame(spp).to_csv(out / "freq_single_pixel_probe.csv", index=False)
        # ---------- CKA ----------
        n = min(A["cka_samples"], len(xt)); feats = {m: penultimate_features(loaded[m], xt[:n], dev) for m in a.model_list}
        M = np.array([[linear_cka(feats[i], feats[j]) for j in a.model_list] for i in a.model_list])
        pd.DataFrame(M, index=a.model_list, columns=a.model_list).to_csv(out / "cka_matrix.csv")
        tf = P.transfer() / f"transfer_seed_{seed}.csv"
        if tf.exists():
            T = pd.read_csv(tf); T = T[(T.kind == "sparse") & (T.attack == "any")]; pr = []
            for i, mi in enumerate(a.model_list):
                for j, mj in enumerate(a.model_list):
                    if i < j:
                        t1 = T[(T.source == mi) & (T.target == mj)]["T"].mean(); t2 = T[(T.source == mj) & (T.target == mi)]["T"].mean()
                        pr.append(dict(seed=seed, a=mi, b=mj, cka=M[i, j], transfer_sym=pd.Series([t1, t2]).mean()))
            pr = pd.DataFrame(pr); pr.to_csv(out / "cka_vs_transfer_pairs.csv", index=False)
            if pr.transfer_sym.notna().sum() > 3:
                r, p = spearmanr(pr.cka, pr.transfer_sym, nan_policy="omit")
                pd.DataFrame([dict(seed=seed, spearman_r=r, p=p, n_pairs=int(pr.transfer_sym.notna().sum()))]).to_csv(out / "cka_vs_transfer_corr.csv", index=False)
        # ---------- explainability figure (first listed seed only) ----------
        if seed == a.seed_list[0]:
            ex = []
            for c in range(K):
                ci = [i for i in common if yt[i] == c][: max(1, A["explain_examples"] // K)]; ex += ci
            kk = max(budgets)
            for ti in ex[: A["explain_examples"]]:
                fig, ax = plt.subplots(len(a.model_list), 3, figsize=(7, 1.9 * len(a.model_list)), squeeze=False)
                for r_, m in enumerate(a.model_list):
                    s = sp_all[(sp_all.model == m) & (sp_all.test_index == ti) & sp_all.success]
                    adv_idx = json.loads(s.sort_values("k").iloc[0].idx) if len(s) else []
                    ax[r_, 0].imshow(xt[ti], cmap="gray"); ax[r_, 0].set_ylabel(m, fontsize=7)
                    for i in adv_idx: ax[r_, 0].plot(i % 28, i // 28, "r+", ms=6)
                    sal = saliency(loaded[m], xt[ti], yt[ti], dev); ax[r_, 1].imshow(sal, cmap="hot")
                    if hasattr(loaded[m], "gradcam_layer"): ax[r_, 2].imshow(xt[ti], cmap="gray"); ax[r_, 2].imshow(gradcam(loaded[m], xt[ti], yt[ti], dev), cmap="jet", alpha=.5)
                    else: ax[r_, 2].text(.5, .5, "n/a", ha="center", transform=ax[r_, 2].transAxes, fontsize=7)
                    for c_ in range(3): ax[r_, c_].set_xticks([]); ax[r_, c_].set_yticks([])
                for c_, t in enumerate(["image + successful attack pixels (red +)", "input-gradient saliency", "Grad-CAM"]): ax[0, c_].set_title(t, fontsize=7)
                fig.tight_layout(); fig.savefig(P.figs() / f"explain_test{int(ti)}_seed{seed}.png", dpi=130); plt.close(fig)
        print(f"[mech] {ds} seed{seed} done -> {out}")
