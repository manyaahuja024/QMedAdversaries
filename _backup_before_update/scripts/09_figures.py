"""All publication figures (PNG + vector PDF) from the saved result CSV/NPZ files."""
import glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from _common import parse
from src.config import Paths, track_of

a, cfg = parse("Figures"); atks, budgets = cfg["attack"]["attacks"], cfg["attack"]["l0_budgets"]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120})
CM = plt.get_cmap("tab20")


def save(fig, base):
    fig.tight_layout(); fig.savefig(f"{base}.png", dpi=200); fig.savefig(f"{base}.pdf"); plt.close(fig)


def cat(files, **kw):
    dfs = [pd.read_csv(f, **kw) for f in files if f]; return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


for ds in a.datasets:
    P = Paths(cfg, ds); F = P.figs(); S = P.stats(); models = [m for m in a.model_list]; col = {m: CM(i) for i, m in enumerate(models)}
    ls = lambda m: "-" if track_of(m, cfg) == "track_a" else "--"
    # 1. clean performance + calibration
    if (P.clean() / "clean_all_seeds.csv").exists():
        c = pd.read_csv(P.clean() / "clean_all_seeds.csv"); c = c[c.seed.isin(a.seed_list) & c.model.isin(models)]
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.2)); w = 0.27
        for i, met in enumerate(["accuracy", "balanced_accuracy", "auroc"]):
            g = c.groupby("model")[met].agg(["mean", "std"]).reindex(models)
            ax[0].bar(np.arange(len(models)) + i * w, g["mean"], w, yerr=g["std"].fillna(0), label=met, capsize=1.5)
        ax[0].set_xticks(np.arange(len(models)) + w); ax[0].set_xticklabels(models, rotation=60, ha="right"); ax[0].set_ylim(0.5, 1.0); ax[0].legend(); ax[0].set_title("Clean test performance (mean ± SD over seeds)")
        g = c.groupby("model").ece.agg(["mean", "std"]).reindex(models); ax[1].bar(models, g["mean"], yerr=g["std"].fillna(0), color=[col[m] for m in models], capsize=2)
        ax[1].set_title("Expected calibration error"); ax[1].tick_params(axis="x", rotation=60); save(fig, F / "01_clean_performance")
    # 2. ASR vs L0 budget (per attack + worst-case over attacks)
    f = S / "attack_summary_long_common.csv"; mp = S / "metrics_per_seed.csv"
    if f.exists():
        L = pd.read_csv(f); fig, ax = plt.subplots(1, len(atks) + 1, figsize=(4 * (len(atks) + 1), 3.4), sharey=True)
        for j, at in enumerate(atks):
            for m in models:
                g = L[(L.attack == at) & (L.model == m)].groupby(["seed", "k"]).asr.mean().groupby("k").agg(["mean", "std"])
                if len(g): ax[j].errorbar(g.index, g["mean"], yerr=g["std"].fillna(0), color=col[m], ls=ls(m), marker="o", ms=3, lw=1, label=m)
            ax[j].set_title(f"ASR: {at}"); ax[j].set_xlabel("L0 budget k")
        if mp.exists():
            M = pd.read_csv(mp)
            for m in models:
                g = M[M.model == m]; y = [g[f"asr_any_k{k}"].mean() for k in budgets]; e = [g[f"asr_any_k{k}"].std() for k in budgets]
                ax[-1].errorbar(budgets, y, yerr=np.nan_to_num(e), color=col[m], ls=ls(m), marker="o", ms=3, lw=1)
            ax[-1].set_title("ASR: any attack (worst case)"); ax[-1].set_xlabel("L0 budget k")
        ax[0].set_ylabel("attack success rate (common-correct cohort)"); ax[0].legend(fontsize=6, ncol=2); save(fig, F / "02_asr_vs_l0_budget")
    # 3. PGD
    f = S / "pgd_summary_common.csv"
    if f.exists():
        G = pd.read_csv(f); fig, ax = plt.subplots(figsize=(4.5, 3.4))
        for m in models:
            g = G[G.model == m].groupby(["seed", "eps"]).robust_accuracy.mean().groupby("eps").agg(["mean", "std"])
            if len(g): ax.errorbar(g.index, g["mean"], yerr=g["std"].fillna(0), color=col[m], ls=ls(m), marker="o", ms=3, label=m)
        ax.set_xlabel("epsilon (L-inf)"); ax.set_ylabel("robust accuracy (common cohort)"); ax.set_title("L-inf PGD (reported separately from L0)"); ax.legend(fontsize=6); save(fig, F / "03_pgd_robust_accuracy")
    # 4. transfer heatmaps
    f = P.transfer() / "transfer_all_seeds.csv"
    if f.exists():
        T = pd.read_csv(f); views = [("sparse", "any", "all sparse attacks pooled")] + [("pgd", "pgd", f"PGD eps={e}") for e in sorted(T[T.kind == "pgd"].eps.dropna().unique())[-1:]]
        fig, ax = plt.subplots(1, len(views), figsize=(6.2 * len(views), 5.6), squeeze=False)
        for j, (kind, at, title) in enumerate(views):
            sub = T[(T.kind == kind) & (T.attack == at)]
            if kind == "pgd": sub = sub[sub.eps == sorted(sub.eps.unique())[-1]]
            M_ = sub.groupby(["source", "target"])["T"].mean().unstack().reindex(index=models, columns=models)
            im = ax[0, j].imshow(M_.values, vmin=0, vmax=1, cmap="viridis"); ax[0, j].set_xticks(range(len(models))); ax[0, j].set_xticklabels(models, rotation=70, ha="right", fontsize=6)
            ax[0, j].set_yticks(range(len(models))); ax[0, j].set_yticklabels(models, fontsize=6); ax[0, j].set_title(f"Transferability T(i→j): {title}"); ax[0, j].set_xlabel("target j"); ax[0, j].set_ylabel("source i")
            for r in range(len(models)):
                for c_ in range(len(models)):
                    v = M_.values[r, c_]
                    if np.isfinite(v): ax[0, j].text(c_, r, f"{v:.2f}", ha="center", va="center", fontsize=5, color="w" if v < .6 else "k")
            fig.colorbar(im, ax=ax[0, j], fraction=.04)
        save(fig, F / "04_transfer_matrix")
    # 5. spatial
    sm = sorted(glob.glob(str(P.mech() / "seed_*" / "spatial_maps.npz")))
    if sm:
        Z = [np.load(f) for f in sm]; fig, ax = plt.subplots(len(atks), len(models), figsize=(1.5 * len(models), 1.6 * len(atks)), squeeze=False)
        for r, at in enumerate(atks):
            for c_, m in enumerate(models):
                h = np.mean([z[f"{m}|{at}|all"] for z in Z], 0); ax[r, c_].imshow(h, cmap="inferno"); ax[r, c_].set_xticks([]); ax[r, c_].set_yticks([])
                if r == 0: ax[r, c_].set_title(m, fontsize=6)
                if c_ == 0: ax[r, c_].set_ylabel(at, fontsize=7)
        fig.suptitle("Spatial vulnerability P(r,c): fraction of successful attacks modifying each pixel", fontsize=8); save(fig, F / "05_spatial_heatmaps")
        SM = cat(sorted(glob.glob(str(P.mech() / "seed_*" / "spatial_metrics.csv")))); SM = SM[SM.attack == "all"]
        fig, ax = plt.subplots(1, 3, figsize=(11, 3))
        for i, (met, t) in enumerate([("entropy_norm", "spatial entropy / log(784)"), ("top10_concentration", "top-10% pixel concentration"), ("mean_center_dist", "mean distance from centre (px)")]):
            g = SM.groupby("model")[met].agg(["mean", "std"]).reindex(models); ax[i].bar(models, g["mean"], yerr=g["std"].fillna(0), color=[col[m] for m in models], capsize=2); ax[i].set_title(t); ax[i].tick_params(axis="x", rotation=70)
        save(fig, F / "05b_spatial_metrics")
    # 6. sensitivity
    gm = sorted(glob.glob(str(P.mech() / "seed_*" / "mean_abs_gradient_maps.npz")))
    if gm:
        Z = [np.load(f) for f in gm]; fig, ax = plt.subplots(1, len(models), figsize=(1.5 * len(models), 1.9))
        for c_, m in enumerate(models): ax[c_].imshow(np.mean([z[m] for z in Z], 0), cmap="hot"); ax[c_].set_title(m, fontsize=6); ax[c_].axis("off")
        fig.suptitle("Mean |∂margin/∂x| (local input sensitivity)", fontsize=8); save(fig, F / "06_sensitivity_maps")
        SE = cat(sorted(glob.glob(str(P.mech() / "seed_*" / "sensitivity_images.csv"))))
        fig, ax = plt.subplots(1, 3, figsize=(11, 3))
        for i, (met, t) in enumerate([("grad_l2", "‖∇x margin‖₂"), ("grad_l1", "‖∇x margin‖₁"), (f"pred_drop_k{max(budgets)}", f"first-order k={max(budgets)} predicted drop")]):
            g = SE.groupby(["seed", "model"])[met].mean().groupby("model").agg(["mean", "std"]).reindex(models); ax[i].bar(models, g["mean"], yerr=g["std"].fillna(0), color=[col[m] for m in models], capsize=2); ax[i].set_title(t); ax[i].tick_params(axis="x", rotation=70)
        save(fig, F / "06b_sensitivity_norms")
        OV = cat(sorted(glob.glob(str(P.mech() / "seed_*" / "saliency_attack_overlap.csv"))))
        if len(OV):
            fig, ax = plt.subplots(figsize=(5, 3)); g = OV.groupby("model")["mean"].mean().reindex(models); ax.bar(models, g, color=[col[m] for m in models]); ax.axhline(cfg["analysis"]["sensitivity_top_frac"], c="k", ls=":", label="chance")
            ax.set_title("Attack pixels inside top-10% |gradient| pixels"); ax.tick_params(axis="x", rotation=70); ax.legend(); save(fig, F / "06c_saliency_overlap")
    # 7. frequency
    fb = cat(sorted(glob.glob(str(P.mech() / "seed_*" / "freq_band_response.csv"))))
    if len(fb):
        fig, ax = plt.subplots(1, 2, figsize=(11, 3)); w = 0.27
        for i, b in enumerate(["low", "mid", "high"]):
            for j, (met, t) in enumerate([("mean_abs_dmargin", "mean |Δ margin| (fixed-L2 band-limited noise)"), ("flip_rate", "prediction flip rate")]):
                g = fb[fb.band == b].groupby("model")[met].mean().reindex(models); ax[j].bar(np.arange(len(models)) + i * w, g, w, label=b); ax[j].set_title(t)
        for x_ in ax: x_.set_xticks(np.arange(len(models)) + w); x_.set_xticklabels(models, rotation=70, ha="right")
        ax[0].legend(title="band"); save(fig, F / "07_frequency_band_response")
        fs = cat(sorted(glob.glob(str(P.mech() / "seed_*" / "freq_sparse_perturbation_energy.csv"))))
        if len(fs):
            g = fs.groupby("model")[["low", "mid", "high"]].mean().reindex(models); ax_ = g.plot(kind="bar", stacked=True, figsize=(6, 3), colormap="coolwarm_r"); ax_.set_title("DCT band energy of successful sparse perturbations"); plt.tight_layout(); plt.savefig(F / "07b_sparse_perturbation_spectrum.png", dpi=200); plt.close()
        sp_ = cat(sorted(glob.glob(str(P.mech() / "seed_*" / "freq_single_pixel_probe.csv"))))
        if len(sp_):
            fig, ax = plt.subplots(1, 2, figsize=(9, 3))
            for i, (met, t) in enumerate([("hf_fraction", "high-frequency fraction of single-pixel response"), ("total_variation", "total variation of margin along one pixel")]):
                g = sp_.groupby("model")[met].mean().reindex(models); ax[i].bar(models, g, color=[col[m] for m in models]); ax[i].set_title(t); ax[i].tick_params(axis="x", rotation=70)
            save(fig, F / "07c_single_pixel_frequency_probe")
    # 8. CKA
    ck = sorted(glob.glob(str(P.mech() / "seed_*" / "cka_matrix.csv")))
    if ck:
        M_ = np.mean([pd.read_csv(f, index_col=0).reindex(index=models, columns=models).values for f in ck], 0)
        fig, ax = plt.subplots(figsize=(6, 5.2)); im = ax.imshow(M_, vmin=0, vmax=1, cmap="magma"); ax.set_xticks(range(len(models))); ax.set_xticklabels(models, rotation=70, ha="right", fontsize=6); ax.set_yticks(range(len(models))); ax.set_yticklabels(models, fontsize=6)
        for r in range(len(models)):
            for c_ in range(len(models)): ax.text(c_, r, f"{M_[r, c_]:.2f}", ha="center", va="center", fontsize=5, color="w" if M_[r, c_] < .6 else "k")
        fig.colorbar(im, fraction=.04); ax.set_title("Linear CKA (penultimate representations)"); save(fig, F / "08_cka_matrix")
        pr = cat(sorted(glob.glob(str(P.mech() / "seed_*" / "cka_vs_transfer_pairs.csv"))))
        if len(pr):
            fig, ax = plt.subplots(figsize=(4, 3.4)); ax.scatter(pr.cka, pr.transfer_sym, s=10, alpha=.6); ax.set_xlabel("CKA(i,j)"); ax.set_ylabel("symmetric transfer rate"); ax.set_title("Representation similarity vs transferability"); save(fig, F / "08b_cka_vs_transfer")
    # 9. random controls
    f = S / "random_control_summary.csv"
    if f.exists():
        C = pd.read_csv(f); kmax = C.k.max(); C = C[C.k == kmax]; g = C.groupby("model")[["ctrl_relocate", "ctrl_sign"]].mean().reindex(models)
        fig, ax = plt.subplots(figsize=(6, 3)); g.plot(kind="bar", ax=ax); ax.set_ylabel("control success rate\n(images the attack broke)"); ax.set_title(f"Random controls at k={kmax}: location- vs sign-specificity")
        ax.set_ylim(0, 1); save(fig, F / "09_random_controls")
    # 10. cost
    if f.exists() or (S / "attack_summary_long_common.csv").exists():
        L = pd.read_csv(S / "attack_summary_long_common.csv"); fig, ax = plt.subplots(1, 2, figsize=(11, 3))
        for i, (met, t) in enumerate([("mean_queries", "mean queries per attack"), ("mean_runtime_s", "mean runtime per attack (s)")]):
            g = L.groupby(["model", "attack"])[met].mean().unstack().reindex(models); g.plot(kind="bar", ax=ax[i], logy=True); ax[i].set_title(t)
        save(fig, F / "10_attack_cost")
        pc = pd.read_csv(S / "per_class_asr_common.csv"); pc = pc[pc.k == pc.k.max()]
        g = pc.groupby(["model", "label"]).asr.mean().unstack().reindex(models); ax_ = g.plot(kind="bar", figsize=(6, 3)); ax_.set_title(f"Per-class ASR at k={pc.k.max()} (mean over attacks)"); plt.tight_layout(); plt.savefig(F / "11_per_class_asr.png", dpi=200); plt.close()
    # 12. forest plot of paired seed differences
    f = S / "paired_seed_tests.csv"
    if f.exists():
        T = pd.read_csv(f); T = T[T.metric == cfg["stats"]["primary_metric"]]
        if len(T):
            fig, ax = plt.subplots(figsize=(6, 0.35 * len(T) + 1)); y = np.arange(len(T))[::-1]
            ax.errorbar(T.mean_diff, y, xerr=[T.mean_diff - T.ci95_lo, T.ci95_hi - T.mean_diff], fmt="o", capsize=2); ax.axvline(0, c="k", lw=.5)
            ax.set_yticks(y); ax.set_yticklabels([f"{r.A} − {r.B}  ({r.hypothesis.split('_')[0]})" for r in T.itertuples()], fontsize=6); ax.set_xlabel("paired seed difference in ASR-AUC (95% t-interval)"); save(fig, F / "12_paired_differences_forest")
    print(f"[figures] {ds} -> {F}")
