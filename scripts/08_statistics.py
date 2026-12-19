"""Aggregate attack outcomes, per-seed metrics, multi-seed statistics, controls, per-class ASR, cost."""
import numpy as np, pandas as pd
from _common import parse
from src.config import Paths
from src.analysis.loaders import load_sparse, load_pgd
from src.analysis import statistics as S

a, cfg = parse("Statistics")
atks, budgets = cfg["attack"]["attacks"], cfg["attack"]["l0_budgets"]
for ds in a.datasets:
    P = Paths(cfg, ds); out = P.stats(a.seed_list); models = a.model_list
    from src.analysis.loaders import load_clean; clean = load_clean(P, a.seed_list)
    for cohort in ("common", "own"):
        sp = load_sparse(P, a.seed_list, models, atks, cohort); pg = load_pgd(P, a.seed_list, models, cohort)
        if sp.empty: print(f"[stats] {ds}: no sparse attack results for cohort={cohort}"); continue
        # ---- long attack summary (ASR, CRA, cost, perturbation size, controls) ----
        g = sp.groupby(["seed", "model", "attack", "k"])
        lg = g.agg(n=("success", "size"), asr=("success", "mean"), mean_queries=("queries", "mean"), mean_runtime_s=("runtime_s", "mean")).reset_index()
        lg["conditional_robust_accuracy"] = 1 - lg.asr
        suc = sp[sp.success].groupby(["seed", "model", "attack", "k"]).agg(mean_l0_success=("l0", "mean"), mean_linf_success=("linf", "mean"),
              mean_l2_success=("l2", "mean"), mean_abs_success=("mean_abs", "mean"), ctrl_relocate_success_rate=("ctrl_relocate", "mean"),
              ctrl_sign_success_rate=("ctrl_sign", "mean")).reset_index()
        lg = lg.merge(suc, on=["seed", "model", "attack", "k"], how="left"); lg.to_csv(out / f"attack_summary_long_{cohort}.csv", index=False)
        pc = sp.groupby(["seed", "model", "attack", "k", "label"]).success.agg(["mean", "size"]).reset_index().rename(columns={"mean": "asr", "size": "n"})
        pc.to_csv(out / f"per_class_asr_{cohort}.csv", index=False)
        if len(pg):
            pg.groupby(["seed", "model", "eps"]).agg(n=("success", "size"), asr=("success", "mean"), mean_linf=("linf", "mean"),
              mean_l2=("l2", "mean")).reset_index().assign(robust_accuracy=lambda d: 1 - d.asr).to_csv(out / f"pgd_summary_{cohort}.csv", index=False)
        if cohort == "own":     # base-cohort post-attack accuracy keeps the ORIGINAL cohort as denominator
            coh = pd.concat([pd.read_csv(P.attacks(s) / "cohort_summary.csv").assign(seed=s) for s in a.seed_list])
            b = sp.groupby(["seed", "model", "test_index"]).success.any().groupby(["seed", "model"]).sum().rename("n_broken").reset_index().merge(coh, on=["seed", "model"])
            b["base_cohort_post_attack_accuracy_anyattack_anyk"] = (b.correct - b.n_broken) / b.initial_cohort
            b.to_csv(out / "base_cohort_post_attack_accuracy_own.csv", index=False); continue
        # ---- headline (common cohort) multi-seed statistics ----
        ps = S.metrics_per_seed(sp, pg, clean, budgets, atks, models); ps.to_csv(out / "metrics_per_seed.csv", index=False)
        S.summarise_over_seeds(ps).to_csv(out / "summary_over_seeds.csv", index=False)
        comps = [tuple(c) for c in cfg["stats"]["comparisons"] if c[0] in models and c[1] in models]
        mets = [cfg["stats"]["primary_metric"]] + [f"asr_any_k{k}" for k in budgets] + [c for c in ps.columns if c.startswith("pgd_asr_eps")] + ["accuracy", "balanced_accuracy", "ece"]
        pt = S.paired_seed_tests(ps, comps, mets, cfg["stats"]["alpha"]); pt.to_csv(out / "paired_seed_tests.csv", index=False)
        bt = S.broken_table(sp, budgets); bt.to_csv(out / "per_image_broken.csv", index=False)
        S.image_level_tests(bt, comps, cfg["stats"]["n_perm"], cfg["stats"]["n_boot"]).to_csv(out / "image_level_tests.csv", index=False)
        ctrl = sp[sp.success].groupby(["model", "attack", "k"]).agg(n_success=("success", "size"), ctrl_relocate=("ctrl_relocate", "mean"), ctrl_sign=("ctrl_sign", "mean")).reset_index()
        ctrl["location_specificity_relocate"] = 1 - ctrl.ctrl_relocate; ctrl["sign_specificity"] = 1 - ctrl.ctrl_sign
        ctrl.to_csv(out / "random_control_summary.csv", index=False)
        print(f"[stats] {ds}: seeds={a.seed_list} models={len(models)} comparisons={len(comps)} -> {out}")
    # ---- self-contained aggregate folder: clean metrics + concatenated mechanistic tables + which seeds were used ----
    from src.analysis.loaders import seedfiles
    from src.utils.io import save_json, load_json
    ca = P.clean_agg(a.seed_list); clean.to_csv(ca / "clean_all_seeds.csv", index=False)
    gates = [load_json(g) for s_ in a.seed_list for g in sorted(P.clean_seed(s_).glob("clean_gate_*.json"))]
    if gates: pd.DataFrame(gates).to_csv(ca / "clean_gates.csv", index=False)
    if len(a.seed_list) > 1:
        for nm in ["spatial_metrics.csv", "sensitivity_images.csv", "saliency_attack_overlap.csv", "firstorder_vs_attack_success.csv",
                   "freq_band_response.csv", "freq_single_pixel_probe.csv", "freq_sparse_perturbation_energy.csv", "cka_vs_transfer_corr.csv"]:
            fs_ = seedfiles(P, a.seed_list, nm)
            if fs_: pd.concat([pd.read_csv(f) for f in fs_], ignore_index=True).to_csv(P.mech_agg(a.seed_list) / nm, index=False)
    save_json(dict(seeds=a.seed_list, profile=cfg["profile"], models=models, dataset=ds), P.scope_root(a.seed_list) / "seeds_included.json")
