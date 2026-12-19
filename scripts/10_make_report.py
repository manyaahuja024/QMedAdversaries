"""Auto-generate reports/results_<dataset>.md from the saved CSVs (numbers are never typed by hand)."""
import numpy as np, pandas as pd
from _common import parse
from src.config import Paths, track_of
from src.utils.io import load_json
from src.analysis.loaders import load_clean, seedfiles

a, cfg = parse("Report"); budgets = cfg["attack"]["l0_budgets"]
QUANTUM = {"q_noent", "q_chain", "q_all", "trainable_vqc", "reupload_vqc", "hybrid_qcnn", "amplitude_vqc"}


def md(df, floatfmt="{:.3f}"):
    if df is None or not len(df): return "_(no data)_\n"
    d = df.copy(); head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    f = lambda v: floatfmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v) else ("" if (isinstance(v, float) and not np.isfinite(v)) else str(v))
    return head + "\n".join("| " + " | ".join(f(v) for v in r) + " |" for r in d.values) + "\n"


def ms(g, col):
    return g.groupby("model")[col].agg(["mean", "std"]).apply(lambda r: f"{r['mean']:.3f} ± {0 if np.isnan(r['std']) else r['std']:.3f}", axis=1)


for ds in a.datasets:
    P = Paths(cfg, ds); S = P.stats(a.seed_list); L = []; models = a.model_list
    meta = load_json(P.meta()) if P.meta().exists() else {}
    L += [f"# QMedAdv results - {ds}\n", f"Profile: `{cfg['profile']}`  |  seeds: {a.seed_list}  |  models: {len(models)}\n"]
    if meta.get("synthetic"): L.append("> **SYNTHETIC SMOKE-TEST DATA - these numbers are meaningless and must not be reported.**\n")
    L += ["## Data\n", f"- source: {meta.get('source')}  | md5 match: {meta.get('md5_match')} | split sizes match official: {meta.get('split_sizes_match')}\n"]
    pr = P.prep() / "preprocessing_report.json"
    if pr.exists():
        r = load_json(pr); L.append(f"- train/val/test class weights (train only): {np.round(r['class_weights_train'], 3).tolist()}; exact duplicate images between splits (train/test): {r['exact_duplicates']['train_test']}\n")
    C = load_clean(P, a.seed_list)
    if len(C):
        T = pd.DataFrame({m: {k: ms(C, k).get(m, "") for k in ["accuracy", "balanced_accuracy", "auroc", "ece"]} for m in models}).T
        T["params"] = [int(C[C.model == m].total_params.iloc[0]) if (C.model == m).any() else "" for m in models]; T.insert(0, "track", [track_of(m, cfg) for m in models])
        L += ["## Clean performance (mean ± SD over seeds)\n", md(T.reset_index().rename(columns={"index": "model"}))]
        gates = [load_json(f) for s_ in a.seed_list for f in sorted(P.clean_seed(s_).glob("clean_gate_*.json"))]
        if gates: L += ["### Clean-accuracy gate (max-min accuracy ≤ %.2f; failures are kept visible)\n" % cfg["clean_gate_max_acc_gap"], md(pd.DataFrame(gates)[["track", "seed", "acc_gap", "balanced_acc_gap", "passed"]])]
    f = S / "metrics_per_seed.csv"
    if f.exists():
        M = pd.read_csv(f); cols = [f"asr_any_k{k}" for k in budgets] + ["asr_any_auc"]
        T = pd.DataFrame({m: {k: ms(M, k).get(m, "") for k in cols} for m in models}).T.reset_index().rename(columns={"index": "model"})
        L += ["## Sparse L0 robustness - ASR (worst case over DE/SimBA/SparseFool; common-correct cohort)\n", md(T)]
        pcols = [c_ for c_ in M.columns if c_.startswith("pgd_asr_eps")]
        if pcols: L += ["## L-inf PGD - ASR (reported separately from L0)\n", md(pd.DataFrame({m: {k: ms(M, k).get(m, "") for k in pcols} for m in models}).T.reset_index().rename(columns={"index": "model"}))]
    f = S / "paired_seed_tests.csv"
    if f.exists():
        Tt = pd.read_csv(f); Tt = Tt[Tt.metric == cfg["stats"]["primary_metric"]][["hypothesis", "A", "B", "n_seeds", "mean_diff", "ci95_lo", "ci95_hi", "cohens_dz", "p_signflip", "p_bh"]]
        L += [f"## Pre-registered paired comparisons on `{cfg['stats']['primary_metric']}` (A − B; positive = A more vulnerable)\n",
              f"With n={len(a.seed_list)} seeds the smallest attainable two-sided exact p is {2/2**len(a.seed_list):.4f}. Interpret effect sizes and intervals first.\n", md(Tt)]
    f = S / "image_level_tests.csv"
    if f.exists(): L += ["### Image-level paired tests (supplementary; conditional on trained models)\n", md(pd.read_csv(f))]
    f = P.transfer(a.seed_list) / "transfer_all_seeds.csv"
    if f.exists():
        T = pd.read_csv(f); T = T[(T.kind == "sparse") & (T.attack == "any") & (T.source != T.target)].copy()
        fam = lambda m: "quantum" if m in QUANTUM else "classical"; T["route"] = T.source.map(fam) + "→" + T.target.map(fam)
        fs = T.groupby(["route"])["T"].agg(["mean", "std", "count"]).reset_index(); fs.to_csv(S / "transfer_family_summary.csv", index=False)
        L += ["## Transferability by family (sparse attacks pooled, off-diagonal)\n", md(fs)]
    f = S / "random_control_summary.csv"
    if f.exists(): L += ["## Random controls (share of attack-broken images also broken by the control)\n", md(pd.read_csv(f).groupby("model")[["ctrl_relocate", "ctrl_sign"]].mean().reset_index())]
    for nm, t in [("spatial_metrics.csv", "Spatial vulnerability"), ("firstorder_vs_attack_success.csv", "First-order k-sparse prediction vs attack success"), ("cka_vs_transfer_corr.csv", "CKA vs transfer correlation")]:
        fs_ = seedfiles(P, a.seed_list, nm)
        if fs_:
            D = pd.concat([pd.read_csv(x) for x in fs_]); L += [f"## {t}\n", md(D.groupby("model").mean(numeric_only=True).reset_index() if "model" in D.columns else D)]
    L += ["## Figures\n", f"See `{P.figs(a.seed_list)}` (PNG + vector PDF).\n"]
    out = P.reports(a.seed_list) / f"results_{ds}.md"; out.write_text("\n".join(L)); print(f"[report] {out}")
