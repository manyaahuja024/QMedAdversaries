"""Seed-level and image-level statistics.
Seed-level (primary, honest about n=5):  mean, sample SD, 95% t-interval, paired differences, Cohen's d_z,
exact sign-flip test, Benjamini-Hochberg correction. With n seeds the smallest attainable two-sided exact p is
2/2^n (=0.0625 for n=5), so alpha=0.05 can never be reached - effect sizes + intervals are the primary evidence.
Image-level (supplementary): paired permutation / bootstrap over attacked images, pooled over seeds. This quantifies
sampling uncertainty over images GIVEN the trained models; it does not capture training-seed variance."""
import itertools
import numpy as np, pandas as pd
from scipy import stats as st


def t_ci(x, level=0.95):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; n = len(x)
    if n == 0: return np.nan, np.nan, np.nan, np.nan, 0
    m = x.mean(); sd = x.std(ddof=1) if n > 1 else np.nan
    if n < 2: return m, sd, np.nan, np.nan, n
    h = st.t.ppf(0.5 + level / 2, n - 1) * sd / np.sqrt(n); return m, sd, m - h, m + h, n


def cohens_dz(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    if len(d) < 2: return np.nan
    sd = d.std(ddof=1)
    return 0.0 if sd == 0 and d.mean() == 0 else (np.inf * np.sign(d.mean()) if sd == 0 else d.mean() / sd)


def sign_flip_exact(d):
    """Two-sided exact sign-flip (randomisation) test on paired differences d. Returns (p, min_attainable_p)."""
    d = np.asarray(d, float); d = d[~np.isnan(d)]; n = len(d)
    if n == 0: return np.nan, np.nan
    signs = np.array(list(itertools.product([1, -1], repeat=n))); sums = np.abs((signs * d).sum(1)); obs = abs(d.sum())
    return float((sums >= obs - 1e-12).mean()), 2.0 / 2 ** n


def benjamini_hochberg(p):
    p = np.asarray(p, float); out = np.full_like(p, np.nan); ok = ~np.isnan(p)
    if ok.sum() == 0: return out
    pv = p[ok]; n = len(pv); order = np.argsort(pv); adj = pv[order] * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]; res = np.empty(n); res[order] = np.minimum(adj, 1.0); out[ok] = res; return out


# ---------------- per-image "broken" tables ----------------
def broken_table(sparse_df, budgets):
    """Per (seed, model, image): cumulative 'broken by ANY attack at budget <= k' (worst-case over attacks)."""
    g = sparse_df.groupby(["seed", "model", "test_index", "k"]).success.any().unstack("k")
    g = g.reindex(columns=budgets).fillna(False).astype(bool); cum = g.cummax(axis=1); cum.columns = [f"broken_k{k}" for k in budgets]
    cum["auc"] = cum.mean(axis=1); return cum.reset_index()


def metrics_per_seed(sparse_df, pgd_df, clean_df, budgets, attacks, models):
    rows = []; bt = broken_table(sparse_df, budgets) if len(sparse_df) else pd.DataFrame()
    for (seed, m), grp in (bt.groupby(["seed", "model"]) if len(bt) else []):
        r = dict(seed=seed, model=m, n_cohort=len(grp), asr_any_auc=grp.auc.mean())
        for k in budgets: r[f"asr_any_k{k}"] = grp[f"broken_k{k}"].mean()
        fk = grp[[f"broken_k{k}" for k in budgets]].values; first = np.where(fk.any(1), np.array(budgets)[fk.argmax(1)], np.nan)
        r["min_observed_l0_mean"] = np.nanmean(first) if np.isfinite(first).any() else np.nan
        sub = sparse_df[(sparse_df.seed == seed) & (sparse_df.model == m)]
        for a in attacks:
            sa = sub[sub.attack == a]
            if len(sa):
                for k in budgets: r[f"asr_{a}_k{k}"] = sa[sa.k == k].success.mean()
                r[f"asr_{a}_auc"] = sa.groupby("k").success.mean().mean()
                r[f"queries_{a}"] = sa.queries.mean(); r[f"runtime_{a}"] = sa.runtime_s.mean()
        rows.append(r)
    out = pd.DataFrame(rows)
    if len(pgd_df):
        p = pgd_df.groupby(["seed", "model", "eps"]).success.mean().unstack("eps"); p.columns = [f"pgd_asr_eps{e}" for e in p.columns]
        out = out.merge(p.reset_index(), on=["seed", "model"], how="outer")
    if len(clean_df):
        c = clean_df[["seed", "model", "accuracy", "balanced_accuracy", "auroc", "ece", "total_params", "trainable_params",
                      "train_time_s", "inference_s_per_image"]]
        out = out.merge(c, on=["seed", "model"], how="outer")
    return out


def summarise_over_seeds(per_seed):
    rows = []
    for m, g in per_seed.groupby("model"):
        for col in g.columns:
            if col in ("seed", "model") or not np.issubdtype(g[col].dtype, np.number): continue
            mean, sd, lo, hi, n = t_ci(g[col].values); rows.append(dict(model=m, metric=col, mean=mean, sd=sd, ci95_lo=lo, ci95_hi=hi, n_seeds=n))
    return pd.DataFrame(rows)


def paired_seed_tests(per_seed, comparisons, metrics, alpha=0.05):
    rows = []
    for A, B, tag in comparisons:
        for met in metrics:
            if met not in per_seed.columns: continue
            a = per_seed[per_seed.model == A].set_index("seed")[met]; b = per_seed[per_seed.model == B].set_index("seed")[met]
            j = a.index.intersection(b.index); d = (a.loc[j] - b.loc[j]).values
            if len(d) == 0: continue
            mean, sd, lo, hi, n = t_ci(d); p, pmin = sign_flip_exact(d)
            rows.append(dict(hypothesis=tag, A=A, B=B, metric=met, n_seeds=n, mean_A=a.loc[j].mean(), mean_B=b.loc[j].mean(),
                             mean_diff=mean, sd_diff=sd, ci95_lo=lo, ci95_hi=hi, cohens_dz=cohens_dz(d), p_signflip=p, p_min_attainable=pmin))
    df = pd.DataFrame(rows)
    if len(df):
        df["p_bh"] = np.nan
        for met, idx in df.groupby("metric").groups.items(): df.loc[idx, "p_bh"] = benjamini_hochberg(df.loc[idx, "p_signflip"].values)
        df["significant_bh"] = df.p_bh < alpha
        df["resolution_note"] = np.where(df.p_min_attainable >= alpha, "n too small to reach alpha; use effect size + CI", "")
    return df


def image_level_tests(bt, comparisons, n_perm, n_boot, seed=0):
    rng = np.random.default_rng(seed); rows = []
    for A, B, tag in comparisons:
        a = bt[bt.model == A].set_index(["seed", "test_index"]).auc; b = bt[bt.model == B].set_index(["seed", "test_index"]).auc
        j = a.index.intersection(b.index)
        if len(j) == 0: continue
        d = (a.loc[j] - b.loc[j]); dv = d.values; obs = dv.mean()
        signs = rng.choice([-1.0, 1.0], size=(n_perm, len(dv))); null = (signs * dv).mean(1)
        p = (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (n_perm + 1)
        seeds = d.index.get_level_values(0).values; groups = [dv[seeds == s] for s in np.unique(seeds)]
        boots = [np.mean([rng.choice(g, len(g)).mean() for g in groups]) for _ in range(n_boot)]
        rows.append(dict(hypothesis=tag, A=A, B=B, n_images=len(dv), mean_diff_auc=obs, ci95_lo=np.percentile(boots, 2.5),
                         ci95_hi=np.percentile(boots, 97.5), p_perm=p))
    df = pd.DataFrame(rows)
    if len(df): df["p_bh"] = benjamini_hochberg(df.p_perm.values)
    return df
