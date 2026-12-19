import json
import numpy as np, pandas as pd, torch
from src.config import all_models
from src.attacks.base import build_adv
from src.utils.io import load_json


def load_sparse(P, seeds, models, attacks, cohort="common"):
    """Concatenate all sparse-attack CSVs. cohort: 'common' (headline) | 'own' (per-model secondary)."""
    dfs = []
    for s in seeds:
        for m in models:
            for a in attacks:
                f = P.attacks(s) / f"sparse_{m}_{a}.csv"
                if f.exists():
                    d = pd.read_csv(f); d["seed"] = s; dfs.append(d)
    if not dfs: return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    return df[df.in_common] if cohort == "common" else df


def load_pgd(P, seeds, models, cohort="common"):
    dfs = []
    for s in seeds:
        for m in models:
            f = P.attacks(s) / f"pgd_{m}.csv"
            if f.exists():
                d = pd.read_csv(f); d["seed"] = s; dfs.append(d)
    if not dfs: return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    return df[df.in_common] if cohort == "common" else df


def adv_images(x_test, rows):
    """Rebuild adversarial images from stored sparse deltas. rows: DataFrame with test_index, idx, val."""
    return np.stack([build_adv(x_test[int(r.test_index)], json.loads(r.idx), json.loads(r.val)) for r in rows.itertuples()]) \
        if len(rows) else np.zeros((0, 28, 28), np.float32)


def cohort_info(P, seed):
    return load_json(P.attacks(seed) / "cohort.json")


def load_clean(P, seeds):
    """Concatenate the per-seed clean-metric tables (each seed lives in its own folder)."""
    dfs = [pd.read_csv(P.clean_seed(s) / "clean_comparison.csv") for s in seeds if (P.clean_seed(s) / "clean_comparison.csv").exists()]
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def seedfiles(P, seeds, fname):
    """Existing per-seed mechanistic files named `fname`, in seed order."""
    return [str(P.mech_seed(s) / fname) for s in seeds if (P.mech_seed(s) / fname).exists()]
