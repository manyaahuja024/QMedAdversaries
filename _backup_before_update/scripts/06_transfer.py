"""Source->target transferability matrices (sparse and PGD)."""
import numpy as np, pandas as pd, torch
from _common import parse
from src.config import Paths
from src.data.datasets import load_data
from src.analysis.transfer import compute_transfer
from src.models.registry import build_model
from src.utils.io import get_device

a, cfg = parse("Transferability")
dev = get_device(a.device)
for ds in a.datasets:
    D = load_data(ds, cfg); P = Paths(cfg, ds); K = D.n_classes; xt = D.test.x(); outs = []
    for seed in a.seed_list:
        loaded = {}
        for m in a.model_list:
            ck = torch.load(P.exp(seed, m) / "best.pt", map_location="cpu", weights_only=False)
            mod = build_model(m, K, seed, cfg); mod.load_state_dict(ck["state_dict"]); loaded[m] = mod.to(dev).eval()
        df = compute_transfer(P, cfg, xt, seed, a.model_list, loaded, dev); outs.append(df)
        df.to_csv(P.transfer() / f"transfer_seed_{seed}.csv", index=False)
        diag = df[(df.source == df.target) & (df.kind == "sparse")]["T"]
        print(f"[transfer] {ds} seed{seed}: rows={len(df)}  self-transfer sanity mean={diag.mean() if len(diag) else float('nan'):.3f} (must be 1.0)")
    if outs: pd.concat(outs).to_csv(P.transfer() / "transfer_all_seeds.csv", index=False)
