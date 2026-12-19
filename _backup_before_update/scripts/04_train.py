"""Train every model for every (dataset, seed); save checkpoints, histories, clean metrics, predictions."""
import json, time
import numpy as np, pandas as pd, torch
from _common import parse
from src.config import Paths, track_of, all_models
from src.data.datasets import load_data, class_weights
from src.models.registry import build_model, count_params
from src.training.trainer import train_model
from src.training.evaluation import predict_logits, compute_metrics, inference_time_per_image
from src.utils.io import save_json, set_seed, get_device, env_info

a, cfg = parse("Train all models")
dev = get_device(a.device)
for ds in a.datasets:
    D = load_data(ds, cfg); P = Paths(cfg, ds); K = D.n_classes; cw = class_weights(D.train.y, K)
    save_json(env_info(), P.clean() / "environment.json"); save_json(cfg, P.clean() / "config_used.json")
    for seed in a.seed_list:
        rows = []
        for m in a.model_list:
            d = P.exp(seed, m)
            if (d / "clean_metrics.json").exists() and not a.force:
                print(f"[skip] {ds} seed{seed} {m}"); continue
            print(f"[train] {ds} seed{seed} {m} on {dev}")
            set_seed(seed); model = build_model(m, K, seed, cfg)
            info, best, last = train_model(model, D, cfg["train"][track_of(m, cfg)], cw, dev, seed)
            torch.save(dict(state_dict=best, model=m, seed=seed, K=K, dataset=ds, best_epoch=info["best_epoch"]), d / "best.pt")
            torch.save(dict(state_dict=last), d / "last.pt")
            save_json(info["history"], d / "history.json")
            xt = D.test.x(); lg = predict_logits(model, xt, dev); met = compute_metrics(lg, D.test.y, K)
            lv = predict_logits(model, D.val.x(), dev); mv = compute_metrics(lv, D.val.y, K)
            tot, tr = count_params(model)
            met.update(model=m, seed=seed, dataset=ds, best_epoch=info["best_epoch"], best_val_loss=info["best_val_loss"],
                       epochs_run=info["epochs_run"], total_params=tot, trainable_params=tr, train_time_s=info["train_time_s"],
                       inference_s_per_image=inference_time_per_image(model, xt, dev), val_accuracy=mv["accuracy"],
                       val_balanced_accuracy=mv["balanced_accuracy"], track=track_of(m, cfg))
            save_json(met, d / "clean_metrics.json")
            np.savez_compressed(d / "clean_predictions.npz", logits=lg.numpy(), y=D.test.y)
            print(f"   -> test acc={met['accuracy']:.4f} bal_acc={met['balanced_accuracy']:.4f} auroc={met['auroc']:.4f} ece={met['ece']:.4f}")
        # ---- aggregate this seed + clean gate ----
        recs = []
        for m in all_models(cfg):
            f = P.exp(seed) / m / "clean_metrics.json"
            if f.exists(): recs.append({k: v for k, v in json.load(open(f)).items() if k != "confusion_matrix"})
        if recs:
            df = pd.DataFrame(recs); df.to_csv(P.clean() / f"seed_{seed}_comparison.csv", index=False)
            for tr_name in ("track_a", "track_b"):
                sub = df[df.track == tr_name]
                if len(sub):
                    gap, bgap = sub.accuracy.max() - sub.accuracy.min(), sub.balanced_accuracy.max() - sub.balanced_accuracy.min()
                    save_json(dict(track=tr_name, seed=seed, acc_gap=gap, balanced_acc_gap=bgap, threshold=cfg["clean_gate_max_acc_gap"],
                                   passed=bool(gap <= cfg["clean_gate_max_acc_gap"]),
                                   note="Gate failures are reported, never silently removed."), P.clean() / f"clean_gate_{tr_name}_seed_{seed}.json")
allcsv = []
for ds in a.datasets:
    P = Paths(cfg, ds); fs = sorted(P.clean().glob("seed_*_comparison.csv"))
    if fs: pd.concat([pd.read_csv(f) for f in fs]).to_csv(P.clean() / "clean_all_seeds.csv", index=False)
print("[done] training")
