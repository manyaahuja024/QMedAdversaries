import time
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, confusion_matrix)


@torch.no_grad()
def predict_logits(model, x, device, bs=256):
    model.eval(); out = []
    for i in range(0, len(x), bs):
        out.append(model(torch.as_tensor(x[i:i + bs], device=device)).float().cpu())
    return torch.cat(out)


def ece_score(probs, y, n_bins=15):
    conf, pred = probs.max(1), probs.argmax(1); acc = (pred == y).astype(float); bins = np.linspace(0, 1, n_bins + 1); e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def compute_metrics(logits, y, K):
    probs = torch.softmax(logits, 1).numpy(); pred = probs.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    try:
        auc = roc_auc_score(y, probs[:, 1]) if K == 2 else roc_auc_score(y, probs, multi_class="ovr", labels=list(range(K)))
    except ValueError:
        auc = float("nan")
    return dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred), precision_macro=p,
                recall_macro=r, f1_macro=f, auroc=auc, ece=ece_score(probs, y), mean_confidence=float(probs.max(1).mean()),
                confusion_matrix=confusion_matrix(y, pred, labels=list(range(K))).tolist())


def inference_time_per_image(model, x, device, n=256):
    xs = torch.as_tensor(x[:n], device=device); model.eval()
    with torch.no_grad():
        model(xs[:8]); t = time.perf_counter(); model(xs)
        if device.type == "cuda": torch.cuda.synchronize()
    return (time.perf_counter() - t) / len(xs)
