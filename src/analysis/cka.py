import numpy as np, torch


def linear_cka(X, Y):
    X = X - X.mean(0, keepdims=True); Y = Y - Y.mean(0, keepdims=True)
    hsic = np.linalg.norm(X.T @ Y, "fro") ** 2
    den = np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")
    return float(hsic / den) if den > 0 else float("nan")


@torch.no_grad()
def penultimate_features(model, x, dev, bs=128):
    model.eval(); out = []
    for i in range(0, len(x), bs):
        out.append(model.features(torch.as_tensor(x[i:i + bs], dtype=torch.float32, device=dev)).float().cpu())
    return torch.cat(out).numpy()
