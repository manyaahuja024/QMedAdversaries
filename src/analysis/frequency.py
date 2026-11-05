"""Frequency analysis in the 2-D orthonormal DCT domain (low / mid / high bands by (u+v)/54)."""
import json
import numpy as np, pandas as pd, torch
from scipy.fft import dctn, idctn, dct
from src.attacks.base import margins

_u, _v = np.mgrid[:28, :28]; RADIAL = (_u + _v) / 54.0
BANDS = ["low", "mid", "high"]


def band_masks(edges):
    return {"low": RADIAL < edges[0], "mid": (RADIAL >= edges[0]) & (RADIAL < edges[1]), "high": RADIAL >= edges[1]}


def perturbation_band_energy(delta, edges):
    c2 = dctn(delta, norm="ortho") ** 2; tot = c2.sum()
    return {b: float(c2[m].sum() / tot) if tot > 0 else np.nan for b, m in band_masks(edges).items()}


def sparse_perturbation_spectra(sparse_df, x_test, edges):
    rows = []
    for r in sparse_df[sparse_df.success].itertuples():
        d = np.zeros(784, np.float32); idx, val = json.loads(r.idx), json.loads(r.val)
        if not idx: continue
        d[idx] = np.asarray(val, np.float32) - x_test[int(r.test_index)].reshape(-1)[idx]
        rows.append(dict(model=r.model, attack=r.attack, k=r.k, **perturbation_band_energy(d.reshape(28, 28), edges)))
    return pd.DataFrame(rows)


@torch.no_grad()
def band_response(model, x, y, edges, rho, n_dir, dev, seed):
    """Mean |margin change| / flip rate under random band-limited perturbations of fixed L2 norm rho."""
    rng = np.random.default_rng(seed); masks = band_masks(edges); xs = torch.as_tensor(x, dtype=torch.float32, device=dev)
    base = torch.stack([margins(model(xs[i:i + 1]), int(y[i]))[0] for i in range(len(xs))]).cpu().numpy(); rows = []
    for b, mk in masks.items():
        dm, flips = [], []
        for _ in range(n_dir):
            deltas = []
            for _i in range(len(x)):
                c = rng.standard_normal((28, 28)) * mk; d = idctn(c, norm="ortho"); deltas.append(d / (np.linalg.norm(d) + 1e-12) * rho)
            xa = (xs + torch.as_tensor(np.stack(deltas), dtype=torch.float32, device=dev)).clamp(0, 1)
            lg = model(xa); m = torch.stack([margins(lg[i:i + 1], int(y[i]))[0] for i in range(len(xs))]).cpu().numpy()
            dm.append(m - base); flips.append((lg.argmax(1).cpu().numpy() != y))
        dm, flips = np.stack(dm), np.stack(flips)
        rows.append(dict(band=b, mean_abs_dmargin=float(np.abs(dm).mean()), mean_dmargin=float(dm.mean()),
                         flip_rate=float(flips.mean()), rel_abs_dmargin=float((np.abs(dm) / (np.abs(base)[None] + 1e-6)).mean())))
    return pd.DataFrame(rows)


@torch.no_grad()
def single_pixel_probe(model, x, y, n_img, n_pix, steps, dev, seed):
    """Margin as a function of ONE pixel value p in [0,1]: DCT spectrum of g(p) -> functional frequency fingerprint."""
    rng = np.random.default_rng(seed); grid = torch.linspace(0, 1, steps, device=dev); out = []
    for i in rng.choice(len(x), size=min(n_img, len(x)), replace=False):
        for j in rng.choice(784, size=n_pix, replace=False):
            xb = torch.as_tensor(x[i], dtype=torch.float32, device=dev).reshape(1, 784).repeat(steps, 1); xb[:, j] = grid
            m = margins(model(xb.view(steps, 28, 28)), int(y[i])).cpu().numpy(); c = dct(m - m.mean(), norm="ortho") ** 2
            tot = c.sum() + 1e-12; half = len(c) // 2; freqs = np.arange(len(c))
            out.append(dict(hf_fraction=float(c[half:].sum() / tot), centroid=float((freqs * c).sum() / tot) / len(c),
                            total_variation=float(np.abs(np.diff(m)).sum()), value_range=float(m.max() - m.min())))
    return pd.DataFrame(out).mean().to_dict()
