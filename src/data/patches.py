"""2x2 / stride-2 patch extraction. Patch order: TL, TR, BL, BR."""
import numpy as np
import torch


def extract_patches(x):
    """x: [B,28,28] -> [B,196,4]   (14x14 patches, row-major over patches)."""
    B = x.shape[0]
    p = x.unfold(1, 2, 2).unfold(2, 2, 2)            # [B,14,14,2,2]
    return p.reshape(B, 196, 4)


def patches_to_feature_map(z):
    """z: [B,196,C] -> [B,C,14,14]"""
    B, _, C = z.shape
    return z.reshape(B, 14, 14, C).permute(0, 3, 1, 2).contiguous()


def extract_patches_loop(x):
    """Slow reference implementation (used by tests)."""
    x = np.asarray(x); B = x.shape[0]; out = np.zeros((B, 196, 4), x.dtype)
    for b in range(B):
        i = 0
        for r in range(0, 28, 2):
            for c in range(0, 28, 2):
                out[b, i] = [x[b, r, c], x[b, r, c + 1], x[b, r + 1, c], x[b, r + 1, c + 1]]; i += 1
    return out
