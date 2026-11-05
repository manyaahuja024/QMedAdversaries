"""Classical control representations: each maps a 2x2 patch [.,4] -> 4 features."""
import math
import torch
import torch.nn as nn
from src.data.patches import extract_patches, patches_to_feature_map


class PatchRepresentation(nn.Module):
    """Base: takes images [B,28,28], returns feature map [B,4,14,14]."""
    out_channels = 4

    def patch_features(self, p):          # p: [B,196,4] -> [B,196,C]
        raise NotImplementedError

    def forward(self, x):
        return patches_to_feature_map(self.patch_features(extract_patches(x)))


class FrozenConv(PatchRepresentation):
    """z = W p + b  (== Conv2d(1,4,k=2,s=2)); parameters frozen."""
    def __init__(self, seed):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.conv = nn.Conv2d(1, 4, 2, 2)
        for p in self.parameters(): p.requires_grad_(False)

    def patch_features(self, p):
        W = self.conv.weight.reshape(4, 4); return p @ W.T + self.conv.bias


class FrozenMLP(PatchRepresentation):
    """4 -> 8 (tanh) -> 4, random init, frozen."""
    def __init__(self, seed):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.l1, self.l2 = nn.Linear(4, 8), nn.Linear(8, 4)
        for p in self.parameters(): p.requires_grad_(False)

    def patch_features(self, p):
        return self.l2(torch.tanh(self.l1(p)))


class FourierRep(PatchRepresentation):
    """z_k = cos(w_k^T p + phi_k); w ~ N(0, sigma^2), phi ~ U(0, 2pi), fixed.
    sigma defaults to pi so the angular scale matches the quantum RY(pi p) encodings."""
    def __init__(self, seed, sigma=math.pi):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("w", torch.randn(4, 4, generator=g) * sigma)
        self.register_buffer("phi", torch.rand(4, generator=g) * 2 * math.pi)

    def patch_features(self, p):
        return torch.cos(p @ self.w.T + self.phi)


class TrigChain(PatchRepresentation):
    """z_i = prod_{j<=i} cos(pi p_j). No parameters."""
    def patch_features(self, p):
        return torch.cumprod(torch.cos(math.pi * p), dim=-1)
