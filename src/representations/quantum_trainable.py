"""Trainable variational patch circuits (4 qubits) simulated exactly with torch.

TrainableVQC : RY(pi p) -> [RY/RZ rotations -> CNOT chain] x blocks -> <Z>
ReuploadVQC  : [RY(pi p) -> RY/RZ rotations -> CNOT chain] x layers -> <Z>   (data re-uploading)
Parameters are shared across all 196 patches (quanvolution-style) and output [B,4,14,14],
so these plug into the SAME common classical head as the frozen controls.
"""
import math
import torch
import torch.nn as nn
from src.data.patches import extract_patches, patches_to_feature_map
from src.representations import qsim
from src.representations.quantum import CHAIN


class VariationalPatchCircuit(nn.Module):
    out_channels = 4

    def __init__(self, blocks=2, reupload=False, init_std=0.5, seed=0, n=4):
        super().__init__()
        self.n, self.blocks, self.reupload = n, blocks, reupload
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.theta = nn.Parameter(torch.randn(blocks, n, 2) * init_std)     # (RY, RZ) per qubit per block

    def block_matrix(self, b):
        """16x16 unitary of trainable rotations + CNOT chain; rows = U|basis_k>."""
        n = self.n; psi = qsim.basis_states(n, device=self.theta.device)
        for q in range(n):
            psi = qsim.apply_ry(psi, self.theta[b, q, 0], q, n)
            psi = qsim.apply_rz(psi, self.theta[b, q, 1], q, n)
        for c, t in CHAIN:
            psi = qsim.apply_cnot(psi, c, t, n)
        return psi                                  # psi_out = psi_in @ M

    def run(self, ang):
        """ang: [N,n] RY angles -> <Z_i> [N,n]."""
        n = self.n
        psi = qsim.zero_state(ang.shape[0], n, device=ang.device)
        for b in range(self.blocks):
            if self.reupload or b == 0:
                for q in range(n):
                    psi = qsim.apply_ry(psi, ang[:, q], q, n)
            psi = psi @ self.block_matrix(b)
        return qsim.z_expectations(psi, n)

    def patch_features(self, p):
        B, L, _ = p.shape
        return self.run(math.pi * p.reshape(-1, self.n)).reshape(B, L, self.n)

    def forward(self, x):
        return patches_to_feature_map(self.patch_features(extract_patches(x)))
