"""Minimal exact state-vector simulator (torch, autograd-friendly, batched).
Qubit 0 is the most-significant bit of the basis index (PennyLane/Qiskit-big-endian style)."""
import math
import torch


def bit_signs(n, device=None, dtype=torch.float32):
    """[2^n, n] matrix with (+1 for bit 0, -1 for bit 1) -> <Z_q> = probs @ signs."""
    s = torch.arange(2 ** n)
    cols = [1 - 2 * ((s >> (n - 1 - q)) & 1) for q in range(n)]
    return torch.stack(cols, 1).to(device=device, dtype=dtype)


def zero_state(N, n, dtype=torch.complex64, device=None):
    psi = torch.zeros(N, 2 ** n, dtype=dtype, device=device); psi[:, 0] = 1; return psi


def basis_states(n, dtype=torch.complex64, device=None):
    return torch.eye(2 ** n, dtype=dtype, device=device)


def apply_1q(psi, U, q, n):
    """U: [2,2] or [N,2,2] (same dtype as psi). psi: [N,2^n]."""
    N = psi.shape[0]
    v = psi.reshape(N, 2 ** q, 2, 2 ** (n - q - 1))
    out = torch.einsum("ab,npbr->npar", U, v) if U.dim() == 2 else torch.einsum("nab,npbr->npar", U, v)
    return out.reshape(N, 2 ** n)


def ry_mat(theta, dtype=torch.complex64):
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    U = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)
    return U.to(dtype)


def apply_ry(psi, theta, q, n):
    return apply_1q(psi, ry_mat(theta, psi.dtype), q, n)


def apply_rz(psi, phi, q, n):
    """RZ(phi) = diag(e^{-i phi/2}, e^{+i phi/2}); psi must be complex."""
    s = torch.arange(2 ** n, device=psi.device); sign = (1 - 2 * ((s >> (n - 1 - q)) & 1)).to(psi.real.dtype)
    phase = torch.exp(-0.5j * phi * sign) if phi.dim() == 0 else torch.exp(-0.5j * phi[:, None] * sign[None])
    return psi * phase.to(psi.dtype)


def cnot_perm(c, t, n, device=None):
    s = torch.arange(2 ** n)
    flip = ((s >> (n - 1 - c)) & 1)
    return (s ^ (flip << (n - 1 - t))).to(device)     # involution => same index map in both directions


def apply_cnot(psi, c, t, n):
    return psi[:, cnot_perm(c, t, n, psi.device)]


def z_expectations(psi, n):
    p = psi.real ** 2 + psi.imag ** 2 if torch.is_complex(psi) else psi ** 2
    return p @ bit_signs(n, psi.device, p.dtype)


def run_fixed_circuit(angles, pairs, n=4):
    """RY(angle_i) on every qubit then CNOT sequence `pairs`; returns <Z_i> [N,n]."""
    psi = zero_state(angles.shape[0], n, device=angles.device)
    for q in range(n):
        psi = apply_ry(psi, angles[:, q], q, n)
    for c, t in pairs:
        psi = apply_cnot(psi, c, t, n)
    return z_expectations(psi, n)
