"""Fixed (non-trainable) quantum encodings.

KEY RESULT (verified numerically in tests/test_representations.py and scripts/03_verify_quantum.py):
For RY(pi p_i)|0> product states followed by ANY sequence of CNOTs, each measured <Z_i> equals the
product of cos(pi p_j) over the set S_i = {j : output bit i depends on input bit j}, because a CNOT
circuit is a linear map over GF(2) on computational-basis bits. We compute S_i exactly from the CNOT
list, so the fast 'analytic' implementation is *derived* from the circuit, never hand-written.

  q_noent : S = {0},{1},{2},{3}            -> cos(pi p_i)
  q_chain : S = {0},{0,1},{0,1,2},{0..3}   -> identical to trig_chain
  q_all   : S = {0},{0,1},{1,2},{2,3}      -> DIFFERENT from q_chain (the v1 code had this wrong)
"""
import math
import torch
from src.representations.classical import PatchRepresentation
from src.representations.qsim import run_fixed_circuit

CHAIN = [(0, 1), (1, 2), (2, 3)]
ALL_PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
CIRCUITS = {"q_noent": [], "q_chain": CHAIN, "q_all": ALL_PAIRS}


def parity_sets(pairs, n=4):
    """GF(2) dependence matrix A (n x n): output bit i = XOR_j A[i,j] x_j after the CNOT sequence."""
    A = torch.eye(n, dtype=torch.int64)
    for c, t in pairs:
        A[t] = A[t] ^ A[c]
    return A


class QuantumFixed(PatchRepresentation):
    def __init__(self, name, impl="analytic"):
        super().__init__()
        self.name, self.pairs, self.impl = name, CIRCUITS[name], impl
        self.register_buffer("mask", parity_sets(self.pairs).bool())          # [4(i),4(j)]

    def patch_features(self, p):
        if self.impl == "statevector":
            B, L, _ = p.shape
            return run_fixed_circuit(math.pi * p.reshape(-1, 4), self.pairs).reshape(B, L, 4)
        c = torch.cos(math.pi * p)                                              # [B,L,4]
        return torch.where(self.mask, c.unsqueeze(-2), torch.ones_like(c).unsqueeze(-2)).prod(-1)
