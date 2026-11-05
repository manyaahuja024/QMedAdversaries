import pennylane as qml
import math
import torch
import torch.nn as nn


# ============================================================
# Utility
# ============================================================

def extract_patches(x):
    """
    x:
        [B, 28, 28]

    returns:
        [B, 196, 4]
    """

    b = x.shape[0]

    patches = x.unfold(1, 2, 2).unfold(2, 2, 2)
    patches = patches.contiguous()

    return patches.view(b, 196, 4)


def feature_map_from_patches(features):
    """
    [B,196,4] -> [B,4,14,14]
    """

    b = features.shape[0]

    features = features.view(b, 14, 14, 4)
    features = features.permute(0, 3, 1, 2)

    return features


# ============================================================
# q_noent
# ============================================================

class QNoEntRepresentation(nn.Module):
    """
    Four-qubit RY encoding without entanglement.

    For each pixel p:

        RY(pi*p)|0>

    and measuring Z gives:

        <Z> = cos(pi*p)

    Therefore this is an exact batched implementation of
    the corresponding fixed quantum circuit.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x):

        patches = extract_patches(x)

        # Exact expectation values of the four Z measurements.
        features = torch.cos(math.pi * patches)

        return feature_map_from_patches(features)


# ============================================================
# q_chain
# ============================================================

class QChainRepresentation(nn.Module):
    """
    Four-qubit RY encoding with chain entanglement:

        CNOT(0,1)
        CNOT(1,2)
        CNOT(2,3)

    For this particular circuit and Z readout, the expectation
    values reduce to cumulative cosine products.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x):

        patches = extract_patches(x)

        values = torch.cos(math.pi * patches)

        # q1
        # q2 = q1*q2
        # q3 = q1*q2*q3
        # q4 = q1*q2*q3*q4

        features = torch.cumprod(values, dim=-1)

        return feature_map_from_patches(features)


# ============================================================
# q_all
# ============================================================

class QAllRepresentation(nn.Module):
    """
    Four-qubit RY encoding with ordered all-pairs CNOTs.

    CNOTs:
        (0,1)
        (0,2)
        (0,3)
        (1,2)
        (1,3)
        (2,3)

    This is kept as a separate representation from q_chain.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x):

        patches = extract_patches(x)

        # cos(pi*p_i)
        c = torch.cos(math.pi * patches)

        # For the ordered all-pair circuit, each Z expectation
        # is computed explicitly below.

        c1 = c[..., 0]
        c2 = c[..., 1]
        c3 = c[..., 2]
        c4 = c[..., 3]

        # Z expectation after the specified CNOT sequence.
        #
        # Control qubit Z propagates through CNOT unchanged.
        # Target Z acquires the control Z factor.

        f1 = c1

        f2 = c1 * c2

        f3 = c1 * c2 * c3

        f4 = c1 * c2 * c3 * c4

        features = torch.stack(
            [f1, f2, f3, f4],
            dim=-1
        )

        return feature_map_from_patches(features)