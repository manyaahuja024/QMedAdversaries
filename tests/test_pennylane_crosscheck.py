import math, numpy as np, pytest, torch
pl = pytest.importorskip("pennylane")
from src.representations.quantum import QuantumFixed
from src.data.patches import extract_patches


@pytest.mark.parametrize("name,pairs", [("q_noent", []), ("q_chain", [(0, 1), (1, 2), (2, 3)]), ("q_all", [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])])
def test_against_pennylane(name, pairs):
    dev = pl.device("default.qubit", wires=4)
    @pl.qnode(dev)
    def circ(p):
        for i in range(4): pl.RY(math.pi * p[i], wires=i)
        for c, t in pairs: pl.CNOT(wires=[c, t])
        return [pl.expval(pl.PauliZ(i)) for i in range(4)]
    x = torch.rand(1, 28, 28); patch = extract_patches(x)[0, 5].numpy()
    ref = np.array(circ(patch)); got = QuantumFixed(name)(x)[0, :, 0, 5].numpy()   # patch 5 -> (row 0, col 5)
    assert np.allclose(ref, got, atol=1e-5)
