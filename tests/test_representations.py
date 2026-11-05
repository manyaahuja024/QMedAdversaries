import math, numpy as np, torch, pytest
from src.data.patches import extract_patches, extract_patches_loop
from src.representations.quantum import QuantumFixed, parity_sets, CIRCUITS
from src.representations.classical import TrigChain, FrozenConv, FrozenMLP, FourierRep
from src.representations import qsim


def test_patch_extraction_matches_loop_and_order():
    x = torch.rand(3, 28, 28); assert np.array_equal(extract_patches(x).numpy(), extract_patches_loop(x.numpy()))
    p = extract_patches(x); assert torch.equal(p[0, 0], torch.stack([x[0, 0, 0], x[0, 0, 1], x[0, 1, 0], x[0, 1, 1]]))  # TL TR BL BR


@pytest.mark.parametrize("name", ["q_noent", "q_chain", "q_all"])
def test_statevector_equals_analytic(name):
    x = torch.rand(4, 28, 28); assert (QuantumFixed(name, "analytic")(x) - QuantumFixed(name, "statevector")(x)).abs().max() < 1e-5


def test_q_chain_is_trig_chain():
    x = torch.rand(4, 28, 28); assert (QuantumFixed("q_chain")(x) - TrigChain()(x)).abs().max() < 1e-5


def test_q_all_is_not_q_chain_and_has_expected_form():
    """Regression test for the v1 bug where q_all silently duplicated q_chain."""
    x = torch.rand(4, 28, 28); z = QuantumFixed("q_all")(x)
    assert (z - QuantumFixed("q_chain")(x)).abs().max() > 0.1
    c = torch.cos(math.pi * extract_patches(x))
    exp = torch.stack([c[..., 0], c[..., 0] * c[..., 1], c[..., 1] * c[..., 2], c[..., 2] * c[..., 3]], -1)
    assert torch.allclose(z.permute(0, 2, 3, 1).reshape(4, 196, 4), exp, atol=1e-5)
    assert parity_sets(CIRCUITS["q_all"]).tolist() == [[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]]


def test_shapes_and_frozen():
    x = torch.rand(2, 28, 28)
    for r in (FrozenConv(1), FrozenMLP(1), FourierRep(1), TrigChain(), QuantumFixed("q_all")):
        assert r(x).shape == (2, 4, 14, 14)
    assert all(not p.requires_grad for p in FrozenConv(1).parameters())


def test_frozen_conv_equals_conv2d():
    x = torch.rand(2, 28, 28); r = FrozenConv(3); ref = r.conv(x.unsqueeze(1)); assert torch.allclose(r(x), ref, atol=1e-5)


def test_qsim_norm_and_cnot():
    psi = qsim.zero_state(5, 4)
    for q in range(4): psi = qsim.apply_ry(psi, torch.rand(5) * 3, q, 4)
    psi = qsim.apply_cnot(psi, 0, 2, 4); assert torch.allclose((psi.abs() ** 2).sum(1), torch.ones(5), atol=1e-5)
