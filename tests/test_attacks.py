import json, numpy as np, torch, pytest
from src.attacks.base import QueryModel
from src.attacks.de_attack import DEAttack
from src.attacks.simba_attack import SimBAAttack
from src.attacks.sparsefool_attack import SparseFoolAttack
from src.attacks.controls import relocate, random_sign
from src.attacks.pgd import pgd_linf


class Toy(torch.nn.Module):
    """class 1 iff sum of 10 'sensitive' pixels is large -> easy to attack with few pixels."""
    def forward(self, x):
        s = x.reshape(len(x), -1)[:, 100:110].sum(1)
        return torch.stack([2.5 - s, s - 2.5], 1)


def _setup():
    x = torch.full((28, 28), 0.3); x.view(-1)[100:110] = 0.32        # s=3.2 -> class 1 ; attack: lower pixels
    return Toy().eval(), x


@pytest.mark.parametrize("atk", [DEAttack(population=16, max_queries=1500), SimBAAttack(max_queries=1500), SparseFoolAttack(max_iters=50, max_queries=1500)])
def test_attack_respects_constraints(atk):
    model, x = _setup(); qm = QueryModel(model, torch.device("cpu")); k = 10
    res = atk.attack(qm, x, 1, k, np.random.default_rng(0))
    assert res["l0"] <= k and res["queries"] <= 1500 + 1
    xa = x.reshape(-1).clone().numpy(); xa[res["idx"]] = res["val"]
    assert xa.min() >= 0 and xa.max() <= 1
    if res["success"]: assert model(torch.tensor(xa).view(1, 28, 28)).argmax(1).item() != 1


def test_sparsefool_finds_attack_on_toy():
    model, x = _setup(); res = SparseFoolAttack(max_iters=30).attack(QueryModel(model, torch.device("cpu")), x, 1, 10, np.random.default_rng(0))
    assert res["success"]


def test_controls_preserve_magnitudes_and_feasibility():
    rng = np.random.default_rng(0); x = np.random.default_rng(1).random(784).astype(np.float32); idx = [3, 50, 700]; val = np.array([1.0, 0.0, 0.5], np.float32)
    d = np.sort(np.abs(val - x[idx]))
    xr = relocate(x, idx, val, rng); dr = np.abs(xr - x); assert np.allclose(np.sort(dr[dr > 1e-7])[-3:], d, atol=1e-5) and xr.min() >= 0 and xr.max() <= 1
    xs = random_sign(x, idx, val, rng); assert set(np.nonzero(np.abs(xs - x) > 1e-7)[0]) <= set(idx)
    assert np.allclose(np.abs(xs - x)[idx], np.abs(val - x[idx]), atol=1e-5)   # one sign is always feasible, so |d| is preserved


def test_pgd_linf_bound():
    model, x = _setup(); xb = x.unsqueeze(0).repeat(4, 1, 1); adv, succ, _ = pgd_linf(model, xb, torch.ones(4, dtype=torch.long), 0.05, 20)
    assert (adv - xb).abs().max() <= 0.05 + 1e-6 and adv.min() >= 0 and adv.max() <= 1
