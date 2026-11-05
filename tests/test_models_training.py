import torch, pytest
from src.config import load_config, all_models
from src.models.registry import build_model, count_params

cfg = load_config("smoke")


@pytest.mark.parametrize("name", all_models(cfg) + ["amplitude_vqc"])
def test_model_forward_and_features(name):
    m = build_model(name, 2, 11, cfg).eval(); x = torch.rand(3, 28, 28)
    assert m(x).shape == (3, 2) and m.features(x).shape[0] == 3


def test_frozen_models_have_same_trainable_head():
    counts = {n: count_params(build_model(n, 2, 11, cfg))[1] for n in cfg["models"]["track_a"]}
    assert len(set(counts.values())) == 1 and list(counts.values())[0] == 784 * 64 + 64 + 64 * 2 + 2


def test_determinism_same_seed_same_init():
    a, b = build_model("q_chain", 2, 11, cfg), build_model("trig_chain", 2, 11, cfg)
    x = torch.rand(4, 28, 28); a.eval(); b.eval(); assert torch.allclose(a(x), b(x), atol=1e-5)   # identical function + identical head init
