import torch.nn as nn
from src.config import track_of
from src.models.heads import CommonHead
from src.models.pipelines import RepresentationClassifier
from src.models import strong
from src.representations import classical as C
from src.representations.quantum import QuantumFixed
from src.representations.quantum_trainable import VariationalPatchCircuit

_OFFSET = {n: i for i, n in enumerate(["frozen_conv", "frozen_mlp", "fourier", "trig_chain"], 1)}


def _head(K, seed):
    import torch
    with torch.random.fork_rng():
        torch.manual_seed(seed)          # identical head init for every Track-A / VQC representation within a seed
        return CommonHead(K)


def build_model(name, K, seed, cfg):
    mc, rs = cfg["model_cfg"], seed * 1000
    if name == "frozen_conv":   rep = C.FrozenConv(rs + 1)
    elif name == "frozen_mlp":  rep = C.FrozenMLP(rs + 2)
    elif name == "fourier":     rep = C.FourierRep(rs + 3, mc["fourier_sigma"])
    elif name == "trig_chain":  rep = C.TrigChain()
    elif name in ("q_noent", "q_chain", "q_all"): rep = QuantumFixed(name)
    elif name == "trainable_vqc":
        rep = VariationalPatchCircuit(mc["trainable_vqc"]["blocks"], False, mc["trainable_vqc"]["init_std"], rs + 5)
    elif name == "reupload_vqc":
        rep = VariationalPatchCircuit(mc["reupload_vqc"]["layers"], True, mc["reupload_vqc"]["init_std"], rs + 6)
    elif name == "smallcnn":
        import torch
        with torch.random.fork_rng():
            torch.manual_seed(rs + 7); return strong.SmallCNN(K)
    elif name == "resnet18":
        import torch
        with torch.random.fork_rng():
            torch.manual_seed(rs + 8); return strong.ResNet18(K, mc["resnet_stem_stride"])
    elif name == "fouriernet":
        m = mc["fouriernet"]; return strong.FourierNet(K, m["n_features"], m["hidden"], m["sigma"], rs + 9)
    elif name == "hybrid_qcnn":
        m = mc["hybrid_qcnn"]; return strong.HybridQCNN(K, m["c1"], m["c2"], m["blocks"], m["init_std"], rs + 10)
    elif name == "amplitude_vqc":
        m = mc["amplitude_vqc"]; return strong.AmplitudeVQC(K, m["n_qubits"], m["layers"], m["init_std"], rs + 11)
    else:
        raise KeyError(name)
    return RepresentationClassifier(rep, _head(K, seed))


def count_params(model):
    tot = sum(p.numel() for p in model.parameters()); tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tot, tr
