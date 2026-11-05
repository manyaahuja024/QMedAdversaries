"""Track-B learned benchmark models. All take [B,28,28] in [0,1] and return logits."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.representations import qsim
from src.representations.quantum_trainable import VariationalPatchCircuit


class SmallCNN(nn.Module):
    def __init__(self, K):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(1, 32, 3, 1, 1), nn.Conv2d(32, 64, 3, 1, 1)
        self.fc1, self.drop, self.fc2 = nn.Linear(64 * 7 * 7, 128), nn.Dropout(0.3), nn.Linear(128, K)

    def features(self, x):
        x = F.max_pool2d(F.relu(self.c1(x.unsqueeze(1))), 2, 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2, 2)
        return F.relu(self.fc1(x.flatten(1)))

    def forward(self, x):
        return self.fc2(self.drop(self.features(x)))


class _Block(nn.Module):
    def __init__(self, i, o, s):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o)
        self.c2, self.b2 = nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o)
        self.sc = None if (s == 1 and i == o) else nn.Sequential(nn.Conv2d(i, o, 1, s, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        y = self.b2(self.c2(F.relu(self.b1(self.c1(x)))))
        return F.relu(y + (x if self.sc is None else self.sc(x)))        # y = F(x) + x


class ResNet18(nn.Module):
    """ResNet-18 adapted to 1x28x28 (3x3 stem, no max-pool, no ImageNet pretraining)."""
    def __init__(self, K, stem_stride=2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, 64, 3, stem_stride, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU())
        cfg, layers, i = [(64, 1), (128, 2), (256, 2), (512, 2)], [], 64
        for o, s in cfg:
            layers += [_Block(i, o, s), _Block(o, o, 1)]; i = o
        self.layers, self.fc = nn.Sequential(*layers), nn.Linear(512, K)

    def features(self, x):
        return self.layers(self.stem(x.unsqueeze(1))).mean((2, 3))        # global average pooling -> 512

    def forward(self, x):
        return self.fc(self.features(x))

    def gradcam_layer(self):
        return self.layers[-1].c2


class FourierNet(nn.Module):
    """x -> [cos(Wx+b), sin(Wx+b)] -> Linear -> ReLU -> Linear (W, b trainable)."""
    def __init__(self, K, n_features=256, hidden=128, sigma=0.1, seed=0):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.W = nn.Parameter(torch.randn(n_features, 784) * sigma)
            self.b = nn.Parameter(torch.rand(n_features) * 2 * math.pi)
            self.fc1, self.fc2 = nn.Linear(2 * n_features, hidden), nn.Linear(hidden, K)

    def features(self, x):
        z = x.flatten(1) @ self.W.T + self.b
        return F.relu(self.fc1(torch.cat([torch.cos(z), torch.sin(z)], 1)))

    def forward(self, x):
        return self.fc2(self.features(x))


class HybridQCNN(nn.Module):
    """conv/pool -> linear to 4 angles in [0,pi] -> 4-qubit circuit -> <Z> -> linear."""
    def __init__(self, K, c1=8, c2=16, blocks=2, init_std=0.5, seed=0):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.c1, self.c2 = nn.Conv2d(1, c1, 3, 1, 1), nn.Conv2d(c1, c2, 3, 1, 1)
            self.red, self.out = nn.Linear(c2 * 7 * 7, 4), nn.Linear(4, K)
        self.circuit = VariationalPatchCircuit(blocks=blocks, reupload=False, init_std=init_std, seed=seed + 1)

    def features(self, x):
        x = F.max_pool2d(F.relu(self.c1(x.unsqueeze(1))), 2, 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2, 2)
        return self.circuit.run(math.pi * torch.sigmoid(self.red(x.flatten(1))))

    def forward(self, x):
        return self.out(self.features(x))

    def gradcam_layer(self):
        return self.c2


class AmplitudeVQC(nn.Module):
    """SECONDARY: 784 pixels -> L2-normalised 1024-amplitude state on 10 qubits -> trainable RY + CNOT ring -> <Z_q>."""
    def __init__(self, K, n_qubits=10, layers=4, init_std=0.1, seed=0):
        super().__init__()
        self.n, self.K = n_qubits, K
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.theta = nn.Parameter(torch.randn(layers, n_qubits) * init_std)
        self.scale, self.bias = nn.Parameter(torch.tensor(5.0)), nn.Parameter(torch.zeros(K))

    def features(self, x):
        B = x.shape[0]; v = F.pad(x.flatten(1), (0, 2 ** self.n - 784))
        psi = v / v.norm(dim=1, keepdim=True).clamp_min(1e-8)
        for l in range(self.theta.shape[0]):
            for q in range(self.n):
                psi = qsim.apply_1q(psi, qsim.ry_mat(self.theta[l, q], psi.dtype), q, self.n)
            for q in range(self.n):
                psi = qsim.apply_cnot(psi, q, (q + 1) % self.n, self.n)
        return qsim.z_expectations(psi, self.n)

    def forward(self, x):
        return self.scale * self.features(x)[:, : self.K] + self.bias
