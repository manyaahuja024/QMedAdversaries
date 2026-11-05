import torch
import torch.nn as nn                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           
import math


# 1. FROZEN CONV

class FrozenConvRepresentation(nn.Module):
    """
    Frozen Conv2D:
        1 input channel
        4 output channels
        kernel 2x2
        stride 2

    Output:
        [B, 4, 14, 14]
    """

    def __init__(self):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels=1,
            out_channels=4,
            kernel_size=2,
            stride=2,
            bias=True
        )

        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
        # x: [B, 28, 28]
        x = x.unsqueeze(1)

        # [B, 1, 28, 28] -> [B, 4, 14, 14]
        return self.conv(x)

# 2. FROZEN MLP

class FrozenMLPRepresentation(nn.Module):
    """
    Patch-wise frozen nonlinear representation.

    Each 2x2 patch:
        4 -> 8 -> 4

    tanh activation.

    Output:
        [B, 4, 14, 14]
    """

    def __init__(self):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(4, 8),
            nn.Tanh(),
            nn.Linear(8, 4)
        )

        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
        # x: [B, 28, 28]

        b = x.shape[0]

        # Extract non-overlapping 2x2 patches.
        patches = x.unfold(1, 2, 2).unfold(2, 2, 2)

        # [B, 14, 14, 2, 2]
        patches = patches.contiguous()

        # [B, 196, 4]
        patches = patches.view(b, 196, 4)

        # Apply frozen MLP independently to every patch.
        features = self.mlp(patches)

        # [B, 196, 4] -> [B, 4, 14, 14]
        features = features.view(b, 14, 14, 4)
        features = features.permute(0, 3, 1, 2)

        return features


# 3. FOURIER REPRESENTATION

class FourierRepresentation(nn.Module):
    """
    Four fixed cosine projections per 2x2 patch.

    Four independent projections:
        feature_j = cos(patch @ W_j + phase_j)

    W and phase are frozen.
    """

    def __init__(self, seed=1234):
        super().__init__()

        generator = torch.Generator()
        generator.manual_seed(seed)

        weights = torch.randn(
            4,
            4,
            generator=generator
        )

        phases = torch.rand(
            4,
            generator=generator
        ) * 2.0 * math.pi

        self.register_buffer("weights", weights)
        self.register_buffer("phases", phases)

    def forward(self, x):
        # x: [B, 28, 28]

        b = x.shape[0]

        patches = x.unfold(1, 2, 2).unfold(2, 2, 2)
        patches = patches.contiguous()
        patches = patches.view(b, 196, 4)

        # [B,196,4]
        projected = torch.matmul(
            patches,
            self.weights.T
        )

        projected = projected + self.phases

        features = torch.cos(projected)

        # [B,196,4] -> [B,4,14,14]
        features = features.view(b, 14, 14, 4)
        features = features.permute(0, 3, 1, 2)

        return features


# 4. TRIG CHAIN

class TrigChainRepresentation(nn.Module):
    """
    Exact cumulative cosine-product representation.

    For patch [p1,p2,p3,p4]:

        f1 = cos(pi*p1)
        f2 = f1*cos(pi*p2)
        f3 = f2*cos(pi*p3)
        f4 = f3*cos(pi*p4)

    No trainable parameters.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x):
        b = x.shape[0]

        patches = x.unfold(1, 2, 2).unfold(2, 2, 2)
        patches = patches.contiguous()
        patches = patches.view(b, 196, 4)

        values = torch.cos(math.pi * patches)

        cumulative = torch.cumprod(values, dim=-1)

        features = cumulative.view(b, 14, 14, 4)
        features = features.permute(0, 3, 1, 2)

        return features
                                                                                             