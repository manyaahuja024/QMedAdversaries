import torch.nn as nn
from src.models.heads import CommonHead


class RepresentationClassifier(nn.Module):
    """image [B,28,28] -> representation [B,4,14,14] -> common head -> logits."""
    def __init__(self, rep, head):
        super().__init__(); self.rep, self.head = rep, head

    def forward(self, x):
        return self.head(self.rep(x))

    def features(self, x):
        return self.head.hidden(self.rep(x))
