import torch.nn as nn


class CommonHead(nn.Module):
    """Frozen common classifier head: Flatten(784) -> Linear 64 -> ReLU -> Dropout .3 -> Linear K."""
    def __init__(self, K, in_dim=784, hidden=64, p=0.3):
        super().__init__()
        self.fc1, self.act, self.drop, self.fc2 = nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(p), nn.Linear(hidden, K)

    def hidden(self, f):
        return self.act(self.fc1(f.flatten(1)))

    def forward(self, f):
        return self.fc2(self.drop(self.hidden(f)))
