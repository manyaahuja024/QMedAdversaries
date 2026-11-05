import torch.nn as nn


class RepresentationClassifier(nn.Module):

    def __init__(
        self,
        representation,
        head
    ):

        super().__init__()

        self.representation = representation

        self.head = head

    def forward(self, x):

        features = self.representation(x)

        logits = self.head(features)

        return logits