import torch.nn as nn


class CommonClassifierHead(nn.Module):

    def __init__(
        self,
        num_classes
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                784,
                64
            ),

            nn.ReLU(),

            nn.Dropout(
                0.3
            ),

            nn.Linear(
                64,
                num_classes
            )
        )

    def forward(self, x):

        return self.network(x)