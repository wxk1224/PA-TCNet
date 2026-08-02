from torch import nn


class PredictionHead(nn.Sequential):
    """Paper module: final decision head."""

    def __init__(self, flatten_number, n_classes):
        super().__init__()
        self.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(flatten_number, n_classes))

    def forward(self, x):
        return self.fc(x)
