from torch import nn
import torch


class LearnablePositionEncoding(nn.Module):
    """Paper module: sequence position injection before temporal backbone."""

    def __init__(self, embedding, length=100, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.encoding = nn.Parameter(torch.randn(1, length, embedding))

    def forward(self, x):
        x = x + self.encoding[:, : x.shape[1], :].to(x.device)
        return self.dropout(x)
