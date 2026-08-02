import torch
from einops.layers.torch import Rearrange
from torch import Tensor, nn

from .operations import DepthwiseSeparableTemporalConv


class MultiScalePatchEmbedding(nn.Module):
    """Paper module: multi-scale temporal-spatial patch embedding."""

    def __init__(
        self,
        f1=10,
        kernel_size=64,
        D=3,
        pooling_size1=8,
        pooling_size2=8,
        dropout_rate=0.3,
        number_channel=22,
        emb_size=40,
        temporal_kernel_sizes=(36, 24, 18),
        fusion_kernel_size=16,
    ):
        super().__init__()
        del kernel_size

        if len(temporal_kernel_sizes) != 3:
            raise ValueError("temporal_kernel_sizes must contain exactly 3 kernel sizes.")

        temporal_channels = f1 * len(temporal_kernel_sizes)
        fusion_channels = temporal_channels * D

        self.temporal_branches = nn.ModuleList(
            [nn.Conv2d(1, f1, kernel_size=(1, kernel), padding="same", bias=False) for kernel in temporal_kernel_sizes]
        )
        self.activation = nn.ELU()
        self.temporal_bn = nn.BatchNorm2d(temporal_channels)

        self.spatial_conv = nn.Conv2d(
            temporal_channels,
            fusion_channels,
            kernel_size=(number_channel, 1),
            groups=temporal_channels,
            padding="valid",
            bias=False,
        )
        self.spatial_bn = nn.BatchNorm2d(fusion_channels)
        self.pool1 = nn.MaxPool2d(kernel_size=(1, pooling_size1), stride=(1, pooling_size1))
        self.dropout1 = nn.Dropout(dropout_rate)

        self.fusion_conv = DepthwiseSeparableTemporalConv(
            fusion_channels,
            fusion_channels,
            kernel_size=(1, fusion_kernel_size),
            padding="same",
        )
        self.fusion_bn = nn.BatchNorm2d(fusion_channels)
        self.pool2 = nn.MaxPool2d(kernel_size=(1, pooling_size2), stride=(1, pooling_size2))
        self.dropout2 = nn.Dropout(dropout_rate)

        self.sequence_projection = Rearrange("b e h w -> b (h w) e")
        self.embedding_projection = (
            nn.Identity() if fusion_channels == emb_size else nn.Linear(fusion_channels, emb_size)
        )

    def forward(self, x: Tensor) -> Tensor:
        x = torch.cat([branch(x) for branch in self.temporal_branches], dim=1)
        x = self.temporal_bn(self.activation(x))

        x = self.spatial_conv(x) # depthwise spatial conv 
        x = self.spatial_bn(x)  # ELU + BN
        x = self.activation(x)  
        x = self.pool1(x) # MaxPooling(1x8)
        x = self.dropout1(x) # Dropout

        x = self.fusion_conv(x)
        x = self.fusion_bn(x)
        x = self.activation(x)
        x = self.pool2(x)
        x = self.dropout2(x)

        x = self.sequence_projection(x)
        x = self.embedding_projection(x)
        return x
