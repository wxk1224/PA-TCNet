#  with shallow + transformer + ECALayer

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from einops import rearrange
from einops.layers.torch import Rearrange, Reduce
from einops.layers.torch import Rearrange

from gcn.models.layers import Conv2dWithConstraint
from gcn.models.layers import ECALayer
from gcn.TSLANet import TSLANet_layer


class TransformerEncoderBlock(nn.Sequential):
    def __init__(self,
                 emb_size,  # 嵌入大小
                 num_heads=4,
                 drop_p=0.5,
                 forward_expansion=4,
                 forward_drop_p=0.5):
        super(TransformerEncoderBlock, self).__init__(
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),  # 在embsize上进行了归一化 所以形状不变 最后一维
                # (b, sample, embsize)
                MultiHeadAttention(emb_size, num_heads, drop_p),
                nn.Dropout(drop_p),
            )),
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                FeedForwardBlock(emb_size,
                                 expansion=forward_expansion,
                                 drop_p=forward_drop_p),
                nn.Dropout(drop_p)),
            ))

class TransformerEncoder(nn.Sequential):
    def __init__(self, depth, emb_size):
        super().__init__(*[TransformerEncoderBlock(emb_size) for _ in range(depth)])


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super(ResidualAdd, self).__init__()
        self.fn = fn
    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        x += res
        return x

class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size, expansion, drop_p):
        super(FeedForwardBlock, self).__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )

class GELU(nn.Module):
    @staticmethod
    def forward(self, input: Tensor) -> Tensor:
        return input * 0.5 * (1.0 + torch.erf(input / math.sqrt(2.0)))

# from transformerencodeblock
# (40, 10, 0.5)
class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size, num_heads, dropout):
        super(MultiHeadAttention, self).__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: Tensor, mask: Tensor = None) -> Tensor:
        queries = rearrange(self.queries(x), "b n (h d) -> b h n d", h=self.num_heads)
        keys = rearrange(self.keys(x), "b n (h d) -> b h n d", h=self.num_heads)
        values = rearrange(self.values(x), "b n (h d) -> b h n d", h=self.num_heads)
        # b, sample, 40 -> b, 10, sample, 4  解释: 10头注意力
        # bh'q'd是查询向量(Q) + bh'k'd是键向量(K) -> (b, head, sample_q, sample_k)
        energy = torch.einsum('bhqd, bhkd -> bhqk', queries, keys)
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy.mask_fill(~mask, fill_value)
        scaling = self.emb_size ** (1 / 2)  # 调整注意力矩阵energy的数值范围
        att = F.softmax(energy / scaling, dim=-1)  # 计算注意力矩阵att 缩放energy然后softmax
        att = self.att_drop(att)
        # (b, h, sample1, sample2), (b, h, sample2, embsize) -> (b, h, sample1, embsize)
        out = torch.einsum('bhal, bhlv -> bhav ', att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        # (b, h, sample2, embsize) -> (b, sampel2, he=(h, embsize))
        out = self.projection(out)
        # (b, sample2, he)
        return out

class ConvNet(nn.Module):
    def __init__(
            self, num_channels: int, sampling_rate: int, dropout_rate: float = 0.5
    ):
        super(ConvNet, self).__init__()

        kernel_size = int(sampling_rate * 0.12)

        pooling_size = 0.3
        hop_size = 0.7
        pooling_kernel_size = int(sampling_rate * pooling_size)
        pooling_stride_size = int(sampling_rate * pooling_size * (1 - hop_size))

        depth = 24
        self.temporal_conv = Conv2dWithConstraint(
            1, depth // 2, kernel_size=[1, kernel_size], padding="same", max_norm=2.0
        )
        self.spatial_conv = Conv2dWithConstraint(
            depth // 2, depth, kernel_size=[num_channels, 1], padding="valid", max_norm=2.0
        )
        self.bn = nn.BatchNorm2d(depth)
        self.avg_pool = nn.AvgPool2d(
            kernel_size=(1, pooling_kernel_size), stride=(1, pooling_stride_size)
        )

        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, x):
        x = self.temporal_conv(x)
        x = self.spatial_conv(x)
        x = torch.square(x)
        x = self.avg_pool(x)
        x = torch.log(torch.clamp(x, min=1e-06))
        x = self.bn(x)
        x = self.dropout(x)
        return x


class classifier(nn.Module):
    def __init__(self, inputsize, num_classes):
        super(classifier, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(inputsize, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.fc(x)
        return x

class Net(nn.Module):
    def __init__(self,
                 num_classes: int = 4,
                 num_channels: int = 22,
                 sampling_rate: int = 250):
        super(Net, self).__init__()

        self.backbone = ConvNet(
            num_channels=num_channels, sampling_rate=sampling_rate
        )
        self.projection = nn.Sequential(  # 投影
            nn.Conv2d(24, 24, (1, 1), stride=(1, 1)),  # transpose, conv could enhance fiting ability slightly
            Rearrange('b e (h) (w) -> b (h w) e'),  # 变成了 （b, h*w, e）
        )

        self.layer_norm = nn.LayerNorm(num_channels)

        # 定义自动填充模块==================================
        out = torch.ones((2, 1, 22, 1000))
        out = self.backbone(out)
        _, fsize, h, seq = out.shape
        out = self.projection(out)
        self.transformer = TransformerEncoder(3, fsize)
        out = self.transformer(out)
        _, fe, se = out.shape
        self.eca = ECALayer(k_size=5)
        self.classifier = classifier(inputsize=fe*se, num_classes=num_classes)
        # out = self.timenet(out)

    def forward(self, x):
        out = self.backbone(x)
        out = self.projection(out)
        out = self.transformer(out)
        out = out.view(out.shape[0], -1)
        out = self.classifier(out)
        return out


if __name__ == '__main__':
    model = Net(num_classes=4,
                sampling_rate=250,
                num_channels=22).cuda()
    a = torch.randn(2, 1, 22, 1000).cuda().float()
    l2 = model(a)
    print(l2.shape)


