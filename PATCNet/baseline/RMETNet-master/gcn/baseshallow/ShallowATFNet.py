#  with shallow + TSLA + ECALayer

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange

from gcn.models.layers import Conv2dWithConstraint
from gcn.models.layers import ECALayer
from gcn.models.F_Block import F_Block


class Configs:
    def __init__(self):
        self.seq_len = 1000  # 输入序列长度
        self.pred_len = 0  # 预测序列长度
        self.d_model = 256  # 模型的维度
        self.factor = 2  # 用于缩放注意力机制的因子
        self.n_heads = 4  # 注意力头的数量
        self.e_layers = 2  # 编码器的层数
        self.d_ff = 128  # 前馈神经网络的维度
        self.dropout = 0.1  # dropout的概率
        self.activation = 'gelu'  # 激活函数
        self.enc_in = 24  # 编码器输入的特征数量
        self.dec_in = 24  # 解码器输入的特征数量
        self.c_out = 1  # 输出的特征数量
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'  # 使用GPU还是CPU
        self.fnet_d_ff = 256  # 频域前馈神经网络的维度
        self.fnet_d_model = 128  # 频域模型的维度
        self.complex_dropout = 0.1  # 复数dropout的概率
        self.fnet_layers = 2  # 频域网络的层数
        self.is_emb = False  # 是否使用嵌入层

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

        configs = Configs()

        self.backbone = ConvNet(
            num_channels=num_channels, sampling_rate=sampling_rate
        )
        self.layer_norm = nn.LayerNorm(num_channels)

        # 定义自动填充模块==================================
        out = torch.ones((2, 1, 22, 1000))
        _, fsize, h, seq = out.shape
        self.FBlock = F_Block(configs).to(configs.device)
        out = self.backbone(out)
        _, fe, _, se = out.shape
        self.eca = ECALayer(k_size=5)
        self.classifier = classifier(inputsize=fe*se, num_classes=num_classes)
        # out = self.timenet(out)

    def forward(self, x):
        x = x.squeeze().transpose(1, 2)
        x = self.FBlock(x)
        x = x.transpose(1, 2).unsqueeze(1)
        out = self.backbone(x)
        # out = out.squeeze()
        # out = self.eca(out)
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


