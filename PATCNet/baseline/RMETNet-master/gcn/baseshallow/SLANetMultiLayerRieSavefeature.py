#  with shallow + TSLA + ECALayer

from torchsummary import summary
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange

from gcn.models.layers import Conv2dWithConstraint
from gcn.models.layers import ECALayer
from gcn.TSLANet import TSLANet_layer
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
        self.temporal_conv1 = Conv2dWithConstraint(
            depth // 2, depth, kernel_size=[1, kernel_size], padding="same", max_norm=2.0
        )
        self.spatial_conv = Conv2dWithConstraint(
            depth, depth, kernel_size=[num_channels, 1], padding="valid", max_norm=2.0
        )

        self.bn = nn.BatchNorm2d(depth)
        self.avg_pool = nn.AvgPool2d(
            kernel_size=(1, pooling_kernel_size), stride=(1, pooling_stride_size)
        )
        self.dropout = nn.Dropout(p=dropout_rate)
        self.linear = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1032, 128),
        )
    def forward(self, x):
        x = self.temporal_conv(x)
        x = self.temporal_conv1(x)
        x = self.spatial_conv(x)
        x = torch.square(x)
        x = self.avg_pool(x)
        x = torch.log(torch.clamp(x, min=1e-06))
        x = self.bn(x)
        # x = self.dropout(x)
        x = self.linear(x)

        return x

class RieInception(nn.Module):
    def __init__(self, ):
        super(RieInception, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 2, (2, 2), stride=(2, 2), bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Conv2d(2, 4, (2, 2), stride=(2, 2), bias=False),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(1, 4, (4, 4), stride=(4, 4), bias=False),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(4),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(1, 4, (6, 6), stride=(6, 6), bias=False),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(4),
            nn.ConstantPad2d((1, 1, 1, 1), 0,),

        )
        self.linear = nn.Sequential(
            nn.Flatten(),
            nn.Linear(12 * 5 * 5, 64),
        )
    def forward(self, x):
        o = x
        x1 = self.conv1(o)
        x2 = self.conv2(o)
        x3 = self.conv3(o)
        cat = torch.cat((x1, x2, x3), 1)
        out = self.linear(cat)
        return out

class classifier(nn.Module):
    def __init__(self, inputsize, num_classes=4):
        super(classifier, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(inputsize, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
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
        self.layer_norm = nn.LayerNorm(num_channels)

        # 定义自动填充模块==================================
        out = torch.ones((2, 1, 22, 1000))
        _, fsize, h, seq = out.shape
        dpr = [x.item() for x in torch.linspace(0, 0.5, 5)]  # stochastic depth decay rule
        self.tsla_blocks = nn.ModuleList([
            TSLANet_layer(dim=h, drop=0.5, drop_path=dpr[i], a=True, i=False)
            for i in range(1)]
        )
        # self.riemann_branch = RieInception()
        out = self.backbone(out)
        self.classifier = classifier(inputsize=128, num_classes=num_classes)
        # out = self.timenet(out)

    def forward(self, x, source):
        x = x.squeeze().transpose(1, 2)
        for blk in self.tsla_blocks:
            x = blk(x)
        x = x.transpose(1, 2).unsqueeze(1)
        out = self.backbone(x)
        # sout = source.view(source.shape[0], -1)
        sout = source.unsqueeze(1)
        # sout = self.riemann_branch(sout)
        # out = out.squeeze()
        # out = self.eca(out)
        feature = out.view(out.shape[0], -1)
        # feature = torch.cat((out, sout), dim=1)
        out = self.classifier(feature)

        return feature, out


if __name__ == '__main__':
    model = Net(num_classes=4,
                sampling_rate=250,
                num_channels=22).cuda()
    a = torch.randn(2, 1, 22, 1000).cuda().float()
    l2 = model(a)
    summary(model, input_size=(1, 22, 1000))
    print(l2.shape)


