#  with shallow + TSLA + ECALayer

from torchsummary import summary
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange

try:
    from gcn.baseshallow.layers import Conv2dWithConstraint
    from gcn.baseshallow.layers import ECALayer
    from gcn.baseshallow.TSLANet import TSLANet_layer
except ModuleNotFoundError:
    from layers import Conv2dWithConstraint
    from layers import ECALayer
    from TSLANet import TSLANet_layer
class ConvNet(nn.Module):
    def __init__(
            self, num_channels: int, sampling_rate: int, input_samples: int = 1000, dropout_rate: float = 0.5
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
        feature_dim = self._infer_feature_dim(num_channels, input_samples)
        self.linear = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_dim, 128),
        )

    def _forward_features(self, x):
        x = self.temporal_conv(x)
        x = self.temporal_conv1(x)
        x = self.spatial_conv(x)
        x = torch.square(x)
        x = self.avg_pool(x)
        x = torch.log(torch.clamp(x, min=1e-06))
        x = self.bn(x)
        return x

    def _infer_feature_dim(self, num_channels, input_samples):
        was_training = self.training
        with torch.no_grad():
            self.eval()
            dummy = torch.ones((2, 1, num_channels, input_samples))
            out = self._forward_features(dummy)
            self.train(was_training)
            return int(np.prod(out.shape[1:]))

    def forward(self, x):
        x = self._forward_features(x)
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
        self.branch_pool = nn.AdaptiveAvgPool2d((5, 5))
        self.linear = nn.Sequential(
            nn.Flatten(),
            nn.Linear(12 * 5 * 5, 64),
        )
    def forward(self, x):
        o = x
        x1 = self.branch_pool(self.conv1(o))
        x2 = self.branch_pool(self.conv2(o))
        x3 = self.branch_pool(self.conv3(o))
        cat = torch.cat((x1, x2, x3), 1)
        out = self.linear(cat)
        return out

class classifier(nn.Module):
    def __init__(self, inputsize, num_classes=4, dropout_rate=0.5):
        super(classifier, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(inputsize, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.fc(x)
        return x

class Net(nn.Module):
    def __init__(self,
                 num_classes: int = 4,
                 num_channels: int = 22,
                 sampling_rate: int = 250,
                 input_samples: int = 1000,
                 dropout_rate: float = 0.5):
        super(Net, self).__init__()

        self.backbone = ConvNet(
            num_channels=num_channels,
            sampling_rate=sampling_rate,
            input_samples=input_samples,
            dropout_rate=dropout_rate,
        )
        self.layer_norm = nn.LayerNorm(num_channels)

        # 定义自动填充模块==================================
        out = torch.ones((2, 1, num_channels, input_samples))
        _, fsize, h, seq = out.shape
        dpr = [x.item() for x in torch.linspace(0, dropout_rate, 5)]  # stochastic depth decay rule
        self.tsla_blocks = nn.ModuleList([
            TSLANet_layer(dim=h, drop=dropout_rate, drop_path=dpr[i], a=True, i=False)
            for i in range(1)]
        )
        self.riemann_branch = RieInception()
        out = self.backbone(out)
        self.classifier = classifier(inputsize=128+64, num_classes=num_classes, dropout_rate=dropout_rate)
        # out = self.timenet(out)

    def forward(self, x, source):
        if x.dim() == 4:
            x = x.squeeze(1)
        x = x.transpose(1, 2)
        for blk in self.tsla_blocks:
            x = blk(x)
        x = x.transpose(1, 2).unsqueeze(1)
        out = self.backbone(x)
        # sout = source.view(source.shape[0], -1)
        sout = source.unsqueeze(1)
        sout = self.riemann_branch(sout)
        # out = out.squeeze()
        # out = self.eca(out)
        # out = out.view(out.shape[0], -1)
        feature = torch.cat((out, sout), dim=1)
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
