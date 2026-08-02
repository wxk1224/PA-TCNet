import torch
import torch.nn as nn
import torch.nn.functional as F

from models.layers import Conv2dWithConstraint


class ConvNet(nn.Module):
    def __init__(self, n_channels: int, sampling_rate: int, dropout_rate: float = 0.5, out_dim=128):
        super().__init__()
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
            depth, depth, kernel_size=[n_channels, 1], padding="valid", max_norm=2.0
        )
        self.bn = nn.BatchNorm2d(depth)
        self.avg_pool = nn.AvgPool2d(
            kernel_size=(1, pooling_kernel_size), stride=(1, pooling_stride_size)
        )
        self.dropout = nn.Dropout(p=dropout_rate)
        self.linear = nn.Sequential(
            nn.Flatten(),
            nn.Linear(264, out_dim),
        )

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        # x: [B,1,C,T]
        x = self.temporal_conv(x)
        x = self.temporal_conv1(x)
        x = self.spatial_conv(x)
        x = self.bn(x)
        x = torch.square(x)
        x = self.avg_pool(x)
        x = torch.log(torch.clamp(x, min=1e-06))
        x = self.linear(x)
        return x
    
class Classifier(nn.Module):
    def __init__(self, inputsize, n_classes=4):
        super(Classifier, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(inputsize, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(64, n_classes),
        )
    def forward(self, x):
        return self.fc(x)

class Shallow(nn.Module):
    def __init__(self,
                n_channels=30 , 
                sampling_rate=250, 
                dropout_rate= 0.5, 
                n_classes=4):
        super().__init__()

        self.backbone = ConvNet(n_channels=n_channels,
                                sampling_rate=sampling_rate,
                                dropout_rate=dropout_rate,
                                out_dim=128)
        self.classifier = Classifier(inputsize=128,n_classes=n_classes)
    
    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        x = self.backbone(x)
        out = self.classifier(x)

        return out
