import torch
import torch.nn as nn

class SeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding):
        super(SeparableConv2d, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size, 
                                   groups=in_channels, padding=padding, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1), bias=False)
    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class PTSFN(nn.Module):
    def __init__(self, num_channels, seq_length, num_classes, dropout_rate=0.5):
        super(PTSFN, self).__init__()
        # Parallel Temporal Filtering [cite: 213, 217]
        self.temp_conv1 = nn.Conv2d(1, 10, kernel_size=(1, 36), padding='same', bias=False)
        self.temp_conv2 = nn.Conv2d(1, 10, kernel_size=(1, 24), padding='same', bias=False)
        self.temp_conv3 = nn.Conv2d(1, 10, kernel_size=(1, 18), padding='same', bias=False)
        self.elu = nn.ELU()
        self.bn1 = nn.BatchNorm2d(30) # G1+G2+G3 [cite: 218]

        # Parallel Spatial Filtering [cite: 213, 221, 237]
        self.spatial_conv = nn.Conv2d(30, 90, kernel_size=(num_channels, 1), groups=30, padding='valid', bias=False)
        self.bn2 = nn.BatchNorm2d(90)
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 8), stride=(1, 8))
        self.dropout1 = nn.Dropout(dropout_rate)

        # Features Fusion [cite: 213, 228, 229]
        self.fusion_conv = SeparableConv2d(90, 90, kernel_size=(1, 16), padding='same')
        self.bn3 = nn.BatchNorm2d(90)
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 8), stride=(1, 8))
        self.dropout2 = nn.Dropout(dropout_rate)

        # Classification [cite: 213, 232, 233]
        flatten_size = 90 * (seq_length // 64)
        self.fc1 = nn.Linear(flatten_size, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        # x: (B, 1, C, L)
        x1 = self.temp_conv1(x)
        x2 = self.temp_conv2(x)
        x3 = self.temp_conv3(x)
        x = torch.cat([x1, x2, x3], dim=1)
        x = self.bn1(self.elu(x)) # 论文特有的 ELU -> BN 顺序 
        
        x = self.dropout1(self.pool1(self.elu(self.bn2(self.spatial_conv(x)))))
        x = self.dropout2(self.pool2(self.elu(self.bn3(self.fusion_conv(x)))))
        
        x = x.view(x.size(0), -1)
        x = self.elu(self.fc1(x))
        logits = self.fc2(x)
        probs = torch.softmax(logits, dim=1) 
        return logits, probs