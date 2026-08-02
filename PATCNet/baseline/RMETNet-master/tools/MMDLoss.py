import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np

class MMDLoss(nn.Module):
    def __init__(self, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        super(MMDLoss, self).__init__()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.fix_sigma = fix_sigma

    def gaussian_kernel(self, source, target):
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)
        L2_distance = torch.cdist(total, total, p=2).pow(2)

        if self.fix_sigma:
            bandwidth = self.fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)
        bandwidth /= self.kernel_mul ** (self.kernel_num // 2)
        bandwidth_list = [bandwidth * (self.kernel_mul ** i) for i in range(self.kernel_num)]

        kernels = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]
        return sum(kernels)

    def forward(self, source, target):
        kernels = self.gaussian_kernel(source, target)
        batch_size_source = source.size(0)
        batch_size_target = target.size(0)
        batch_size = int(source.size()[0])
        # XX = kernels[:batch_size, :batch_size]
        # YY = kernels[batch_size:, batch_size:]
        # XY = kernels[:batch_size, batch_size:]
        # YX = kernels[batch_size:, :batch_size]
        XX = kernels[:batch_size_source, :batch_size_source]
        YY = kernels[batch_size_source:, batch_size_source:]
        XY = kernels[:batch_size_source, batch_size_source:]
        YX = kernels[batch_size_source:, :batch_size_source]
        loss = (torch.sum(XX) / (batch_size_source ** 2) +
                torch.sum(YY) / (batch_size_target ** 2) -
                torch.sum(XY) / (batch_size_source * batch_size_target) -
                torch.sum(YX) / (batch_size_source * batch_size_target))
        return loss
