import torch
import torch.nn as nn
from pyriemann.utils.mean import mean_riemann
import numpy as np
from scipy.linalg import logm


class RiemannianAlignment(nn.Module):
    def __init__(self, epsilon=1e-6):
        """
        :param epsilon: 为保证数值稳定性，增加的偏置项
        """
        super(RiemannianAlignment, self).__init__()
        self.epsilon = epsilon

    def forward(self, x):
        # 假设输入 x 的形状为 (batch, channels, nodes, timesteps)
        # 计算协方差矩阵
        batch_size, channels, nodes, timesteps = x.shape

        # 转置形状: (batch, timesteps, nodes * channels)
        x = x.view(batch_size, channels * nodes, timesteps).transpose(1, 2)

        # 计算协方差矩阵: Cov = X^T * X
        cov = torch.bmm(x.transpose(1, 2), x) / timesteps

        # 增加偏置项确保正定性
        cov += self.epsilon * torch.eye(cov.size(-1), device=cov.device)

        # 对协方差矩阵进行对齐：对 SPD 矩阵进行对数映射 (log-Euclidean mapping)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        log_eigvals = torch.log(torch.clamp(eigvals, min=self.epsilon))
        log_cov = torch.bmm(eigvecs, torch.bmm(torch.diag_embed(log_eigvals), eigvecs.transpose(1, 2)))

        # 返回对齐后的特征 (batch, channels, nodes, timesteps)
        return log_cov.view(batch_size, channels, nodes, nodes)

def compute_covariance_matrix(data):
    """
    计算EEG信号的协方差矩阵。
    data: 输入数据形状为 (batch_size, num_channels, num_timesteps)
    返回协方差矩阵形状为 (batch_size, num_channels, num_channels)
    """
    cov_matrices = []
    for trial in data:
        cov = np.cov(trial)  # 对每个样本计算协方差
        cov_matrices.append(cov)
    return np.array(cov_matrices)

def riemannian_alignment(X_source, X_target):
    """
    使用黎曼几何将源域和目标域对齐。
    X_source: 源域协方差矩阵，形状为 (n_samples, num_channels, num_channels)
    X_target: 目标域协方差矩阵，形状为 (n_samples, num_channels, num_channels)
    """
    # 计算源域和目标域的几何平均协方差矩阵
    C_source = mean_riemann(X_source)
    C_target = mean_riemann(X_target)

    # 公共空间参考矩阵
    C_common = mean_riemann(np.stack([C_source, C_target], axis=0))

    # 对齐源域和目标域
    X_source_aligned = np.array([logm(np.linalg.solve(C_common, X)) for X in X_source])
    X_target_aligned = np.array([logm(np.linalg.solve(C_common, X)) for X in X_target])

    return X_source_aligned, X_target_aligned

