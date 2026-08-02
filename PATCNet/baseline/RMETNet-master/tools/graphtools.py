import numpy as np
from scipy.signal import hilbert
import torch
from torch_geometric.data import Data
import cupy as cp
from sklearn.cluster import SpectralClustering
from sklearn.metrics import mutual_info_score
from sklearn.feature_selection import mutual_info_regression

def compute_phase_sync_matrix(eeg_data):
    num_channels = 22  # 通道大小
    eeg_data = np.transpose(eeg_data)
    phase_sync_matrix = np.zeros((num_channels, num_channels))

    # 计算每个电极的相位
    phase_data = np.angle(hilbert(eeg_data))

    # 计算相位差的余弦值
    for i in range(num_channels):
        for j in range(i + 1, num_channels):
            phase_diff = np.abs(phase_data[:, i] - phase_data[:, j])
            cos_phase_diff = np.cos(phase_diff)
            phase_sync = np.mean(cos_phase_diff)
            phase_sync_matrix[i, j] = phase_sync
            phase_sync_matrix[j, i] = phase_sync
    # 将结果转化为list
    # phase_sync_matrix = phase_sync_matrix.tolist()
    # 将矩阵中元素数值大于0的设置为1，小于0的设置为0
    phase_sync_matrix[phase_sync_matrix > 0] = 1
    phase_sync_matrix[phase_sync_matrix <= 0] = 0
    # phase_sync_matrix =
    return phase_sync_matrix


def compute_laplacian_matrix(eeg_data):
    num_channels = 22  # 通道数
    # 假设 eeg_data 的形状为 (num_channels, num_samples)
    eeg_data = eeg_data.squeeze()
    # 计算皮尔逊相关系数矩阵
    pearson_matrix = np.corrcoef(eeg_data)
    # 取绝对值
    abs_pearson_matrix = np.abs(pearson_matrix)
    # 生成邻接矩阵，去除对角线上的自连接
    np.fill_diagonal(abs_pearson_matrix, 0)
    adjacency_matrix = abs_pearson_matrix
    # 计算度矩阵
    diagonal_vector = np.sum(adjacency_matrix, axis=1)
    degree_matrix = np.diag(diagonal_vector)
    # 计算degree的逆平方根
    degree_inv_sqrt = np.diag(1 / np.sqrt(degree_matrix.diagonal()))
    # 计算拉普拉斯矩阵
    laplacian_matrix = degree_matrix - adjacency_matrix

    # 计算归一化拉普拉斯矩阵
    laplacian_matrix1 = np.eye(*adjacency_matrix.shape) - np.dot(degree_inv_sqrt, np.dot(adjacency_matrix, degree_inv_sqrt))

    return np.abs(laplacian_matrix1)

def compute_triple_lap_matrix(eeg_data):
    num_channels = 22  # 通道数
    # 假设 eeg_data 的形状为 (num_channels, num_samples)
    eeg_data = eeg_data.squeeze()
    # 计算皮尔逊相关系数矩阵
    pearson_matrix = np.corrcoef(eeg_data)
    # 取绝对值
    abs_pearson_matrix = np.abs(pearson_matrix)
    # 生成邻接矩阵，去除对角线上的自连接
    np.fill_diagonal(abs_pearson_matrix, 0)
    adjacency_matrix = abs_pearson_matrix
    # 计算度矩阵
    diagonal_vector = np.sum(adjacency_matrix, axis=1)
    degree_matrix = np.diag(diagonal_vector)
    # 计算degree的逆平方根
    degree_inv_sqrt = np.diag(1 / np.sqrt(degree_matrix.diagonal()))
    # 计算拉普拉斯矩阵
    laplacian_matrix = degree_matrix - adjacency_matrix

    # 计算归一化拉普拉斯矩阵
    laplacian_matrix1 = np.eye(*adjacency_matrix.shape) - np.dot(degree_inv_sqrt, np.dot(adjacency_matrix, degree_inv_sqrt))

    return np.abs(laplacian_matrix1)

def create_graph_data(matrices, eeg_data_list, labels):
    data_list = []
    for matrix, eeg_data, label in zip(matrices, eeg_data_list, labels):
        N = matrix.shape[0]
        edge_index = []
        edge_attr = []

        # 创建边列表和边属性
        for i in range(N):
            for j in range(i + 1, N):
                if matrix[i, j] > 0:  # 仅保留相位同步的边
                    edge_index.append([i, j])
                    edge_index.append([j, i])
                    edge_attr.append(matrix[i, j])
                    edge_attr.append(matrix[j, i])

        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)

        # 使用原生数据的1000个特征
        x = torch.tensor(eeg_data, dtype=torch.float)

        # 创建图数据对象
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=torch.tensor([label], dtype=torch.long))
        data_list.append(data)

    return data_list

def create_graph_data_lap(matrices, eeg_data_list, labels):
    data_list = []
    for idx, (matrix, eeg_data, label) in enumerate(zip(matrices, eeg_data_list, labels)):
        N = matrix.shape[0]
        edge_index = []
        edge_attr = []

        # 创建边列表和边属性
        for i in range(N):
            for j in range(i + 1, N):
                edge_index.append([i, j])
                edge_index.append([j, i])
                edge_attr.append(matrix[i, j])
                edge_attr.append(matrix[j, i])

        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)

        # 使用原生数据的1000个特征
        x = torch.tensor(eeg_data, dtype=torch.float)

        # 创建图数据对象
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=torch.tensor([label], dtype=torch.long))
        # data.laplacian = torch.tensor(matrix, dtype=torch.float)
        data_list.append(data)

    return data_list

def compute_mutual_information_matrix(eeg_data):

    eeg_data = eeg_data.squeeze()
    num_channels = eeg_data.shape[0]
    # 初始化互信息矩阵
    mutual_info_matrix = np.zeros((num_channels, num_channels))
    # 计算每对通道之间的互信息
    for i in range(num_channels):
        for j in range(i + 1, num_channels):  # 只计算上三角矩阵部分
            mi = mutual_info_score(eeg_data[i], eeg_data[j])
            mutual_info_matrix[i, j] = mi
            mutual_info_matrix[j, i] = mi  # 确保互信息矩阵对称

    # 通过去除自连接（对角元素）来创建邻接矩阵
    np.fill_diagonal(mutual_info_matrix, 0)
    adjacency_matrix = mutual_info_matrix

    max_value = np.max(adjacency_matrix)
    if max_value > 0:  # 避免除以零
        adjacency_matrix = adjacency_matrix / max_value
    # print("adjacency_matrix", adjacency_matrix)
    return adjacency_matrix

def create_adjacency_matrix(size):
    # 创建一个全为1的矩阵
    adjacency_matrix = np.ones((size, size))

    # 将对角线元素设置为0
    np.fill_diagonal(adjacency_matrix, 0)

    return adjacency_matrix
