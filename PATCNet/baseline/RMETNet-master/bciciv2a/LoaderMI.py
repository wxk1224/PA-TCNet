import string
import numpy as np
from dataloader.general_processor_allch import Utils
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import minmax_scale, LabelEncoder
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F


# 这里是运动数据集能加入的方法 data-Original L R LR f B C5
def MIEEGdataloader(path: string,
                    if_all_channel: bool,
                    achannel: string,
                    batch_size: int,
                    random_state: int,
                    augment: bool,
                    k_neighbors: int):
    # load data
    if if_all_channel:
        print("if_all_channels: True")
        channels = Utils.combinations["all"]  # 本加载器加载全部信道
    else:
        print("if_all_channels: False")
        channels = Utils.combinations[achannel]

    exclude = [38, 88, 89, 92, 100, 104]  # 剔除因为annotations错误的个体
    subjects = [n for n in np.arange(1, 110) if n not in exclude]
    # Load data
    x, y = Utils.load(channels, subjects, base_path=path)
    # Transform y to Label
    le = LabelEncoder()
    y_lab = le.fit_transform(y)  # 将字母变成数字
    # y_lab = torch.from_numpy(y_lab)
    # y_lab_hot = f.one_hot(y_lab)
    # y_lab = y_lab_hot.numpy()
    # Reshape for scaling
    reshaped_x = x.reshape(x.shape[0], x.shape[1] * x.shape[2])
    # Grap a test set
    x_train_raw, x_valid_test_raw, y_train_raw, y_valid_test_raw = train_test_split(reshaped_x,
                                                                                    y_lab,
                                                                                    stratify=y_lab,
                                                                                    test_size=0.20,
                                                                                    random_state=random_state)
    x_train_scaled_raw = minmax_scale(x_train_raw, axis=1)
    x_test_valid_scaled_raw = minmax_scale(x_valid_test_raw, axis=1)

    x_valid_raw, x_test_raw, y_valid, y_test = train_test_split(x_test_valid_scaled_raw,
                                                                y_valid_test_raw,
                                                                stratify=y_valid_test_raw,
                                                                test_size=0.50,
                                                                random_state=random_state)
    x_valid = x_valid_raw.reshape(x_valid_raw.shape[0], int(x_valid_raw.shape[1] / 2), 2).astype(np.float64)
    x_test = x_test_raw.reshape(x_test_raw.shape[0], int(x_test_raw.shape[1] / 2), 2).astype(np.float64)

    if augment & (k_neighbors != 0):
        print('with aug classes count')
        print('before oversampling = {}'.format(np.unique(y_train_raw, return_counts=True)[1]))
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(k_neighbors=k_neighbors, random_state=random_state)
        x_train_smote_raw, y_train = sm.fit_resample(x_train_scaled_raw, y_train_raw)
        print('class count')
        print('after oversampling = {}'.format(np.unique(y_train, return_counts=True)[1]))
    else:
        print('without aug classes count = {}'.format(np.unique(y_train_raw, return_counts=True)[1]))
        x_train_smote_raw = x_train_scaled_raw
        y_train = y_train_raw
    x_train = x_train_smote_raw.reshape(x_train_smote_raw.shape[0], int(x_train_smote_raw.shape[1] / 2), 2).astype(
        np.float64)

    # x(2, 640) 躺下的长方形 ->  reshaped_x(1280) -> x_train_raw(1280) -> x_train_scaled_raw(1280) ->
    # x_train_smote_raw(640, 2) 站着的长方体 smote 可能会增多 [batch, time, channels]
    # 从 data time channel 2 data channel time
    # 给数据集打包 同时将数据shape从(a, 640, 2) 变成 (a, 2, 640)
    train_dataset = TensorDataset(torch.tensor(x_train).permute(0, 2, 1), torch.tensor(y_train))
    valid_dataset = TensorDataset(torch.tensor(x_valid).permute(0, 2, 1), torch.tensor(y_valid))
    test_dataset = TensorDataset(torch.tensor(x_test).permute(0, 2, 1), torch.tensor(y_test))
    # train_dataset = TensorDataset(torch.tensor(x_train), torch.tensor(y_train))
    # valid_dataset = TensorDataset(torch.tensor(x_valid), torch.tensor(y_valid))
    # test_dataset = TensorDataset(torch.tensor(x_test), torch.tensor(y_test))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=1)

    return train_loader, valid_loader, test_loader


# data - EEG DS for MIBCI C4 L R B N C3
def MIBCIEEGdataloader(path: string,
                       channel: string,
                       batch_size: int,
                       random_state: int):
    channels = Utils.combinations[channel]

    subjects = [n for n in np.arange(1, 10)]
    # Load data
    x, y = Utils.load(channels, subjects, base_path=path)
    le = LabelEncoder()
    y = le.fit_transform(y)

    reshaped_x = x.reshape(x.shape[0], x.shape[1] * x.shape[2])
    # Grap a test set
    x_train_raw, x_valid_test_raw, y_train, y_valid_test_raw = train_test_split(reshaped_x,
                                                                                y,
                                                                                stratify=y,
                                                                                test_size=0.20,
                                                                                random_state=random_state)
    x_train_scaled_raw = minmax_scale(x_train_raw, axis=1)
    x_test_valid_scaled_raw = minmax_scale(x_valid_test_raw, axis=1)

    x_valid_raw, x_test_raw, y_valid, y_test = train_test_split(x_test_valid_scaled_raw,
                                                                y_valid_test_raw,
                                                                stratify=y_valid_test_raw,
                                                                test_size=0.50,
                                                                random_state=random_state)
    x_valid = x_valid_raw.reshape(x_valid_raw.shape[0], int(x_valid_raw.shape[1] / 2), 2).astype(np.float64)
    x_test = x_test_raw.reshape(x_test_raw.shape[0], int(x_test_raw.shape[1] / 2), 2).astype(np.float64)
    x_train = x_train_scaled_raw.reshape(x_train_scaled_raw.shape[0], int(x_train_scaled_raw.shape[1] / 2), 2).astype(
        np.float64)

    # 给数据集打包 同时将数据shape从(a, 640, 2) 变成 (a, 2, 640)
    train_dataset = TensorDataset(torch.tensor(x_train).permute(0, 2, 1), torch.tensor(y_train))
    valid_dataset = TensorDataset(torch.tensor(x_valid).permute(0, 2, 1), torch.tensor(y_valid))
    test_dataset = TensorDataset(torch.tensor(x_test).permute(0, 2, 1), torch.tensor(y_test))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)

    return train_loader, valid_loader, test_loader


def MIBCICIV2Adataloader(path: string,
                         channel: string,
                         batch_size: int,
                         random_state: int):
    channels = Utils.combinations[channel]

    subjects = [n for n in np.arange(1, 10)]
    # Load data
    x, y = Utils.load(channels, subjects, base_path=path)

    reshaped_x = x.reshape(x.shape[0], x.shape[1] * x.shape[2])
    # Grap a test set
    x_train_raw, x_valid_test_raw, y_train, y_valid_test_raw = train_test_split(reshaped_x,
                                                                                y,
                                                                                stratify=y,
                                                                                test_size=0.20,
                                                                                random_state=random_state)
    x_train_scaled_raw = minmax_scale(x_train_raw, axis=1)
    x_test_valid_scaled_raw = minmax_scale(x_valid_test_raw, axis=1)

    x_valid_raw, x_test_raw, y_valid, y_test = train_test_split(x_test_valid_scaled_raw,
                                                                y_valid_test_raw,
                                                                stratify=y_valid_test_raw,
                                                                test_size=0.50,
                                                                random_state=random_state)
    x_valid = x_valid_raw.reshape(x_valid_raw.shape[0], int(x_valid_raw.shape[1] / 2), 2).astype(np.float64)
    x_test = x_test_raw.reshape(x_test_raw.shape[0], int(x_test_raw.shape[1] / 2), 2).astype(np.float64)
    x_train = x_train_scaled_raw.reshape(x_train_scaled_raw.shape[0], int(x_train_scaled_raw.shape[1] / 2), 2).astype(
        np.float64)

    # 给数据集打包 同时将数据shape从(a, 640, 2) 变成 (a, 2, 640)
    train_dataset = TensorDataset(torch.tensor(x_train).permute(0, 2, 1), torch.tensor(y_train))
    valid_dataset = TensorDataset(torch.tensor(x_valid).permute(0, 2, 1), torch.tensor(y_valid))
    test_dataset = TensorDataset(torch.tensor(x_test).permute(0, 2, 1), torch.tensor(y_test))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True)

    return train_loader, valid_loader, test_loader


if __name__ == '__main__':
    MIEEGdataloader(path='D:\\rfd\\Project\\OwnProject\\dataset\\paper',
                    achannel='a',
                    augment=True,
                    batch_size=10,
                    if_all_channel=False,
                    k_neighbors=5,
                    random_state=43)
    print(True)
