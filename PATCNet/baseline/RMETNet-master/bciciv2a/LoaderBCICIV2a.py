import string
import numpy as np
from bciciv2a.general_processor_BCICIV import Utils
from bciciv2a.general_processor_BCICIV_mat import Utils as Utilsmat
from bciciv2a.general_processor_BCICIV_mat_TE import Utils as UtilsmatTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import minmax_scale
import torch
from torch.utils.data import DataLoader, TensorDataset
from scipy.signal import firwin, lfilter, filtfilt, butter, cheby2
from tools.Rieman import riemannian_alignment
from tools.Rieman import compute_covariance_matrix

import torch
from torch.utils.data import Dataset, DataLoader

class EEGDataset(Dataset):
    def __init__(self, raw_data, riemann_data, labels):
        """
        raw_data: 原始 EEG 数据，形状为 (n_samples, channels, samples)
        riemann_data: 黎曼几何特征，形状为 (n_samples, channels, channels)
        labels: 样本标签，形状为 (n_samples,)
        """
        self.raw_data = raw_data
        self.riemann_data = riemann_data
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        raw = self.raw_data[idx]
        riemann = self.riemann_data[idx]
        label = self.labels[idx]
        return torch.tensor(raw, dtype=torch.float32), \
               torch.tensor(riemann, dtype=torch.float32), \
               torch.tensor(label, dtype=torch.long)

def BCICIV2Adataloader(path: string,
                       batch_size: int,
                       random_state: int,
                       asubject: int):
    subjects = [asubject]
    # Load data
    x, y = Utils.load(subjects, base_path=path)
    reshaped_x = x.reshape(x.shape[0], x.shape[1] * x.shape[2])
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


def BCICIV2Amatdataloader(path: string,
                          batch_size: int,
                          random_state: int,
                          asubject: int,
                          mix: bool,
                          all2: bool,
                          aug: int,
                          allchannel: bool):
    # channels = Utils.combinations[channel]

    if not allchannel:
        path += '\\selected\\'
        csize = 16
    else:
        csize = 22
    subjects = [asubject]

    # Load data
    if mix and not all2:  # TE融合但是人不融合
        x, y = Utilsmat.loadLOSO(subjects=subjects, base_path=path)
        reshaped_x = x.reshape(x.shape[0], x.shape[1] * x.shape[2])
        x_train_raw, x_valid_test_raw, y_train, y_test = train_test_split(reshaped_x,
                                                                          y,
                                                                          stratify=y,
                                                                          test_size=0.20,
                                                                          random_state=random_state)
        x_train_scaled_raw = minmax_scale(x_train_raw, axis=1)
        x_test_valid_scaled_raw = minmax_scale(x_valid_test_raw, axis=1)
    else:
        x, y = Utilsmat.loadALL(base_path=path)
        reshaped_x = x.reshape(x.shape[0], x.shape[1] * x.shape[2])
        x_train_raw, x_valid_test_raw, y_train, y_test = train_test_split(reshaped_x,
                                                                          y,
                                                                          stratify=y,
                                                                          test_size=0.20,
                                                                          random_state=random_state)
        x_train_scaled_raw = minmax_scale(x_train_raw, axis=1)
        x_test_valid_scaled_raw = minmax_scale(x_valid_test_raw, axis=1)
    print('count classes = {}'.format(np.unique(y_train, return_counts=True)[1]))
    x_valid_raw, x_test_raw, y_valid, y_test = train_test_split(x_test_valid_scaled_raw,
                                                                y_test,
                                                                stratify=y_test,
                                                                test_size=0.50,
                                                                random_state=random_state)
    x_valid = x_valid_raw.reshape(x_valid_raw.shape[0], int(x_valid_raw.shape[1] / csize), csize).astype(np.float64)
    x_test = x_test_raw.reshape(x_test_raw.shape[0], int(x_test_raw.shape[1] / csize), csize).astype(np.float64)
    x_train = x_train_scaled_raw.reshape(x_train_scaled_raw.shape[0], int(x_train_scaled_raw.shape[1] / csize),
                                         csize).astype(
        np.float64)
    print("loadata success")
    # Grap a test set
    # 给数据集打包 同时将数据shape从(a, sample, channel) 变成 (a, channel, sample)
    train_dataset = TensorDataset(torch.tensor(x_train).permute(0, 2, 1), torch.tensor(y_train))
    valid_dataset = TensorDataset(torch.tensor(x_valid).permute(0, 2, 1), torch.tensor(y_valid))
    test_dataset = TensorDataset(torch.tensor(x_test).permute(0, 2, 1), torch.tensor(y_test))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)

    return train_loader, valid_loader, test_loader


def BCICIV2Amatdataloader2D(path: string,
                            batch_size: int,
                            random_state: int,
                            asubject: int,
                            mix: int,  # 1
                            lesschans: int):  # 0
    torch.manual_seed(random_state)
    np.random.seed(random_state)
    if lesschans == 0:
        pass
    elif lesschans == 1:
        pass
    else:
        pass
    # vector = np.vectorize(np.int_)
    subjects = [asubject]

    # TE融合
    if mix == 0:
        reshaped_x, y_train_valid_raw = Utilsmat.loadLOSO(subjects=subjects, base_path=path)
        x_train_raw, x_test_raw, y_train_valid_raw, y_test_raw = train_test_split(reshaped_x,
                                                                                  y_train_valid_raw,
                                                                                  stratify=y_train_valid_raw,
                                                                                  test_size=0.20,
                                                                                  random_state=random_state)
        x_train_valid_raw = x_train_raw
    # TE 不融合
    elif mix == 1:
        # xtrain原始     原始y train      原始x test   原始y test
        x_train_valid_raw, y_train_valid_raw, x_test_raw, y_test_raw = UtilsmatTE.loadLOSO(
            subjects=subjects,
            base_path=path)
    # LOSO
    elif mix == 2:
        x_train_valid_raw, y_train_valid_raw, x_test_raw, y_test_raw = UtilsmatTE.loadTrueLOSO(subjects=subjects,
                                                                                               base_path=path)
    else:
        y_test_raw = []
        y_train_valid_raw = []
        x_test_raw = []
        x_train_valid_raw = []
    x_train_raw, x_valid_raw, y_train, y_valid = train_test_split(x_train_valid_raw,
                                                                  y_train_valid_raw,
                                                                  stratify=y_train_valid_raw,
                                                                  test_size=0.2,
                                                                  random_state=random_state)
    x_valid = x_valid_raw
    x_test = x_test_raw
    x_train = x_train_raw
    if np.min(y_train) == 1:
        y_train = y_train - 1
    if np.min(y_valid) == 1:
        y_valid = y_valid - 1
    if np.min(y_test_raw) == 1:
        y_test_raw = y_test_raw - 1
    trainlen = len(x_train)
    xtv = np.concatenate((x_train, x_valid), axis=0)
    ytv = np.concatenate((y_train, y_valid), axis=0)
    fc = 250  # sampling rate
    Wl, Wh = 4, 40  # pass band
    Wn = [Wl * 2 / fc, Wh * 2 / fc]
    b, a = cheby2(6, 60, Wn)

    for j in range(288):
        xtv[j, :, :] = filtfilt(b, a, xtv[j, :, :], axis=2)
        x_test[j, :, :] = filtfilt(b, a, x_test[j, :, :], axis=2)

    target_mean = np.mean(xtv)
    target_std = np.std(xtv)
    xtv = (xtv - target_mean) / target_std
    x_test = (x_test - target_mean) / target_std
    if len(xtv.shape) == 3:
        xtv = np.expand_dims(xtv, axis=1)
        x_test = np.expand_dims(x_test, axis=1)
    if len(x_train_valid_raw.shape) == 3:
        x_train_valid_raw = np.expand_dims(x_train_valid_raw, axis=1)
        x_test_raw = np.expand_dims(x_test_raw, axis=1)
    x_train, x_valid = xtv[:trainlen], xtv[trainlen:]
    y_train, y_valid = ytv[:trainlen], ytv[trainlen:]
    # 数据原处理
    Xtrain = x_train_valid_raw
    Ytrain = y_train_valid_raw
    Xtest = x_test_raw
    Ytest = y_test_raw

    train_dataset = TensorDataset(torch.tensor(x_train), torch.tensor(y_train))
    valid_dataset = TensorDataset(torch.tensor(x_valid), torch.tensor(y_valid))
    test_dataset = TensorDataset(torch.tensor(x_test), torch.tensor(y_test_raw))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)

    return train_loader, valid_loader, test_loader, Xtrain, Xtest, Ytrain, Ytest


def BCICIV2Amatdata(path: string,
                    random_state: int,
                    asubject: int,
                    mix: int,
                    ifrieman: int):  # 0
    torch.manual_seed(random_state)
    np.random.seed(random_state)

    # vector = np.vectorize(np.int_)
    subjects = [asubject]

    # TE融合
    if mix == 0:
        reshaped_x, y_train_valid_raw = Utilsmat.loadLOSO(subjects=subjects, base_path=path)
        x_train_raw, x_test_raw, y_train_valid_raw, y_test_raw = train_test_split(reshaped_x,
                                                                                  y_train_valid_raw,
                                                                                  stratify=y_train_valid_raw,
                                                                                  test_size=0.20,
                                                                                  random_state=random_state)
        x_train_valid_raw = x_train_raw
    # TE 不融合
    elif mix == 1:
        # xtrain原始     原始y train      原始x test   原始y test
        x_train_valid_raw, y_train_valid_raw, x_test_raw, y_test_raw = UtilsmatTE.loadLOSO(
            subjects=subjects,
            base_path=path)
    # LOSO
    elif mix == 2:
        x_train_valid_raw, y_train_valid_raw, x_test_raw, y_test_raw = UtilsmatTE.loadTrueLOSO(subjects=subjects,
                                                                                               base_path=path)
    else:
        y_test_raw = []
        y_train_valid_raw = []
        x_test_raw = []
        x_train_valid_raw = []
    x_train_raw, x_valid_raw, y_train, y_valid = train_test_split(x_train_valid_raw,
                                                                  y_train_valid_raw,
                                                                  stratify=y_train_valid_raw,
                                                                  test_size=0.2,
                                                                  random_state=random_state)
    x_valid = x_valid_raw
    x_test = x_test_raw
    x_train = x_train_raw
    if np.min(y_train) == 1:
        y_train = y_train - 1
    if np.min(y_valid) == 1:
        y_valid = y_valid - 1
    if np.min(y_test_raw) == 1:
        y_test_raw = y_test_raw - 1
    trainlen = len(x_train)
    xtv = np.concatenate((x_train, x_valid), axis=0)
    ytv = np.concatenate((y_train, y_valid), axis=0)
    source_ali = 0
    target_ali = 0
    if ifrieman:
        source = compute_covariance_matrix(xtv)
        target = compute_covariance_matrix(x_test)
        source_ali, target_ali = riemannian_alignment(source, target)
    # xxtvt = np.concatenate((xtv, x_test), axis=0)
    target_mean = np.mean(xtv)
    target_std = np.std(xtv)
    xtv = (xtv - target_mean) / target_std
    # xtv = bandpass_cnt(xtv, 4, 40, 250)
    xtv = np.expand_dims(xtv, axis=1)
    x_test = (x_test - target_mean) / target_std
    x_test = np.expand_dims(x_test, axis=1)
    x_train, x_valid = xtv[:trainlen], xtv[trainlen:]
    source_train, source_valid = source_ali[:trainlen], source_ali[trainlen:]
    y_train, y_valid = ytv[:trainlen], ytv[trainlen:]
    # 数据原处理
    Xtrain = x_train_valid_raw
    Ytrain = y_train_valid_raw
    Xtest = x_test_raw
    Ytest = y_test_raw
    # Ytest = y_test_raw

    return x_train, y_train, x_valid, y_valid, x_test, Ytest, Xtrain, Xtest, Ytrain, Ytest, source_train, source_valid, target_ali,

def bandpass_cnt(data, low_cut_hz, high_cut_hz, fs, filt_order=200, zero_phase=False):
    # nyq_freq = 0.5 * fs
    # low = low_cut_hz / nyq_freq
    # high = high_cut_hz / nyq_freq

    # win = firwin(filt_order, [low, high], window='blackman', ass_zero='bandpass')
    win = firwin(filt_order, [low_cut_hz, high_cut_hz], window='blackman', fs=fs, pass_zero='bandpass')

    data_bandpassed = lfilter(win, 1, data)
    if zero_phase:
        data_bandpassed = filtfilt(win, 1, data)
    return data_bandpassed

def interaug(batch_size, timg, label):
    timg = timg.cpu()
    label = label.cpu()
    aug_data = []
    aug_label = []
    for cls4aug in range(4):
        cls_idx = np.where(label == cls4aug)
        tmp_data = timg[cls_idx]
        tmp_label = label[cls_idx]
        tmp_aug_data = np.zeros((len(tmp_data), 1, 22, 1000))
        for ri in range(len(tmp_data)):
            for rj in range(8):
                rand_idx = np.random.randint(0, tmp_data.shape[0], 8)
                tmp_aug_data[ri, :, :, rj * 125:(rj + 1) * 125] = tmp_data[rand_idx[rj], :, :,
                                                                  rj * 125:(rj + 1) * 125]
        aug_data.append(tmp_aug_data)
        aug_label.append(tmp_label)
    aug_data = np.concatenate(aug_data)
    aug_label = np.concatenate(aug_label)
    aug_shuffle = np.random.permutation(len(aug_data))
    aug_data = aug_data[aug_shuffle, :, :]
    aug_label = aug_label[aug_shuffle]

    aug_data = torch.from_numpy(aug_data)
    aug_data = aug_data.float()
    aug_label = torch.from_numpy(aug_label)
    aug_label = aug_label.long()
    return aug_data, aug_label


if __name__ == "__main__":
    pass
    # load_data(data_path='R:\\DATABASE\\BCIeegdata\\BCI_IV_2a\\', subject=1, training=True)
    # fs = 250
    # train_loader, valid_loader, test_loader =
    # MIBCICIV2Adataloader(path='..\\dataset\\BCICIV2a\\processed\\', batch_size=10, random_state=42, asubject=1)
