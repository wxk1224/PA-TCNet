import math
import numpy as np
import os
import torch
from mne.io import concatenate_raws
from mne.epochs import Epochs
import mne
from typing import List
from sklearn.preprocessing import StandardScaler
from mne.io import BaseRaw
import scipy.io as sio
from scipy.interpolate import interp1d
from sklearn.preprocessing import minmax_scale


class Utils:
    @staticmethod
    def load_data(path, subject, Augmentation, lesschans):
        if lesschans == 0:
            selectchans = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
        elif lesschans == 1:
            selectchans = [1, 2, 4, 5,
                           6, 7, 8, 10,
                           11, 12, 13, 14,
                           16, 17, 18, 20]
        else:
            selectchans = [7, 11]
        # Define dataset parameters
        step = 125  # step of data aug
        # times of data aug should be cal by the step and range of data
        std = 0.1
        fs = 250  # sampling rate
        t1 = int(2 * fs)
        # t2 = int(6.5 * fs)  # end time_point 1625
        t7 = int(550)
        t8 = int(2 * fs)
        T1 = 1000  # length of the MI trial (samples or time_points)
        # Load and split the dataset into training and testing
        X_train, Y_train = Utils.get_data(path, subject, training=True, lesschans=lesschans, selectchans=selectchans)
        X_test, Y_test = Utils.get_data(path, subject, training=False, lesschans=lesschans, selectchans=selectchans)

        if Augmentation == 0:
            Xr, Yr = Utils.Slide(X_train, Y_train, t1, T1)
            Xe, Ye = Utils.Slide(X_test, Y_test, t1, T1)
            return Xr, Yr, Xe, Ye
        elif Augmentation == 1:  # step = 0.5*250 = 125
            Xr, Yr = Utils.Slide(X_train, Y_train, t1, T1)
            Xe, Ye = Utils.Slide(X_test, Y_test, t1, T1)

            for i in range(t7, t7+200, 50):
                Xrt, Yrt = Utils.Slide(X_train, Y_train, i, T1)
                Xet, Yet = Utils.Slide(X_test, Y_test, i, T1)
                # Xret = np.concatenate([Xrt, Xet], axis=0)
                # Yret = np.concatenate([Yrt, Yet], axis=0)
                Xr = np.concatenate([Xr, Xrt], axis=0)
                Xe = np.concatenate([Xe, Xet], axis=0)
                Yr = np.concatenate([Yr, Yrt], axis=0)
                Ye = np.concatenate([Ye, Yet], axis=0)

            # Yre = (Yre - 1).astype(int)
            return Xr, Yr, Xe, Ye
        elif Augmentation == 2:
            Xr, Yr = Utils.Slide(X_train, Y_train, t1, T1)
            Xe, Ye = Utils.Slide(X_test, Y_test, t1, T1)
            # X = np.concatenate([X1, X2], axis=0)
            # Y = np.concatenate([Y1, Y2], axis=0)

            Xrg, Yrg = Utils.AugmentGauss(Xr, Yr, std=std)
            Xeg, Yeg = Utils.AugmentGauss(Xe, Ye, std=std)
            return Xrg, Yrg, Xeg, Yeg

        elif Augmentation == 3:  # interp1d数据增强
            xr, yr = Utils.Slide(X_train, Y_train, t8, T1)  # 1000 -> 1050
            xe, ye = Utils.Slide(X_test, Y_test, t8, T1)

            reshaped_xr = xr.reshape(xr.shape[0], xr.shape[1] * xr.shape[2])
            reshaped_xe = xe.reshape(xe.shape[0], xe.shape[1] * xe.shape[2])
            x_train_raw, x_valid_test_raw, y_train, y_test = reshaped_xr, reshaped_xe, yr, ye
            x_train = x_train_raw
            x_valid_test = x_valid_test_raw

            print("loadata success")
            # 从这开始进行增强 只对x_train进行增强
            t = x_train.transpose(0, 2, 1)
            x_valid_test_1 = x_valid_test.transpose(0, 2, 1)
            new_t = np.zeros((t.shape[0], t.shape[1], int(t.shape[2] + 50)))
            new_t[:, :, :1000] = t
            size0 = t.shape[0]
            size1 = t.shape[1]
            lenn = t.shape[2]
            for i in range(size0):
                for j in range(size1):
                    xij = np.linspace(0, lenn, lenn)
                    yij = t[i][j]
                    f = interp1d(xij, yij, kind="cubic")
                    xij_new = np.linspace(0, 1000, 1050)
                    if np.min(xij_new) < np.min(xij) or np.max(xij_new) > np.max(xij):
                        raise ValueError("输入的 xij_new 中有一个值超出了插值范围。")
                    yij_new = f(xij_new)
                    new_t[i][j] = yij_new
            new_t1 = Utils.OnlySlide(new_t, 0, T1)
            y1 = y_train
            for i in range(10, 50, 10):
                new_ts = Utils.OnlySlide(new_t, i, T1)
                new_t1 = np.concatenate([new_t1, new_ts], axis=0)
                y1 = np.concatenate([y1, y_train], axis=0)
            # x_train1 = new_t1.transpose(0, 2, 1)
            # 给数据集打包 同时将数据shape从(a, sample, channel) 变成 (a, channel, sample)
            print("interp1d aug success")
            return new_t1, y1, x_valid_test_1, y_test

    @staticmethod
    def euclidean_alignment(data):
        # Step 1: Calculate the mean signal for each time point
        mean_signal = np.mean(data, axis=1)  # Shape: (100, 1000)

        # Step 2: Calculate the Euclidean norm for each time point
        euclidean_norms = np.linalg.norm(data, axis=1)  # Shape: (100, 1000)

        # Step 3: Find the channel with the highest correlation with the mean signal
        correlations = np.corrcoef(mean_signal, rowvar=False)  # Shape: (1000, 1000)
        reference_channel_index = np.argmax(correlations[0])

        # Step 4: Calculate the time delay for each channel relative to the reference channel
        time_delays = np.zeros(data.shape[0])  # Shape: (100,)
        for i in range(data.shape[0]):
            cross_correlation = np.correlate(data[i, :, :], mean_signal[reference_channel_index, :])
            time_delays[i] = np.argmax(cross_correlation) - (data.shape[2] - 1)

        # Step 5: Adjust the signals for each channel based on the time delays
        aligned_data = np.zeros(data.shape)
        for i in range(data.shape[0]):
            aligned_data[i, :, :] = np.roll(data[i, :, :], int(time_delays[i]), axis=1)

        return aligned_data

    @staticmethod
    def standardize_data(X_train, X_test, channels):
        # X_train & X_test :[Trials, MI-tasks, Channels, Time points]
        for j in range(channels):
            scaler = StandardScaler()
            scaler.fit(X_train[:, 0, j, :])
            X_train[:, 0, j, :] = scaler.transform(X_train[:, 0, j, :])
            X_test[:, 0, j, :] = scaler.transform(X_test[:, 0, j, :])

        return X_train, X_test

    @staticmethod
    def get_data(data_path, subject, training, lesschans, selectchans):

        n_channels = len(selectchans)
        n_tests = 6 * 48
        window_Length = 7 * 250
        class_return = np.zeros(n_tests)
        data_return = np.zeros((n_tests, n_channels, window_Length))
        no_valid_trial = 0
        if training:
            a = sio.loadmat(data_path + 'A0' + str(subject) + 'T.mat')
        else:
            a = sio.loadmat(data_path + 'A0' + str(subject) + 'E.mat')
        a_data = a['data']  # 这里有九个run 前三个是EOG 只有后6个是EEG
        for ii in range(0, a_data.size):
            a_data_i = a_data[0, ii]
            a_data_ii = [a_data_i[0, 0]]
            a_data_iii = a_data_ii[0]
            a_X = a_data_iii[0]
            a_trial = a_data_iii[1]  # 实例的个数
            a_y = a_data_iii[2]
            for trial in range(0, a_trial.size):
                if lesschans == 0:  # 全选通道
                    data_return[no_valid_trial, :, :] = np.transpose(
                        a_X[int(a_trial[trial]):(int(a_trial[trial]) + window_Length), :22])
                elif lesschans == 1:  # 排除中间
                    b = a_X[int(a_trial[trial]):(int(a_trial[trial]) + window_Length)].take(selectchans, 1)
                    data_return[no_valid_trial, :, :] = np.transpose(b)
                else:  # 只选择C3C4
                    b = a_X[int(a_trial[trial]):(int(a_trial[trial]) + window_Length)].take(selectchans, 1)
                    data_return[no_valid_trial, :, :] = np.transpose(b)
                class_return[no_valid_trial] = int(a_y[trial])
                no_valid_trial += 1

        return data_return[0:no_valid_trial, :, :], class_return[0:no_valid_trial]

    # 从眼电数据提取出Base类

    @staticmethod
    def concatenate_runs(list_runs: List[List[BaseRaw]]) -> List[BaseRaw]:
        """
        Concatenate a list of runs
        :param list_runs: List[List[BaseRaw]],  list of raw
        :return: List[BaseRaw], list of concatenated raw
        """
        raw_conc_list = []
        for subj in list_runs:
            raw_conc = concatenate_raws(subj)
            raw_conc_list.append(raw_conc)
        return raw_conc_list

    @staticmethod
    def epoch(raw: BaseRaw, tmin: int = 0, tmax: int = 7):
        """
        Split the original BaseRaw into numpy epochs
        :param raw: List[BaseRaw]
        :param tmin: int, Onset
        :param tmax: int, Offset
        :return: np.ndarray (Raw eeg datas in numpy format) List (a List of strings)
        """
        xs = list()
        ys = list()
        event_id = dict(L=1, R=2, F=3, T=4)
        tmin, tmax = tmin, tmax
        events, _ = mne.events_from_annotations(raw, event_id=event_id)

        picks = mne.pick_types(raw.info, meg=False, eeg=True, stim=False, eog=False,
                               exclude='bads')
        epochs = Epochs(raw, events, event_id, tmin, tmax, proj=True, picks=picks,
                        baseline=None, preload=True)

        y = list()
        for index, data in enumerate(epochs):
            y.append(epochs[index]._name)

        xs.append(np.array([epoch for epoch in epochs]))
        ys.append(y)

        return np.concatenate(tuple(xs), axis=0), [item for sublist in ys for item in sublist]

    @staticmethod
    def load_sub_by_sub(subjects, data_path, name_sub):
        xrs = list()
        yrs = list()
        for sub in subjects:
            xrs.append(np.load(os.path.join(data_path, "x" + name_sub + str(sub) + ".npy")))
            yrs.append(np.load(os.path.join(data_path, "y" + name_sub + str(sub) + ".npy")))
        return xrs, yrs

    @staticmethod
    def load_sub_aug3(subjects, data_path, name_sub):
        xs = list()
        ys = list()
        for sub in subjects:
            xs.append(np.load(os.path.join(data_path, "x" + name_sub + "_" + str(sub) + ".npy")))
            ys.append(np.load(os.path.join(data_path, "y" + name_sub + "_" + str(sub) + ".npy")))
        return xs, ys

    @staticmethod
    def load_sub_mix2(subjects, data_path, name_sub):
        xs = list()
        ys = list()
        for sub in subjects:
            xs.append(np.load(os.path.join(data_path, "x" + name_sub + "_" + str(sub) + ".npy")))
            ys.append(np.load(os.path.join(data_path, "y" + name_sub + "_" + str(sub) + ".npy")))
        return xs, ys

    @staticmethod
    def load_by_tt(subjects, data_path):
        xtrain = list()
        ytrain = list()
        xtest = list()
        ytest = list()
        for sub in subjects:
            xtrain.append(np.load(os.path.join(data_path, "x" + "_train_" + str(sub) + ".npy")))
            ytrain.append(np.load(os.path.join(data_path, "y" + "_train_" + str(sub) + ".npy")))
            xtest.append(np.load(os.path.join(data_path, "x" + "_test_" + str(sub) + ".npy")))
            ytest.append(np.load(os.path.join(data_path, "y" + "_test_" + str(sub) + ".npy")))
        return xtrain, ytrain, xtest, ytest

    @staticmethod
    def load_all(data_path):
        x = np.load(os.path.join(data_path, "x_all" + ".npy"))
        y = np.load(os.path.join(data_path, "y_all" + ".npy"))
        return x, y

    @staticmethod
    def load_all3(data_path):
        xtrain = np.load(os.path.join(data_path, "x_all_train" + ".npy"))
        xvt = np.load(os.path.join(data_path, "x_all_vt" + ".npy"))
        ytrain = np.load(os.path.join(data_path, "y_all_train" + ".npy"))
        yvt = np.load(os.path.join(data_path, "y_all_vt" + ".npy"))
        return xtrain, ytrain, xvt, yvt

    @staticmethod
    def scale_sub_by_sub(xs, ys):
        for sub_x, sub_y, sub_index in zip(xs, ys, range(len(xs))):
            for sample_index, x_data in zip(range(sub_x.shape[0]), sub_x):
                xs[sub_index][sample_index] = minmax_scale(x_data, axis=1)

        return xs, ys

    @staticmethod
    def train_test_split(x, y, perc):
        from numpy.random import default_rng
        rng = default_rng()
        test_x = list()
        train_x = list()
        train_y = list()
        test_y = list()
        for sub_x, sub_y in zip(x, y):
            how_many = int(len(sub_x) * perc)
            indexes = np.arange(0, len(sub_x))
            choices = rng.choice(indexes, how_many, replace=False)
            for sample_x, sample_y, index in zip(sub_x, sub_y, range(len(sub_x))):
                if index in choices:
                    test_x.append(sub_x[index])
                    test_y.append(sub_y[index])
                else:
                    train_x.append(sub_x[index])
                    train_y.append(sub_y[index])
        return np.dstack(tuple(train_x)), np.dstack(tuple(test_x)), np.array(train_y), np.array(test_y)

    @staticmethod
    def loadLOSO(subjects, base_path):
        sub_name1 = "_pd_train"
        sub_name2 = "_pd_vt"
        xtrain, ytrain = Utils.load_sub_aug3(subjects, base_path, name_sub=sub_name1)
        xt, yt = Utils.load_sub_aug3(subjects, base_path, name_sub=sub_name2)
        return np.concatenate(xtrain), np.concatenate(ytrain), np.concatenate(xt), np.concatenate(yt)

    @staticmethod
    def loadTrueLOSO(subjects, base_path):
        sub_name1 = "_pd_train"
        sub_name2 = "_pd_vt"
        xtrain, ytrain = Utils.load_sub_mix2(subjects, base_path, name_sub=sub_name1)
        xvt, yvt = Utils.load_sub_mix2(subjects, base_path, name_sub=sub_name2)
        return np.concatenate(xtrain), np.concatenate(ytrain), np.concatenate(xvt), np.concatenate(yvt)

    @staticmethod
    def loadALL(base_path):
        xtrain, ytrain, xvt, yvt = Utils.load_all3(base_path)
        return xtrain, ytrain, xvt, yvt

    @staticmethod
    # 给定原始x原始y进行划分
    def Slide(xori, yori, start, interval):
        x = xori
        y = yori
        t1 = int(start)
        t2 = t1 + int(interval)
        T1 = int(interval)
        if len(x.shape) == 3:
            N_tr, N_ch, _ = x.shape
            X = x[:, :, t1:t2]
            # X = X1.reshape(N_tr, N_ch, T1)
        else:
            N_tr, _, N_ch, _ = x.shape
            X = x[:, :, :, t1:t2].reshape(N_tr, 1, N_ch, T1)
        Y = (y - 1).astype(int)
        return X, Y

    @staticmethod
    # 只是给定x进行划分
    def OnlySlide(xori, start, interval):
        x = xori
        t1 = int(start)
        t2 = t1 + int(interval)
        T1 = int(interval)
        N_tr, N_ch, _ = x.shape
        X = x[:, :, t1:t2].reshape(N_tr, N_ch, T1)
        # X = x[:, :, t1:t2].reshape(-1, N_ch, T1)

        return X

    @staticmethod
    def AugmentSlideWindow2(xori, yori, start, interval, bias):
        x = xori
        y = yori
        t1 = int(start)
        t2 = t1 + int(interval)
        t3 = t1 - int(bias)
        t4 = t2 - int(bias)
        t5 = t1 + int(bias)
        t6 = t2 + int(bias)
        T1 = int(interval)
        N_tr, N_ch, _ = x.shape
        X1 = x[:, :, t1:t2].reshape(N_tr, N_ch, T1)
        X2 = x[:, :, t3:t4].reshape(N_tr, N_ch, T1)
        X3 = x[:, :, t5:t6].reshape(N_tr, N_ch, T1)
        Yt1 = y
        # Yt2 = Y2
        X1 = np.concatenate([X1, X2], axis=0)
        Y1 = np.concatenate([y, Yt1], axis=0)
        X1 = np.concatenate([X1, X3], axis=0)
        Y1 = np.concatenate([Y1, Yt1], axis=0)
        Y = (Y1 - 1).astype(int)
        return X1, Y


if __name__ == "__main__":
    pass
