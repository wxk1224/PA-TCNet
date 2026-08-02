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
import braindecode.augmentation.functional as daf
from scipy.interpolate import interp1d
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import minmax_scale

#  channela for BCICIV2a mat file
channela = ["Nz", "Fpz", "Fp1", "Fp2",
            "F7", "F3", "Fz", "F4", "F8",
            "T3", "C3", "Cz", "C4", "T4",
            "T5", "P3", "Pz", "P4", "T6",
            "O1", "Oz", "O2", "Iz"]
#  channelb for BCICIV2b
channelb = ["C3", "Cz", "C4"]

alltrails = False

class Utils:
    @staticmethod
    def load_data_LOSO(data_path, subject, method=0):
        X_train, y_train = [], []
        X_test, y_test = [], []
        for sub in range(1, 10):
            path = data_path + '/'
            X1, y1 = Utils.get_data(data_path=path, subject=sub, training=True)
            X2, y2 = Utils.get_data(data_path=path, subject=sub, training=False)
            X = np.concatenate((X1, X2), axis=0)
            y = np.concatenate((y1, y2), axis=0)

            if sub == subject:
                X_test = X
                y_test = y
            elif X_train == []:
                X_train = X
                y_train = y
            else:
                X_train = np.concatenate((X_train, X), axis=0)
                y_train = np.concatenate((y_train, y), axis=0)

        return X_train, y_train, X_test, y_test

    @staticmethod
    def load_data(path, subject, Augmentation, addBase, premethod=0):
        # Define dataset parameters
        step = 125  # step of data aug
        # times of data aug should be cal by the step and range of data
        std = 0.1
        fs = 250  # sampling rate
        t1 = int(3 * fs)  # start time_point 750
        # t2 = int(6.5 * fs)  # end time_point 1625
        t7 = int(740)
        t8 = int(2 * fs)
        T1 = 1000  # length of the MI trial (samples or time_points)
        # 这里其他类都是1000, base类也得是4s
        # Load and split the dataset into training and testing
        X_train, Y_train = Utils.get_data(path, subject, training=True)
        X_test, Y_test = Utils.get_data(path, subject, training=False)

        # Base类
        Xbr, Ybr = Utils.get_base_data(path, subject, training=True)
        Xbe, Ybe = Utils.get_base_data(path, subject, training=False)
        Xb = np.concatenate((Xbe, Xbr), axis=0)
        Yb = np.concatenate((Ybe, Ybr), axis=0)

        # 增强了的Base类
        Xbra, Ybra = Utils.get_base_data_aug(path, subject, training=True)
        Xbea, Ybea = Utils.get_base_data_aug(path, subject, training=False)
        Xba = np.concatenate((Xbea, Xbra), axis=0)
        Yba = np.concatenate((Ybea, Ybra), axis=0)

        if Augmentation == 0:
            X1, Y1 = Utils.Slide(X_train, Y_train, t1, T1)
            X2, Y2 = Utils.Slide(X_test, Y_test, t1, T1)
            X = np.concatenate((X1, X2), axis=0)
            Y = np.concatenate((Y1, Y2), axis=0)
            if addBase:
                X = np.concatenate((X, Xb), axis=0)
                Y = np.concatenate((Y, Yb), axis=0)
            return X, Y
        elif Augmentation == 1:  # step = 0.5*250 = 125
            Xr, Yr = Utils.Slide(X_train, Y_train, t1 - step, T1)
            Xe, Ye = Utils.Slide(X_test, Y_test, t1 - step, T1)
            Xre = np.concatenate([Xr, Xe], axis=0)
            Yre = np.concatenate([Yr, Ye], axis=0)
            if addBase:
                Xre = np.concatenate((Xre, Xb), axis=0)
                Yre = np.concatenate((Yre, Yb), axis=0)
            for i in range(t7, t7+50, 10):
                Xrt, Yrt = Utils.Slide(X_train, Y_train, i, T1)
                Xet, Yet = Utils.Slide(X_test, Y_test, i, T1)
                Xret = np.concatenate([Xrt, Xet], axis=0)
                Yret = np.concatenate([Yrt, Yet], axis=0)
                Xre = np.concatenate([Xre, Xret], axis=0)
                Yre = np.concatenate([Yre, Yret], axis=0)
                j = 0
                if addBase:
                    Xbr1 = Utils.OnlySlide(X_train, j, 750)
                    Xbr2 = Utils.OnlySlide(X_train, 1500 + j, 250)
                    Xbe1 = Utils.OnlySlide(X_test, j, 750)
                    Xbe2 = Utils.OnlySlide(X_test, 1500 + j, 250)
                    Xbr = np.concatenate((Xbr1, Xbr2), axis=2)
                    Xbe = np.concatenate((Xbe1, Xbe2), axis=2)
                    Xb = np.concatenate((Xbe, Xbr), axis=0)
                    Xre = np.concatenate((Xre, Xb), axis=0)
                    Yre = np.concatenate((Yre, Yb), axis=0)
                j += 10
            # Yre = (Yre - 1).astype(int)
            return Xre, Yre
        elif Augmentation == 2:
            X1, Y1 = Utils.Slide(X_train, Y_train, t1, T1)
            X2, Y2 = Utils.Slide(X_test, Y_test, t1, T1)
            X = np.concatenate([X1, X2], axis=0)
            Y = np.concatenate([Y1, Y2], axis=0)
            if addBase:
                X = np.concatenate((X, Xb), axis=0)
                Y = np.concatenate((Y, Yb), axis=0)
            Xg, Yg = Utils.AugmentGauss(X, Y, std=std)
            return Xg, Yg

        elif Augmentation == 3:  # interp1d数据增强
            Xr, Yr = Utils.Slide(X_train, Y_train, t8, T1)  # 1000 -> 1050
            Xe, Ye = Utils.Slide(X_test, Y_test, t8, T1)
            x = np.concatenate([Xr, Xe], axis=0)
            y = np.concatenate([Yr, Ye], axis=0)
            if addBase:
                x = np.concatenate((x, Xba), axis=0)
                y = np.concatenate((y, Yba), axis=0)
            reshaped_x = x.reshape(x.shape[0], x.shape[1] * x.shape[2])
            x_train_raw, x_valid_test_raw, y_train, y_test = train_test_split(reshaped_x,
                                                                              y,
                                                                              stratify=y,
                                                                              test_size=0.20,
                                                                              random_state=21)
            x_train_scaled_raw = x_train_raw
            x_test_valid_scaled_raw = x_valid_test_raw
            x_valid_test = x_test_valid_scaled_raw.reshape(x_test_valid_scaled_raw.shape[0], int(x_test_valid_scaled_raw.shape[1] / 22), 22).astype(
                 np.float32)
            x_train = x_train_scaled_raw.reshape(x_train_scaled_raw.shape[0],
                                                 int(x_train_scaled_raw.shape[1] / 22),
                                                 22).astype(np.float32)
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
    def get_data(data_path, subject, training):
        n_channels = 22
        n_tests = 6 * 48
        window_Length = 7 * 250
        class_return = np.zeros(n_tests)
        data_return = np.zeros((n_tests, n_channels, window_Length))
        no_valid_trial = 0
        if training:
            a = sio.loadmat(data_path + 'A0' + str(subject) + 'T.mat')
        else:
            a = sio.loadmat(data_path + 'A0' + str(subject) + 'E.mat')
        a_data = a['data']
        for ii in range(0, a_data.size):
            a_data_i = a_data[0, ii]
            a_data_ii = [a_data_i[0, 0]]
            a_data_iii = a_data_ii[0]
            a_X = a_data_iii[0]
            a_trial = a_data_iii[1]  # 实例的个数
            a_y = a_data_iii[2]
            for trial in range(0, a_trial.size):
                data_return[no_valid_trial, :, :] = np.transpose(
                    a_X[int(a_trial[trial]):(int(a_trial[trial])) + window_Length, :22]
                )
                class_return[no_valid_trial] = int(a_y[trial])
                no_valid_trial += 1

        return data_return[0:no_valid_trial, :, :], class_return[0:no_valid_trial]

    # 从眼电数据提取出Base类
    @staticmethod
    def get_base_data(data_path, subject, training):
        n_channels = 22
        n_tests = 6 * 48
        window_Length = 4 * 250

        class_return = np.zeros(n_tests)
        data_return = np.zeros((n_tests, n_channels, window_Length))

        no_valid_trial = 0
        if training:
            a = sio.loadmat(data_path + 'A0' + str(subject) + 'T.mat')
        else:
            a = sio.loadmat(data_path + 'A0' + str(subject) + 'E.mat')
        a_data = a['data']  # 这里有九个run 前三个是EOG 只有后6个是EEG
        for ii in range(0, 3):
            a_data_i = a_data[0, ii]
            a_data_ii = [a_data_i[0, 0]]
            a_data_iii = a_data_ii[0]
            a_X = a_data_iii[0]
            # 计算示例长度
            a_X_s = a_X.shape[0]
            t1 = math.floor(a_X_s/1000) - 2
            a_trial = np.arange(10, t1*1000, step=1010)  # 实例的个数

            for trial in range(0, a_trial.size):
                data_return[no_valid_trial, :, :] = np.transpose(
                    a_X[int(a_trial[trial]):(int(a_trial[trial])) + window_Length, :22]
                )
                class_return[no_valid_trial] = int(4)
                no_valid_trial += 1

        return data_return[0:no_valid_trial, :, :], class_return[0:no_valid_trial]

    # 得到增值的base数据
    @staticmethod
    def get_base_data_aug(data_path, subject, training):
        n_channels = 22
        n_tests = 60 * 48
        window_Length = 4 * 250

        class_return = np.zeros(n_tests)
        data_return = np.zeros((n_tests, n_channels, window_Length))

        total_class = np.zeros(0)
        total_data = np.zeros((0, n_channels, window_Length))

        no_valid_trial = 0
        if training:
            a = sio.loadmat(data_path + 'A0' + str(subject) + 'T.mat')
        else:
            a = sio.loadmat(data_path + 'A0' + str(subject) + 'E.mat')
        a_data = a['data']  # 这里有九个run 前三个是EOG 用作base
        for ii in range(0, 3):
            a_data_i = a_data[0, ii]
            for j in range(0, 5):
                begin = 20 + j*10
                step = 1000 + begin
                a_data_ii = [a_data_i[0, 0]]
                a_data_iii = a_data_ii[0]
                a_X = a_data_iii[0]
                # 计算示例长度
                a_X_s = a_X.shape[0]
                t1 = math.floor(a_X_s / 1000) - 2
                a_trial = np.arange(begin, t1 * 1000, step=step)  # 实例的个数

                for trial in range(0, a_trial.size):
                    data_return[no_valid_trial, :, :] = np.transpose(
                        a_X[int(a_trial[trial]):(int(a_trial[trial])) + window_Length, :22]
                    )
                    class_return[no_valid_trial] = int(4)
                    no_valid_trial += 1

            total_class = np.concatenate((total_class, class_return), axis=0)
            total_data = np.concatenate((total_data, data_return), axis=0)

        return data_return[0:no_valid_trial, :, :], class_return[0:no_valid_trial]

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
    def load_sub_by_sub(subjects, data_path, name_sub, aug):
        xs = list()
        ys = list()
        if aug == 1:
            aug1 = "_AUG"
        elif aug == 2:
            aug1 = "_AUG1"
        elif aug == 3:
            aug1 = "_AUG2"
            for sub in subjects:
                xs.append(np.load(os.path.join(data_path, "x" + name_sub + str(sub) + aug1 + ".npy")))
                ys.append(np.load(os.path.join(data_path, "y" + name_sub + str(sub) + aug1 + ".npy")))
            return xs, ys
        else:
            aug1 = ""
        for sub in subjects:
            xs.append(np.load(os.path.join(data_path, "x" + name_sub + str(sub) + aug1 + ".npy"), allow_pickle=True))
            ys.append(np.load(os.path.join(data_path, "y" + name_sub + str(sub) + aug1 + ".npy"), allow_pickle=True))
        return xs, ys

    @staticmethod
    def load_sub_aug3(subjects, data_path, name_sub):
        xs = list()
        ys = list()
        aug1 = "_AUG2"
        for sub in subjects:
            xs.append(np.load(os.path.join(data_path, "x" + name_sub + "_" + str(sub) + aug1 + ".npy")))
            ys.append(np.load(os.path.join(data_path, "y" + name_sub + "_" + str(sub) + aug1 + ".npy")))
        return xs, ys

    @staticmethod
    def load_by_tt(subjects, data_path, aug):
        xtrain = list()
        ytrain = list()
        xtest = list()
        ytest = list()
        if aug == 1:
            aug1 = "_AUG"
        elif aug == 2:
            aug1 = "_AUG1"
        elif aug == 3:
            aug1 = "_AUG2"
        else:
            aug1 = ""
        for sub in subjects:
            xtrain.append(np.load(os.path.join(data_path, "x" + "_train_" + str(sub) + aug1 + ".npy")))
            ytrain.append(np.load(os.path.join(data_path, "y" + "_train_" + str(sub) + aug1 + ".npy")))
            xtest.append(np.load(os.path.join(data_path, "x" + "_test_" + str(sub) + aug1 + ".npy")))
            ytest.append(np.load(os.path.join(data_path, "y" + "_test_" + str(sub) + aug1 + ".npy")))
        return xtrain, ytrain, xtest, ytest

    @staticmethod
    def load_all(data_path, aug):
        if aug == 1:
            aug1 = "_AUG"
        elif aug == 2:
            aug1 = "_AUG1"
        elif aug == 3:
            aug1 = "_AUG2"
        else:
            aug1 = ""
        # print("data_path: " + str(data_path))
        # print("name_single_sub: " + str(name_single_sub))
        x = np.load(os.path.join(data_path, "x_all" + aug1 + ".npy"))
        y = np.load(os.path.join(data_path, "y_all" + aug1 + ".npy"))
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
        xvt, yvt = Utils.load_sub_aug3(subjects, base_path, name_sub=sub_name2)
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
            X = x[:, :, t1:t2].reshape(N_tr, N_ch, T1)

        else:
            N_tr, _, N_ch, _ = x.shape
            X = x[:, :, :, t1:t2].reshape(N_tr, 1, N_ch, T1)
        # X = x[:, :, t1:t2].reshape(-1, N_ch, T1)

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

    @staticmethod
    def AugmentGauss(xori, yori, std):
        xori1 = torch.from_numpy(xori)
        yori1 = torch.from_numpy(yori)
        # x = xori
        # y = yori
        xt, yt = daf.gaussian_noise(xori1, yori1, std)
        xn, yn = xt.numpy(), yt.numpy()
        return xn, yn


if __name__ == "__main__":
    pass
