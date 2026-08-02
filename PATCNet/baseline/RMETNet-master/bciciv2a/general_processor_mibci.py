import numpy as np
import os
from mne.io import read_raw_edf, concatenate_raws
from mne.channels import make_standard_montage  # 脑电标准化
from mne.datasets import eegbci
from mne.epochs import Epochs
import mne
from typing import List
import wget
import sys
from sklearn.preprocessing import StandardScaler  # 数据归一化
from mne.io import BaseRaw
import scipy.io as sio


allChannels = ["F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",  # 8
               "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8",  # 9
               "T9", "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8", "T1", "TP7",  # 12
               "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8", "P7",  # 9
               "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8", "PO7", "PO3", "POz", "PO4", "PO8",  # 13
               "O1", "Oz", "O2", "Iz"]  # 4

channels = [["FC1", "FC2"],
            ["FC3", "FC4"],
            ["FC5", "FC6"],
            ["C5", "C6"],
            ["C3", "C4"],
            ["C1", "C2"],
            ["CP1", "CP2"],
            ["CP3", "CP4"],
            ["CP5", "CP6"]]


def filter(input_array, window_size):
    total = []
    window = window_size
    new_length = 0
    for i in range(len(input_array)):
        one_trail = []
        for k in range(len(input_array[i])):
            one_channel = []
            lee = len(input_array[i][k])
            for y in range(len(input_array[i][k])):
                t = len(input_array[i][k])
                if y >= window:
                    sum = input_array[i][k][y - window:y].sum()
                    avg = sum / window
                    one_channel.append(avg)
            one_trail.append(one_channel)
            new_length = len(one_channel)
        total.append(one_trail)
    return total, new_length

def normalize(input_data):
    output_data = []
    for i in range(len(input_data)):
        scaler = StandardScaler()
        scaler.fit(input_data[i])
        scaled_X = scaler.transform(input_data[i])
        output_data.append(scaled_X)
    return output_data

def reshape(input_array):
    output_array = []
    for i in range(len(input_array)):
        before_trans = np.array(input_array[i])
        output_array.append(before_trans.transpose())
    return output_array

class Utils:
    """
    A static class that contains all the functions to generate the dataset and other
    useful functionality
    """
    combinations = {"a": [["FC1", "FC2"],
                          ["FC3", "FC4"],
                          ["FC5", "FC6"]],

                    "b": [["C5", "C6"],
                          ["C3", "C4"],
                          ["C1", "C2"]],

                    "c": [["CP1", "CP2"],
                          ["CP3", "CP4"],
                          ["CP5", "CP6"]],

                    "d": [["FC3", "FC4"],
                          ["C5", "C6"],
                          ["C3", "C4"],
                          ["C1", "C2"],
                          ["CP3", "CP4"]],

                    "e": [["FC1", "FC2"],
                          ["FC3", "FC4"],
                          ["C3", "C4"],
                          ["C1", "C2"],
                          ["CP1", "CP2"],
                          ["CP3", "CP4"]],

                    "f": [["FC1", "FC2"],
                          ["FC3", "FC4"],
                          ["FC5", "FC6"],
                          ["C5", "C6"],
                          ["C3", "C4"],
                          ["C1", "C2"],
                          ["CP1", "CP2"],
                          ["CP3", "CP4"],
                          ["CP5", "CP6"]],

                    "f0": [["11", "46"],
                           ["10", "45"],
                           ["9", "44"],
                           ["14", "51"],
                           ["13", "50"],
                           ["12", "49"],
                           ["19", "56"],
                           ["18", "55"],
                           ["17", "54"]],

                    "all": ["Fp1", "Fpz", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8",  # 8
                            "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",  # 9
                            "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8", "T9", "T7", "C5",  # 12
                            "C3", "C1", "Cz", "C2", "C4", "C6", "T8", "T10", "TP7",  # 10
                            "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8", "P7", "P5", "P3", "P1", "Pz",  # 14
                            "P2", "P4", "P6", "P8", "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2", "Iz"],  # 14

                    # this without middle line
                    "allcouple": [["F5", "F6"],
                                  ["F3", "F4"],
                                  ["F1", "F2"],
                                  ["FC5", "FC6"],
                                  ["FC3", "FC4"],
                                  ["FC1", "FC2"],
                                  ["C5", "C6"],
                                  ["C3", "C4"],
                                  ["C1", "C2"],
                                  ["CP1", "CP2"],
                                  ["CP5", "CP6"],
                                  ["CP3", "CP4"],
                                  ["P1", "P2"],
                                  ["P3", "P4"],
                                  ["P5", "P6"]],
                    }
    mi_channels = [9, 10, 11, 44, 45, 46, 12, 13, 14, 49, 50, 51, 17, 18, 19, 54, 55, 56]




    @staticmethod
    def load_data(subjects: List, data_path: str, channels: List):
        x, y = [], []
        all_subject_list = []
        mi_channels = channels
        subjects = [str(s) for s in subjects]
        for sub in subjects:
            imagery_left = []
            imagery_right = []
            sliced_left = []
            sliced_right = []
            index = []
            imagery_base = []
            if len(sub) == 1:
                sub_name = "s" + "0" + sub
            else:
                sub_name = "s" + sub
            sub_folder = os.path.join(data_path, sub_name + ".mat")
            single_subject = []
            raw = sio.loadmat(sub_folder)['eeg']
            cnum = len(raw['imagery_left'][0][0]) - 4
            imagery_event = raw['imagery_event'][0][0][0]
            for i in range(cnum):
                if i in mi_channels:
                    imagery_left.append(raw['imagery_left'][0][0][i])
                    imagery_right.append(raw['imagery_right'][0][0][i])
                else:
                    continue
            for q in range(len(imagery_event)):
                if imagery_event[q] == 1:
                    index.append(q)
            for x in range(len(index)):
                temp_left = []
                temp_right = []
                for j in range(len(imagery_left)):
                    start_index = index[x]
                    end_index = start_index + 1536
                    temp_left.append(imagery_left[j][start_index:end_index])
                    temp_right.append(imagery_right[j][start_index:end_index])
                sliced_left.append(temp_left)
                sliced_right.append(temp_right)
            left, _ = filter(sliced_left, 32)
            right, _ = filter(sliced_right, 32)
            left = reshape(left)
            right = reshape(right)
            left = normalize(left)
            right = normalize(right)
            for i in range(len(left)):
                y.append([0])
                x.append(left[i])
            for j in range(len(right)):
                y.append([1])
                x.append(right[j])

            """
            N indicates noise
            L indicates motor imagination of opening and closing left fist;
            R indicates motor imagination of opening and closing right fist;
            """
        return x, y

    @staticmethod
    def concatenate_runs(list_runs: List[List[BaseRaw]]) -> List[BaseRaw]:
        """
        Concatenate a list of runs
        :param list_runs: List[List[BaseRaw]],  list of raw
        :return: List[BaseRaw], list of concatenate raw
        """
        raw_conc_list = []
        for subj in list_runs:
            raw_conc = concatenate_raws(subj)
            raw_conc_list.append(raw_conc)
        return raw_conc_list

    @staticmethod
    def del_annotations(list_of_subraw: List[BaseRaw]) -> List[BaseRaw]:
        """
        Delete "BAD boundary" and "EDGE boundary" from raws
        :param list_of_subraw: list of raw
        :return: list of raw
        """
        list_raw = []
        for subj in list_of_subraw:
            indexes = []
            for index, value in enumerate(subj.annotations.description):
                if value == "BAD boundary" or value == "EDGE boundary":
                    indexes.append(index)
            subj.annotations.delete(indexes)
            list_raw.append(subj)
        return list_raw

    @staticmethod
    def eeg_settings(raws: List[BaseRaw]) -> List[BaseRaw]:
        """
        Standardize montage of the raws
        :param raws: List[BaseRaw] list of raws
        :return: List[BaseRaw] list of standardize raws
        """
        raw_setted = []
        for subj in raws:
            eegbci.standardize(subj)
            montage = make_standard_montage('standard_1005')
            subj.set_montage(montage)
            raw_setted.append(subj)

        return raw_setted

    @staticmethod
    def filtering(list_of_raws: List[BaseRaw]) -> List[BaseRaw]:
        """
        Perform a band_pass and a notch filtering on raws, UNUSED!
        :param list_of_raws:  list of raws
        :return: list of filtered raws
        """
        raw_filtered = []
        for subj in list_of_raws:
            if subj.info["sfreq"] == 160.0:
                subj.filter(1.0, 79.0, fir_design='firwin', skip_by_annotation='edge')
                subj.notch_filter(freqs=60)
                raw_filtered.append(subj)
            else:
                subj.filter(1.0, (subj.info["sfreq"] / 2) - 1, fir_design='firwin',
                            skip_by_annotation='edge')
                subj.notch_filter(freqs=60)
                raw_filtered.append(subj)

        return raw_filtered

    @staticmethod
    def select_channels(raws: List[BaseRaw], ch_list: List) -> List[BaseRaw]:
        """
        Slice channels
        :raw: List[BaseRaw], List of Raw EEG data
        :ch_list: List
        :return: List[BaseRaw]
        """
        s_list = []
        for raw in raws:
            s_list.append(raw.pick_channels(ch_list))

        return s_list

    @staticmethod
    def epoch(raws: List[BaseRaw], exclude_base: bool = False,
              tmin: int = 0, tmax: int = 4):
        """
        Split the original BaseRaw into numpy epochs
        :param raws: List[BaseRaw]
        :param exclude_base: bool, If True exclude baseline
        :param tmin: int, Onset
        :param tmax: int, Offset
        :return: np.ndarray (Raw eeg datas in numpy format) List (a List of strings)
        """
        xs = list()
        ys = list()
        for raw in raws:
            if exclude_base:
                event_id = dict(F=2, L=3, LR=4, R=5)
            else:
                event_id = dict(B=1, F=2, L=3, LR=4, R=5)
            tmin, tmax = tmin, tmax
            events, _ = mne.events_from_annotations(raw, event_id=event_id)

            picks = mne.pick_types(raw.info, meg=False, eeg=True, stim=False, eog=False,
                                   exclude='bads')
            epochs = Epochs(raw, events, event_id, tmin, tmax, proj=True, picks=picks,
                            baseline=None, preload=True)

            y = list()
            for index, data in enumerate(epochs):
                y.append(epochs[index].name)

            xs.append(np.array([epoch for epoch in epochs]))
            ys.append(y)

        return np.concatenate(tuple(xs), axis=0), [item for sublist in ys for item in sublist]

    @staticmethod
    def cut_width(data):
        new_data = np.zeros((data.shape[0], data.shape[1], data.shape[2] - 1))
        for index, line in enumerate(data):
            new_data[index] = line[:, : -1]

        return new_data

    @staticmethod
    def load_sub_by_sub(subjects, data_path, name_single_sub):
        # print("subjects: " + str(subjects))
        # print("data_path: " + str(data_path))
        # print("name_single_sub: " + str(name_single_sub))
        xs = list()
        ys = list()
        for sub in subjects:
            xs.append(Utils.cut_width(np.load(os.path.join(data_path, "x" + name_single_sub + str(sub) + ".npy"))))
            ys.append(np.load(os.path.join(data_path, "y" + name_single_sub + str(sub) + ".npy")))
        return xs, ys

    @staticmethod
    def scale_sub_by_sub(xs, ys):
        for sub_x, sub_y, sub_index in zip(xs, ys, range(len(xs))):
            for sample_index, x_data in zip(range(sub_x.shape[0]), sub_x):
                xs[sub_index][sample_index] = minmax_scale(x_data, axis=1)

        return xs, ys

    @staticmethod
    def to_category(y, by_sub=False):
        if by_sub:
            new_array = np.array(["nan" for nan in range(len(y))])
            for index, label in enumerate(y):
                new_array[index] = ''.join([i for i in label if not i.isdigit()])
        else:
            new_array = y.copy()
        total_labels = np.unique(new_array)
        mapping = {}
        for x in range(len(total_labels)):
            mapping[total_labels[x]] = x
        for x in range(len(new_array)):
            new_array[x] = mapping[new_array[x]]

        return new_array.astype('uint8')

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
    def loadMIBCI(channels, subjects, base_path):
        data_x = list()
        data_y = list()
        singlet = ''
        for single in channels:
            if len(single) > 1:
                for i in range(len(single)):
                    singlet += single[i]
            data_path = os.path.join(base_path, singlet)
            # print("data_path1: " + str(data_path))
            # print("single[0]+ " + str(single))
            sub_name = "_sub_"
            xs, ys = Utils.load_sub_by_sub(subjects, data_path, sub_name)
            data_x.append(np.concatenate(xs))
            data_y.append(np.concatenate(ys))
            singlet = ''

        return np.concatenate(data_x), np.concatenate(data_y)


if __name__ == "__main__":
    pass
