import math

import numpy as np
import os
from mne.io import read_raw_gdf, concatenate_raws
from mne.channels import make_standard_montage  # 脑电标准化
from mne.datasets import eegbci
from mne.epochs import Epochs
import mne
from typing import List
import wget
import sys
from sklearn.preprocessing import minmax_scale  # 数据归一化
from mne.io import BaseRaw

#  channela for BCICIV2a
channela = ["Nz", "Fpz", "Fp1", "Fp2",
            "F7", "F3", "Fz", "F4", "F8",
            "T3", "C3", "Cz", "C4", "T4",
            "T5", "P3", "Pz", "P4", "T6",
            "O1", "Oz", "O2", "Iz"]

#  channelb for BCICIV2b
channelb = ["C3", "Cz", "C4"]


class Utils:
    """
    A static class that contains all the functions to generate the dataset and other
    useful functionality
    """

    @staticmethod
    def load_data(data_path: str) -> BaseRaw:
        raw_subject = read_raw_gdf(data_path, preload=True)
        # evolo trips
        star = math.floor(raw_subject.annotations.onset[6])
        end = math.floor(raw_subject.tmax)
        raw_subject.crop(tmin=star, tmax=end)
        """
        R indicates motor imagination of opening and closing right fist;
        L indicates motor imagination of opening and closing left fist;
        f indicates motor imagination of opening and closing both feet.
        T indicates motor imagination of opening and closing tongue;
        """
        for index, an in enumerate(raw_subject.annotations.description):
            if an == "769":
                raw_subject.annotations.description[index] = "L"
            if an == "770":
                raw_subject.annotations.description[index] = "R"
            if an == "771":
                raw_subject.annotations.description[index] = "f"
            if an == "772":
                raw_subject.annotations.description[index] = "T"

        return raw_subject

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
    def del_annotations(raw: BaseRaw) -> BaseRaw:
        """
        Delete "BAD boundary" and "EDGE boundary" from raws
        :param raw: raw
        :return: list of raw
        """
        raw1 = []
        indexes = []
        for index, value in enumerate(raw.annotations.description):
            if value == "BAD boundary" or value == "EDGE boundary":
                indexes.append(index)
        raw.annotations.delete(indexes)
        raw1.append(raw)
        return raw1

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
    def select_channels(raws: BaseRaw, ch_list: List) -> BaseRaw:
        """
        Slice channels
        :raw: BaseRaw, Raw EEG data
        :ch_list: List
        :return: BaseRaw
        """

        raws.pick_channels(ch_list)

        return raws

    @staticmethod
    def epoch(raw: BaseRaw, tmin: int = 0, tmax: int = 7.5):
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
    def cut_width(data):
        new_data = np.zeros((data.shape[0], data.shape[1], data.shape[2] - 1))
        for index, line in enumerate(data):
            new_data[index] = line[:, : -1]

        return new_data

    @staticmethod
    def load_sub_by_sub(subjects, data_path, name_single_sub):
        sunb = subjects
        # print("data_path: " + str(data_path))
        # print("name_single_sub: " + str(name_single_sub))
        xs = list()
        ys = list()
        for sub in subjects:
            xs.append(np.load(os.path.join(data_path, "x" + name_single_sub + str(sub) + ".npy")))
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
    def load(subjects, base_path):
        data_x = list()
        data_y = list()

        # print("data_path1: " + str(data_path))
        # print("single[0]+ " + str(single))
        sub_name = "_pd_"
        xs, ys = Utils.load_sub_by_sub(subjects, base_path, sub_name)
        data_x.append(np.concatenate(xs))
        data_y.append(np.concatenate(ys))

        return np.concatenate(data_x), np.concatenate(data_y)


if __name__ == "__main__":
    pass
