"""
THIS IS THE MAIN GENERATOR
"""
from dataloader.general_processor_allch import Utils
import numpy as np
import os

channels = [["FC1", "FC2"],
            ["FC3", "FC4"],
            ["FC5", "FC6"],
            ["C5", "C6"],
            ["C3", "C4"],
            ["C1", "C2"],
            ["CP1", "CP2"],
            ["CP3", "CP4"],
            ["CP5", "CP6"]]

channels_num = [["11", "46"],
                ["10", "45"],
                ["9", "44"],
                ["14", "51"],
                ["13", "50"],
                ["12", "49"],
                ["19", "56"],
                ["18", "55"],
                ["17", "54"]]

allChannels = [["Fp1"], ["Fpz"], ["Fp2"], ["AF7"], ["AF3"], ["AFz"], ["AF4"], ["AF8"],
               ["F7"], ["F5"], ["F3"], ["F1"], ["Fz"], ["F2"], ["F4"], ["F6"], ["F8"],
               ["FT7"], ["FC5"], ["FC3"], ["FC1"], ["FCz"], ["FC2"], ["FC4"], ["FC6"],
               ["FT8"], ["T9"], ["T7"], ["C5"], ["C3"], ["C1"], ["Cz"], ["C2"], ["C4"],
               ["C6"], ["T8"], ["T10"], ["TP7"], ["CP5"], ["CP3"], ["CP1"], ["CPz"],
               ["CP2"], ["CP4"], ["CP6"], ["TP8"], ["P7"], ["P5"], ["P3"], ["P1"], ["Pz"],
               ["P2"], ["P4"], ["P6"], ["P8"], ["PO7"], ["PO3"], ["POz"], ["PO4"], ["PO8"],
               ["O1"], ["Oz"], ["O2"], ["Iz"]],

allCouple = [["F5", "F6"],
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
             ["P5", "P6"]]

exclude = [38, 88, 89, 92, 100, 104]
subjects = [n for n in np.arange(1, 110) if n not in exclude]
runs = [4, 6, 8, 10, 12, 14]
root_path = os.getcwd()
data_path = "..\\dataset\\original"
for couple in allCouple:
    base_path = "..\\dataset\\paper"
    save_path = os.path.join(base_path, str(couple[0]) + str(couple[1]))
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    for sub in subjects:
        # x, y = Utils.epoch(Utils.select_channels(
        #     Utils.eeg_settings(Utils.del_annotations(Utils.concatenate_runs(
        #         Utils.load_data(subjects=[sub], runs=runs, data_path=data_path)))), single),
        #     exclude_base=False)
        # 数据预处理的些许方法 加载-》组合-》删除坏道-》标准化-》选择需要的信道
        rawdata = Utils.load_data(subjects=[sub], runs=runs, data_path=data_path)
        concatenate = Utils.concatenate_runs(rawdata)
        dela = Utils.del_annotations(concatenate)
        setting = Utils.eeg_settings(dela)
        select = Utils.select_channels(setting, couple)
        x, y = Utils.epoch(select, exclude_base=False)

        if not os.path.exists(str(save_path) + "x_sub_" + str(sub) + ".npy"):
            np.save(os.path.join(save_path, "x_sub_" + str(sub)), x, allow_pickle=True)
        if not os.path.exists(str(save_path) + "y_sub_" + str(sub) + ".npy"):
            np.save(os.path.join(save_path, "y_sub_" + str(sub)), y, allow_pickle=True)
