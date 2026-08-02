"""
THIS IS THE MAIN GENERATOR
"""
from bciciv2a.general_processor_mibci import Utils
import numpy as np
import os

cdict = {
    "FC1FC2": [11, 46],
    "FC3FC4": [10, 45],
    "FC5FC6": [9, 44],
    "C5C6": [14, 51],
    "C3C4": [13, 50],
    "C1C2": [12, 49],
    "CP1CP2": [19, 56],
    "CP3CP4": [18, 55],
    "CP5CP6": [17, 54]
         }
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

mi_channels = [9, 10, 11, 44, 45, 46, 12, 13, 14, 49, 50, 51, 17, 18, 19, 54, 55, 56]
subjects = [n for n in np.arange(1, 53)]
root_path = os.getcwd()
cnum = len(mi_channels)
data_path = "..\\dataset\\EEGDS4MIBCI\\mat_data"
for couple in channels:
    print("couple: " + str(couple))
    all = str(couple[0])+str(couple[1])
    tchannels = cdict[all]
    print("tchannels: " + str(tchannels))
    base_path = "..\\dataset\\EEGDS4MIBCI\\mi_mat_data"
    save_path = os.path.join(base_path, str(couple[0]) + str(couple[1]))
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    for sub in subjects:
        x, y = Utils.load_data(subjects=[sub], data_path=data_path, channels=tchannels)
        if not os.path.exists(str(save_path) + "\\x_sub_" + str(sub) + ".npy"):
            np.save(os.path.join(save_path, "x_sub_" + str(sub)), x, allow_pickle=True)
            print("over_x: " + str(save_path) + "\\x_sub_" + str(sub) + ".npy")
        if not os.path.exists(str(save_path) + "\\y_sub_" + str(sub) + ".npy"):
            np.save(os.path.join(save_path, "y_sub_" + str(sub)), y, allow_pickle=True)
            print("over_y: " + str(save_path) + "\\y_sub_" + str(sub) + ".npy")
