# 通过mat文件进行数据预处理生成
import numpy as np
import os
import sys

from general_processor_BCICIV_mat_TE import Utils
from scipy.signal import welch

# 接后续代码
Augmentation = 0  # 是否数据增强 0 不增强 1 SlideWindow增强 2 gauss 3 interp1d插值方法
lesschans = 0  # 0 all channel; 1 without middle channels; 2 only C3 C4
ispsd = True
# if Augmentation == 1:
#     Aug = "_AUG"
# elif Augmentation == 2:
#     Aug = "_AUG1"
# elif Augmentation == 3:
#     Aug = "_AUG2"
# elif Augmentation == 0:
#     Aug = ""
# else:
#     Aug = ""
Aug = ""

data_path = '../../OwnDataset/BCICIV2a/'

if lesschans == 0:
    # 增强的数据
    # save_path = '../../OwnDataset/BCICIV2a/TE/lesschans0/aug/'
    # 预处理数据
    save_path = '../../OwnDataset/BCICIV2a/TE/lesschans0/crosssub/'
elif lesschans == 1:
    # 增强的数据
    # save_path = '../../OwnDataset/BCICIV2a/TE/lesschans1/aug/'
    # 预处理的数据
    save_path = '../../OwnDataset/BCICIV2a/TE/lesschans1/psd/'
else:
    # 增强的数据
    # save_path = '../../OwnDataset/BCICIV2a/TE/lesschans2/aug/'
    # 预处理的数据
    save_path = '../../OwnDataset/BCICIV2a/TE/lesschans2/psd/'

print("save_path: " + str(save_path))
for i in range(1, 10):
    xtrain, ytrain, xvalidtest, yvalidtest = Utils.load_data(data_path, i,
                                                             Augmentation=Augmentation,
                                                             lesschans=lesschans)
    fs = 250
    b, c, _ = xtrain.shape
    if not os.path.exists(str(save_path) + "x_pd_train_" + str(i) + Aug + ".npy"):
        if ispsd:
            psd_data = []
            for ii in range(b):
                psd_ch = []
                for j in range(c):
                    freqs, psd = welch(xtrain[ii, j, :], fs=fs)
                    idx = np.logical_and(freqs > 0.4, freqs < 30)
                    psd_sel = psd[idx]
                    psd_ch.append(psd_sel)
                psd_data.append(psd_ch)
            psd_data = np.array(psd_data)
            xtrain = psd_data
        np.save(os.path.join(save_path, "x_pd_train_" + str(i) + Aug), xtrain, allow_pickle=True)
    if not os.path.exists(str(save_path) + "y_pd_train_" + str(i) + Aug + ".npy"):
        np.save(os.path.join(save_path, "y_pd_train_" + str(i) + Aug), ytrain, allow_pickle=True)
    if not os.path.exists(str(save_path) + "x_pd_vt_" + str(i) + Aug + ".npy"):
        if ispsd:
            psd_data = []
            for ii in range(b):
                psd_ch = []
                for j in range(c):
                    freqs, psd = welch(xvalidtest[ii, j, :], fs=fs)
                    idx = np.logical_and(freqs > 0.4, freqs < 30)
                    psd_sel = psd[idx]
                    psd_ch.append(psd_sel)
                psd_data.append(psd_ch)
            psd_data = np.array(psd_data)
            xvalidtest = psd_data
        np.save(os.path.join(save_path, "x_pd_vt_" + str(i) + Aug), xvalidtest, allow_pickle=True)
    if not os.path.exists(str(save_path) + "y_pd_vt_" + str(i) + Aug + ".npy"):
        np.save(os.path.join(save_path, "y_pd_vt_" + str(i) + Aug), yvalidtest, allow_pickle=True)

    if not os.path.exists(str(save_path) + "x_pd_train_o_" + str(i) + Aug + ".npy"):
        np.save(os.path.join(save_path, "x_pd_train_o_" + str(i) + Aug), xtrain, allow_pickle=True)
    if not os.path.exists(str(save_path) + "x_pd_vt_o_" + str(i) + Aug + ".npy"):
        np.save(os.path.join(save_path, "x_pd_vt_o_" + str(i) + Aug), xvalidtest, allow_pickle=True)
    print(str(i))
