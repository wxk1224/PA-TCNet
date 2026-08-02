# 通过mat文件进行数据预处理生成
import numpy as np
import os
import sys

from general_processor_BCICIV_mat import Utils

# 接后续代码
Augmentation = 0  # 是否数据增强 0 不增强 1 SlideWindow增强 2 gauss 3 interp1d插值方法
premethod = 1  # 0 不预处理 1 blackman预处理 2 cheby6处理
lesschans = 0  # 0 all channel; 1 without middle channels; 2 only C3 C4

if Augmentation == 1:
    Aug = "_AUG"
elif Augmentation == 2:
    Aug = "_AUG1"
elif Augmentation == 3:
    Aug = "_AUG2"
elif Augmentation == 0:
    Aug = ""
else:
    Aug = ""

data_path = '../../OwnDataset/BCICIV2a/mat/'

if lesschans == 0:
    save_path = '../../OwnDataset/BCICIV2a/mat/LOSO/lesschans0/'
elif lesschans == 1:
    save_path = '../../OwnDataset/BCICIV2a/mat/LOSO/lesschans1/'
else:
    save_path = '../../OwnDataset/BCICIV2a/mat/LOSO/lesschans2/'

if premethod == 1:
    save_path += "blackman"
if premethod == 2:
    save_path += "cheby"

print("save_path: " + str(save_path))
for i in range(1, 10):
    xtrain, ytrain, xvalidtest, yvalidtest = Utils.load_data_LOSO(data_path, i, premethod)
    if not os.path.exists(str(save_path) + "x_pd_train_" + str(i) + Aug + ".npy"):
        np.save(os.path.join(save_path, "x_pd_train_" + str(i) + Aug), xtrain, allow_pickle=True)
    if not os.path.exists(str(save_path) + "y_pd_train_" + str(i) + Aug + ".npy"):
        np.save(os.path.join(save_path, "y_pd_train_" + str(i) + Aug), ytrain, allow_pickle=True)
    if not os.path.exists(str(save_path) + "x_pd_vt_" + str(i) + Aug + ".npy"):
        np.save(os.path.join(save_path, "x_pd_vt_" + str(i) + Aug), xvalidtest, allow_pickle=True)
    if not os.path.exists(str(save_path) + "y_pd_vt_" + str(i) + Aug + ".npy"):
        np.save(os.path.join(save_path, "y_pd_vt_" + str(i) + Aug), yvalidtest, allow_pickle=True)
    print("LOSO " + str(i))
