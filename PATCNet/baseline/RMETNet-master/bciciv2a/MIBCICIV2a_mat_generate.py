# 通过mat文件进行数据预处理生成
import numpy as np
import os
import sys

from general_processor_BCICIV_mat import Utils

# 接后续代码
addBase = False  # 是否添加Base第五类
Allsub = False  # 是否所有人融合 （1, 2, 3... ----->> 1+2+3+4+...） True为1到9融合 False为不融合
Augmentation = 0  # 是否数据增强 0 不增强 1 SlideWindow增强 2 gauss 3 interp1d插值方法
premethod = 1  # 0 不预处理 1 blackman预处理 2 cheby6处理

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

if addBase:
    save_path = '../../OwnDataset/BCICIV2a/mat/addBaseprocessed/'
else:
    save_path = '../../OwnDataset/BCICIV2a/mat/oriprocessed/'

if premethod == 1:
    save_path += "blackman"
if premethod == 2:
    save_path += "cheby"

if Allsub:

    if Augmentation == 3:
        xtrain, ytrain, xvalidtest, yvalidtest = Utils.load_data(data_path, 1,
                                                                 Augmentation=Augmentation,
                                                                 addBase=addBase,
                                                                 premethod=premethod)
        for i in range(2, 10):
            xtt, ytt, xvtt, yvtt = Utils.load_data(data_path, i, Augmentation=Augmentation,
                                                   addBase=addBase, premethod=premethod)
            xtrain = np.concatenate([xtrain, xtt], axis=0)
            xvalidtest = np.concatenate([xvalidtest, xvtt], axis=0)
            ytrain = np.concatenate([ytrain, ytt], axis=0)
            yvalidtest = np.concatenate([yvalidtest, yvtt], axis=0)
        if not os.path.exists(str(save_path) + "x_all_train" + Aug + ".npy"):
            np.save(os.path.join(save_path, "x_all_train" + Aug), xtrain, allow_pickle=True)
        if not os.path.exists(str(save_path) + "y_all_train" + Aug + ".npy"):
            np.save(os.path.join(save_path, "y_all_train" + Aug), ytrain, allow_pickle=True)
        if not os.path.exists(str(save_path) + "x_all_vt" + Aug + ".npy"):
            np.save(os.path.join(save_path, "x_all_vt" + Aug), xvalidtest, allow_pickle=True)
        if not os.path.exists(str(save_path) + "y_all_vt" + Aug + ".npy"):
            np.save(os.path.join(save_path, "y_all_vt" + Aug), yvalidtest, allow_pickle=True)
        print("All finish aug3")
    else:
        xa, ya = Utils.load_data(data_path, 1, Augmentation=Augmentation,
                                 addBase=addBase, premethod=premethod)
        for i in range(2, 10):
            x, y = Utils.load_data(data_path, i, Augmentation=Augmentation,
                                   addBase=addBase, premethod=premethod)
            xa = np.concatenate([xa, x], axis=0)
            ya = np.concatenate([ya, y], axis=0)
        if not os.path.exists(str(save_path) + "x_all" + Aug + ".npy"):
            np.save(os.path.join(save_path, "x_all" + Aug), xa, allow_pickle=True)
        if not os.path.exists(str(save_path) + "y_all" + Aug + ".npy"):
            np.save(os.path.join(save_path, "y_all" + Aug), ya, allow_pickle=True)
        print("All finish")

else:
    for i in range(1, 10):
        if Augmentation == 3:
            xtrain, ytrain, xvalidtest, yvalidtest = Utils.load_data(data_path, i,
                                                                     Augmentation=Augmentation,
                                                                     addBase=addBase, premethod=premethod)
            if not os.path.exists(str(save_path) + "x_pd_train_" + str(i) + Aug + ".npy"):
                np.save(os.path.join(save_path, "x_pd_train_" + str(i) + Aug), xtrain, allow_pickle=True)
            if not os.path.exists(str(save_path) + "y_pd_train_" + str(i) + Aug + ".npy"):
                np.save(os.path.join(save_path, "y_pd_train_" + str(i) + Aug), ytrain, allow_pickle=True)
            if not os.path.exists(str(save_path) + "x_pd_vt_" + str(i) + Aug + ".npy"):
                np.save(os.path.join(save_path, "x_pd_vt_" + str(i) + Aug), xvalidtest, allow_pickle=True)
            if not os.path.exists(str(save_path) + "y_pd_vt_" + str(i) + Aug + ".npy"):
                np.save(os.path.join(save_path, "y_pd_vt_" + str(i) + Aug), yvalidtest, allow_pickle=True)
            print(str(i) + " finish aug3")
        else:
            x, y = Utils.load_data(data_path, i, Augmentation=Augmentation, addBase=addBase, premethod=premethod)
            if not os.path.exists(str(save_path) + "x_pd_" + str(i) + Aug + ".npy"):
                np.save(os.path.join(save_path, "x_pd_" + str(i) + Aug), x, allow_pickle=True)
            if not os.path.exists(str(save_path) + "y_pd_" + str(i) + Aug + ".npy"):
                np.save(os.path.join(save_path, "y_pd_" + str(i) + Aug), y, allow_pickle=True)
            print("LOSO finish" + str(i))
