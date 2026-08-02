import string
import numpy as np
import torch

def interaug(timg, label):
    _, _, ch, seq = timg.shape
    timg = timg.cpu()
    label = label.cpu()
    aug_data = []
    aug_label = []
    for cls4aug in range(4):
        cls_idx = np.where(label == cls4aug)
        tmp_data = timg[cls_idx]
        tmp_label = label[cls_idx]
        tmp_aug_data = np.zeros((len(tmp_data), 1, ch, seq))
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