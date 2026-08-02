import os
from pathlib import Path
from typing import Optional
import importlib.util

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.linalg import fractional_matrix_power

ROOT = Path(__file__).resolve().parents[3]
PATCNET_ROOT = Path(__file__).resolve().parents[2]
_ty_loader_spec = importlib.util.spec_from_file_location(
    "ty_stroke_loader",
    ROOT / "dataloader" / "TyStrokeLoader.py",
)
_ty_loader_module = importlib.util.module_from_spec(_ty_loader_spec)
_ty_loader_spec.loader.exec_module(_ty_loader_module)
get_dataset_ty_generic = _ty_loader_module.get_dataset


def load_data_by_ids(npz_path, subject_ids):
    all_data, all_labels = [], []

    for sid in subject_ids:
        file_path = os.path.join(npz_path, f'sub-{sid + 1:02d}.npz')
        with np.load(file_path) as npz:
            all_data.append(npz['data']) 
            all_labels.append(npz['label'])

    x = np.concatenate(all_data, axis=0)  
    y = np.concatenate(all_labels, axis=0)  
    return x, y


def get_dataset_xw(dataset, sub_idx):
    assert isinstance(sub_idx, list) and len(sub_idx) > 0
    if dataset == 'XW_30Chs_0p5_38hz':
        path = PATCNET_ROOT / 'data' / 'preprocessed' / 'XW_30Chs_0p5_38hz'
        x, y = load_data_by_ids(path, sub_idx)
        return x, y

    base_path = 'D:/Users/wxk/Datasets/preprocessed/XW-Stroke'
    if dataset == 'XW_AllChs':
        path = f"{base_path}/AllChs"
    elif dataset == 'XW_2BCI2A':
        path = f"{base_path}/Xw2BCI2A"
    elif dataset == 'XW_30Chs':
        path = f"{base_path}/30Chs"
    elif dataset == 'XW_30Chs_no_zscore':
        path = f"{base_path}/30Chs_no_zscore"
    elif dataset == 'XW_30Chs_no_zscore_128hz':
        path = f"{base_path}/30Chs_no_zscore_128hz"
    else:
        raise ValueError('Dataset not supported!')
    path = Path(path)
    x, y = load_data_by_ids(path, sub_idx)
    return x, y

def get_dataset_ty(dataset, sub_idx):
    assert isinstance(sub_idx, list) and len(sub_idx) > 0
    if dataset == 'TY_250hz_new_full_0p5_38hz':
        path = PATCNET_ROOT / 'data' / 'preprocessed' / 'TY_250hz_new_full_0p5_38hz'
        file_ids = []
        for sid in sub_idx:
            file_ids.append(sid + 1)
        all_data, all_labels = [], []
        for file_id in file_ids:
            file_path = path / f'Sub-{file_id:02d}.npz'
            with np.load(file_path) as npz:
                data = npz['data']
                if data.shape[-1] > 1708:
                    data = data[..., :1708]
                elif data.shape[-1] < 1708:
                    pad_width = [(0, 0)] * data.ndim
                    pad_width[-1] = (0, 1708 - data.shape[-1])
                    data = np.pad(data, pad_width, mode='constant')
                all_data.append(data)
                all_labels.append(npz['label'])
        return np.concatenate(all_data, axis=0), np.concatenate(all_labels, axis=0)

    if dataset in {
        'TY_250hz_1_8',
        'TY_250hz_9_15',
        'TY_250hz_full',
        'TY_250hz_new_full',
        'TY_512hz_1_8',
        'TY_512hz_9_15',
    }:
        return get_dataset_ty_generic(dataset, sub_idx)

    base_path = 'D:/Users/wxk/Datasets/preprocessed/TY-Stroke'
    if dataset == 'TY_250hz_1_8' or dataset == 'TY_250hz_9_15': 
        path = f"{base_path}/250hz"
    elif dataset == 'TY_512hz_1_8' or dataset == 'TY_512hz_9_15':
        path = f"{base_path}/512hz"
    else:
        raise ValueError('Dataset not supported!')
    x, y = load_data_by_ids(path, sub_idx)
    return x, y



def apply_euclidean_alignment(x_src, x_tgt, mode='inter-subject'):
    def compute_ea(x):
        cov = np.zeros((x.shape[1], x.shape[1]))
        for i in range(x.shape[0]):
            cov += np.dot(x[i], x[i].T)
        r_mean = cov / x.shape[0]
        r_inv_sq = fractional_matrix_power(r_mean, -0.5).real
        
        x_aligned = np.zeros_like(x)
        for i in range(x.shape[0]):
            x_aligned[i] = np.matmul(r_inv_sq, x[i])
        return x_aligned

    if mode == 'inter-subject':
        return compute_ea(x_src), compute_ea(x_tgt)
    else:
        cov_src = np.zeros((x_src.shape[1], x_src.shape[1]))
        for i in range(x_src.shape[0]):
            cov_src += np.dot(x_src[i], x_src[i].T)
        r_mean_src = cov_src / x_src.shape[0]
        r_inv_sq_src = fractional_matrix_power(r_mean_src, -0.5).real
        
        x_src_aligned = np.array([np.matmul(r_inv_sq_src, t) for t in x_src])
        x_tgt_aligned = np.array([np.matmul(r_inv_sq_src, t) for t in x_tgt])
        return x_src_aligned, x_tgt_aligned


class SSTDA_SourceDataset(Dataset):
    def __init__(self, x, y):
        if len(x.shape) == 3:
            x = np.expand_dims(x, axis=1) 
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        
    def __len__(self):
        return len(self.x)
        
    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


class SSTDA_TargetDataset(Dataset):
    def __init__(self, x, num_classes):
        if len(x.shape) == 3:
            x = np.expand_dims(x, axis=1)
        self.x = torch.tensor(x, dtype=torch.float32)
        self.pseudo_labels = torch.zeros((len(x), num_classes), dtype=torch.float32)
        
    def update_pseudo_labels(self, indices, new_labels):
        self.pseudo_labels[indices] = new_labels

    def __len__(self):
        return len(self.x)
        
    def __getitem__(self, idx):
        return self.x[idx], self.pseudo_labels[idx], idx


def build_dynamic_dataloaders(src_ds, tgt_train_ds, tgt_test_ds, batch_size=40):
    """
    动态构建 DataLoader，防御极端样本量引发的异常。
    """
    src_size = len(src_ds)
    tgt_size = len(tgt_train_ds)

    # 1. 动态自适应源域批次
    actual_src_batch = min(batch_size, src_size)
    drop_last_src = True if (src_size % actual_src_batch == 1) else False
    if src_size <= 1: drop_last_src = False

    # 2. 动态自适应目标域批次
    actual_tgt_batch = min(batch_size, tgt_size)
    drop_last_tgt = True if (tgt_size % actual_tgt_batch == 1) else False
    if tgt_size <= 1: drop_last_tgt = False

    source_loader = DataLoader(
        src_ds, batch_size=actual_src_batch, shuffle=True, drop_last=drop_last_src
    )
    target_train_loader = DataLoader(
        tgt_train_ds, batch_size=actual_tgt_batch, shuffle=True, drop_last=drop_last_tgt
    )
    # 测试集不执行 drop_last 以保证评估完整性
    target_test_loader = DataLoader(
        tgt_test_ds, batch_size=actual_tgt_batch, shuffle=False, drop_last=False
    )

    return source_loader, target_train_loader, target_test_loader


def get_loso_uda_data(dataset_name, test_sub_id, sub_list, num_classes=2, mode='inter-subject', batch_size=40):
    """
    直接产出 SSTDA 训练所需的三组 DataLoader，内部包含 EA 对齐与动态批次处理。
    """
    x_train_list, y_train_list = [], []
    x_test, y_test = None, None

    if dataset_name.startswith('XW'):
        get_dataset = get_dataset_xw
    elif dataset_name.startswith('TY'):
        get_dataset = get_dataset_ty

    for sub_idx in sub_list:
        sub_idx = sub_idx - 1 

        x_sub, y_sub = get_dataset(dataset_name, [sub_idx])
    
        if sub_idx == test_sub_id - 1:
            x_test = x_sub
            y_test = y_sub
        else:
            x_train_list.append(x_sub)
            y_train_list.append(y_sub)
            
    x_train = np.concatenate(x_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    
    x_train_aligned, x_target_aligned = apply_euclidean_alignment(x_train, x_test, mode=mode)
    
    source_dataset = SSTDA_SourceDataset(x_train_aligned, y_train)
    target_train_dataset = SSTDA_TargetDataset(x_target_aligned, num_classes)
    target_test_dataset = SSTDA_SourceDataset(x_target_aligned, y_test) 
    
    # 构建并返回动态 DataLoader
    return build_dynamic_dataloaders(source_dataset, target_train_dataset, target_test_dataset, batch_size)


if __name__ == "__main__":
    dataset_name = "XW_AllChs"
    subject_list = [1, 2, 3, 4, 5]
    test_subject_id = 5
    n_classes = 2 
    batch_size = 64 # SSTDA 论文设定参数

    # 获取包含对齐操作、伪标签更新结构与自适应 Batch 的 DataLoader
    source_loader, target_train_loader, target_test_loader = get_loso_uda_data(
        dataset_name, test_subject_id, subject_list, num_classes=n_classes, batch_size=batch_size
    )
    
    print(f"Source Loader Batches: {len(source_loader)}")
    print(f"Target Train Loader Batches: {len(target_train_loader)}")
    print(f"Target Test Loader Batches: {len(target_test_loader)}")
