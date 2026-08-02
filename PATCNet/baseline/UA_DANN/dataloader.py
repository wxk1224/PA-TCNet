import os
from pathlib import Path
from typing import Optional
import importlib.util
import sys

import numpy as np
import pandas as pd
import random

ROOT = Path(__file__).resolve().parents[3]
PATCNET_ROOT = Path(__file__).resolve().parents[2]
BASELINE_ROOT = PATCNET_ROOT / "baseline"
if str(BASELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(BASELINE_ROOT))

from stroke_data import flatten_eeg, load_subject

_ty_loader_spec = importlib.util.spec_from_file_location(
    "ty_stroke_loader",
    ROOT / "dataloader" / "TyStrokeLoader.py",
)
_ty_loader_module = importlib.util.module_from_spec(_ty_loader_spec)
_ty_loader_spec.loader.exec_module(_ty_loader_module)
get_dataset_ty_generic = _ty_loader_module.get_dataset


def compute_de_features(x):
    """
    计算微分熵(DE)特征以严格适配作者的输入策略。
    输入 x shape: (N, C, T)
    输出 shape: (N, C) 的一维特征向量
    """
    # 沿着时间维度 T 计算方差 (能量)
    variance = np.var(x, axis=2)
    # 根据高斯分布假设计算DE特征: DE = 0.5 * log(2 * pi * e * variance)
    # 增加 1e-8 防止 log(0)
    de_features = 0.5 * np.log(2 * np.pi * np.e * variance + 1e-8)
    return de_features


def load_data_by_ids(npz_path, subject_ids):
    all_data, all_labels = [], []

    for sid in subject_ids:
        file_path = os.path.join(npz_path, f'sub-{sid + 1:02d}.npz')
        with np.load(file_path) as npz:
            raw_data = npz['data']
            
            # 在返回数据前提取 DE 特征，适配 MLP 一维输入要求
            de_data = compute_de_features(raw_data)
            
            all_data.append(de_data)
            all_labels.append(npz['label'])

    x = np.concatenate(all_data, axis=0)  # shape: (总样本数, C)
    y = np.concatenate(all_labels, axis=0)  # shape: (总样本数,)
    return x, y


def get_dataset_xw(dataset, sub_idx):
    assert isinstance(sub_idx, list) and len(sub_idx) > 0
    if dataset == 'XW_30Chs_0p5_38hz':
        all_data, all_labels = [], []
        for sid in sub_idx:
            data, labels = load_subject(dataset, sid + 1)
            all_data.append(flatten_eeg(data))
            all_labels.append(labels)
        return np.concatenate(all_data, axis=0), np.concatenate(all_labels, axis=0)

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
        all_data, all_labels = [], []
        for sid in sub_idx:
            data, labels = load_subject(dataset, sid + 1)
            all_data.append(flatten_eeg(data))
            all_labels.append(labels)
        return np.concatenate(all_data, axis=0), np.concatenate(all_labels, axis=0)

    if dataset in {
        'TY_250hz_1_8',
        'TY_250hz_9_15',
        'TY_250hz_full',
        'TY_250hz_new_full',
        'TY_512hz_1_8',
        'TY_512hz_9_15',
    }:
        x_raw, y = get_dataset_ty_generic(dataset, sub_idx)
        x = compute_de_features(x_raw)
        return x, y

    base_path = 'D:/Users/wxk/Datasets/preprocessed/TY-Stroke'
    if dataset == 'TY_250hz_1_8' or dataset == 'TY_250hz_9_15': 
        path = f"{base_path}/250hz"
    elif dataset == 'TY_512hz_1_8' or dataset == 'TY_512hz_9_15':
        path = f"{base_path}/512hz"
    else:
        raise ValueError('Dataset not supported!')
    x, y = load_data_by_ids(path, sub_idx)
    return x, y



def get_loso_data(dataset_name, test_sub_id, sub_list):
    x_train_list, y_train_list = [], []
    x_test, y_test = None, None
    # 遍历所有受试者

    if dataset_name.startswith('XW'):
        get_dataset = get_dataset_xw
    elif dataset_name.startswith('TY'):
        get_dataset = get_dataset_ty

    for sub_idx in sub_list:
        sub_idx = sub_idx - 1  # 转换为0-based索引
        x_sub, y_sub = get_dataset(dataset_name, [sub_idx])
        
        if sub_idx == test_sub_id-1:
            x_test = x_sub
            y_test = y_sub
        else:
            x_train_list.append(x_sub)
            y_train_list.append(y_sub)
    x_train = np.concatenate(x_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    return x_train, y_train, x_test, y_test



