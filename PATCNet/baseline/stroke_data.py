from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np


PATCNET_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = PATCNET_ROOT / "configs"
PREPROCESSED_ROOT = PATCNET_ROOT / "data" / "preprocessed"

DATASET_ALIASES = {
    "XW": "XW_30Chs_0p5_38hz",
    "xw": "XW_30Chs_0p5_38hz",
    "TY": "TY_250hz_new_full_0p5_38hz",
    "ty": "TY_250hz_new_full_0p5_38hz",
}


def canonical_dataset_name(dataset: str) -> str:
    return DATASET_ALIASES.get(dataset, dataset)


def load_dataset_config(dataset: str) -> Dict:
    dataset_name = canonical_dataset_name(dataset)
    config_path = CONFIG_ROOT / f"{dataset_name}_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Dataset config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["dataset"] = dataset_name
    return cfg


def subject_npz_path(dataset: str, subject_id: int) -> Path:
    dataset_name = canonical_dataset_name(dataset)
    dataset_root = PREPROCESSED_ROOT / dataset_name
    if dataset_name.startswith("XW"):
        filename = f"sub-{subject_id:02d}.npz"
    elif dataset_name.startswith("TY"):
        filename = f"Sub-{subject_id:02d}.npz"
    else:
        filename = f"sub-{subject_id:02d}.npz"
    path = dataset_root / filename
    if not path.exists():
        raise FileNotFoundError(f"Subject file not found: {path}")
    return path


def fit_time_samples(data: np.ndarray, n_samples: int) -> np.ndarray:
    if data.shape[-1] == n_samples:
        return data
    if data.shape[-1] > n_samples:
        return data[..., :n_samples]
    pad_width = [(0, 0)] * data.ndim
    pad_width[-1] = (0, n_samples - data.shape[-1])
    return np.pad(data, pad_width, mode="constant")


def load_subject(dataset: str, subject_id: int) -> Tuple[np.ndarray, np.ndarray]:
    cfg = load_dataset_config(dataset)
    with np.load(subject_npz_path(dataset, subject_id), allow_pickle=True) as npz:
        data = npz["data"].astype(np.float32)
        labels = npz["label"].astype(np.int64).reshape(-1)

    if data.ndim == 4 and data.shape[1] == 1:
        data = data[:, 0]
    if data.ndim != 3:
        raise ValueError(f"Expected EEG data with shape (trials, channels, samples), got {data.shape}")

    data = fit_time_samples(data, int(cfg["n_samples"])).astype(np.float32, copy=False)
    expected_channels = int(cfg["n_channels"])
    if data.shape[1] != expected_channels:
        raise ValueError(
            f"{cfg['dataset']} subject {subject_id} has {data.shape[1]} channels, "
            f"expected {expected_channels}"
        )
    return data, labels


def load_loso_subjects(dataset: str, target_subject: int):
    cfg = load_dataset_config(dataset)
    subjects = [int(s) for s in cfg["sub_list"]]
    if target_subject not in subjects:
        raise ValueError(f"Target subject {target_subject} is not in {cfg['dataset']} sub_list")

    source_subjects = []
    for subject_id in subjects:
        if subject_id == target_subject:
            continue
        data, labels = load_subject(dataset, subject_id)
        source_subjects.append((subject_id, data, labels))

    target_data, target_labels = load_subject(dataset, target_subject)
    return cfg, source_subjects, (target_subject, target_data, target_labels)


def flatten_eeg(data: np.ndarray) -> np.ndarray:
    return data.reshape(data.shape[0], -1).astype(np.float32, copy=False)


def eeg_to_4d(data: np.ndarray) -> np.ndarray:
    return data[:, None, :, :].astype(np.float32, copy=False)


def covariance_features(data: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Return trace-normalized covariance matrices with shape (trials, channels, channels)."""
    data = data.astype(np.float32, copy=False)
    centered = data - data.mean(axis=-1, keepdims=True)
    cov = centered @ np.swapaxes(centered, -1, -2)
    cov /= max(data.shape[-1] - 1, 1)
    traces = np.trace(cov, axis1=1, axis2=2).reshape(-1, 1, 1)
    cov = cov / np.maximum(traces, eps)
    eye = np.eye(data.shape[1], dtype=np.float32)[None, :, :]
    return (cov + eps * eye).astype(np.float32, copy=False)


def concat_subjects(subjects: Iterable[Tuple[int, np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    for _, data, labels in subjects:
        xs.append(data)
        ys.append(labels)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)
