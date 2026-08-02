from __future__ import annotations

from pathlib import Path

import numpy as np


PATCNET_ROOT = Path(__file__).resolve().parents[1]
PATCNET_PREPROCESSED_ROOT = PATCNET_ROOT / "data" / "preprocessed"
DEFAULT_XW_ROOT = Path("D:/Users/wxk/Datasets/preprocessed/XW-Stroke")
DEFAULT_TY_ROOT = Path("D:/Users/wxk/Datasets/preprocessed/TY-Stroke")

XW_DATASET_FOLDERS = {
    "XW_AllChs": "AllChs",
    "XW_2BCI2A": "Xw2BCI2A",
    "XW_30Chs": "30Chs",
    "XW_30Chs_no_zscore": "30Chs_no_zscore",
    "XW_30Chs_no_zscore_128hz": "30Chs_no_zscore_128hz",
}

PATCNET_XW_DATASET_FOLDERS = {
    "XW_30Chs_0p5_38hz": "XW_30Chs_0p5_38hz",
}

TY_DATASET_SPECS = {
    "TY_250hz_1_8": {
        "folder": "250hz",
        "file_ids": list(range(1, 9)),
        "target_samples": 1708,
    },
    "TY_250hz_9_15": {
        "folder": "250hz",
        "file_ids": list(range(9, 16)),
        "target_samples": 1953,
    },
    "TY_250hz_full": {
        "folder": "250hz",
        "file_ids": list(range(1, 16)),
        "target_samples": 1708,
    },
    "TY_250hz_new_full": {
        "folder": "250hz_new",
        "file_ids": list(range(1, 16)),
        "target_samples": 1708,
    },
    "TY_512hz_1_8": {
        "folder": "512hz",
        "file_ids": list(range(1, 9)),
        "target_samples": 3500,
    },
    "TY_512hz_9_15": {
        "folder": "512hz",
        "file_ids": list(range(9, 16)),
        "target_samples": 4000,
    },
}

PATCNET_TY_DATASET_SPECS = {
    "TY_250hz_new_full_0p5_38hz": {
        "folder": "TY_250hz_new_full_0p5_38hz",
        "file_ids": list(range(1, 16)),
        "target_samples": 1708,
    },
}


def _fit_time_length(data: np.ndarray, target_samples: int | None) -> np.ndarray:
    if target_samples is None:
        return data
    current_samples = data.shape[-1]
    if current_samples == target_samples:
        return data
    if current_samples > target_samples:
        return data[..., :target_samples]

    pad_width = [(0, 0)] * data.ndim
    pad_width[-1] = (0, target_samples - current_samples)
    return np.pad(data, pad_width, mode="constant")


def _load_npz_rows(paths: list[Path], *, target_samples: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    data_rows = []
    label_rows = []
    for path in paths:
        with np.load(path) as npz:
            data = _fit_time_length(npz["data"], target_samples)
            data_rows.append(data)
            label_rows.append(npz["label"])
    return np.concatenate(data_rows, axis=0), np.concatenate(label_rows, axis=0)


def load_xw_subjects(
    dataset_name: str,
    subject_ids: list[int],
    *,
    xw_root: str | Path = DEFAULT_XW_ROOT,
) -> tuple[np.ndarray, np.ndarray]:
    """Load XW subjects by one-based subject IDs."""
    if dataset_name in PATCNET_XW_DATASET_FOLDERS:
        folder = PATCNET_PREPROCESSED_ROOT / PATCNET_XW_DATASET_FOLDERS[dataset_name]
        paths = [folder / f"sub-{subject_id:02d}.npz" for subject_id in subject_ids]
        return _load_npz_rows(paths)

    if dataset_name not in XW_DATASET_FOLDERS:
        raise ValueError(f"Unsupported XW dataset: {dataset_name}")
    folder = Path(xw_root) / XW_DATASET_FOLDERS[dataset_name]
    paths = [folder / f"sub-{subject_id:02d}.npz" for subject_id in subject_ids]
    return _load_npz_rows(paths)


def load_ty_subjects(
    dataset_name: str,
    subject_ids: list[int],
    *,
    ty_root: str | Path = DEFAULT_TY_ROOT,
) -> tuple[np.ndarray, np.ndarray]:
    """Load TY subjects by one-based subject IDs."""
    if dataset_name in PATCNET_TY_DATASET_SPECS:
        spec = PATCNET_TY_DATASET_SPECS[dataset_name]
        folder = PATCNET_PREPROCESSED_ROOT / spec["folder"]
        paths = [folder / f"Sub-{subject_id:02d}.npz" for subject_id in subject_ids]
        return _load_npz_rows(paths, target_samples=spec.get("target_samples"))

    if dataset_name not in TY_DATASET_SPECS:
        raise ValueError(f"Unsupported TY dataset: {dataset_name}")
    spec = TY_DATASET_SPECS[dataset_name]
    folder = Path(ty_root) / spec["folder"]
    paths = []
    for subject_id in subject_ids:
        index = subject_id - 1
        if index < 0 or index >= len(spec["file_ids"]):
            raise IndexError(f"Subject ID {subject_id} out of range for {dataset_name}")
        file_id = spec["file_ids"][index]
        paths.append(folder / f"Sub-{file_id:02d}.npz")
    return _load_npz_rows(paths, target_samples=spec.get("target_samples"))


def load_subject(
    dataset_name: str,
    subject_id: int,
    *,
    xw_root: str | Path = DEFAULT_XW_ROOT,
    ty_root: str | Path = DEFAULT_TY_ROOT,
) -> tuple[np.ndarray, np.ndarray]:
    if dataset_name.startswith("XW"):
        return load_xw_subjects(dataset_name, [subject_id], xw_root=xw_root)
    if dataset_name.startswith("TY"):
        return load_ty_subjects(dataset_name, [subject_id], ty_root=ty_root)
    raise ValueError(f"Unsupported dataset: {dataset_name}")
