from __future__ import annotations

import argparse
import json
from glob import glob
from pathlib import Path

import mne
import numpy as np
import scipy.io as sio
from mne.preprocessing import ICA
from scipy.stats import kurtosis


PATCNET_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_XW_SOURCE_DIR = Path("D:/Users/wxk/Datasets/Stroke Patients EEG/sourcedata")
DEFAULT_TY_SOURCE_DIR = Path("D:/Users/wxk/Datasets/2019StrokePatients")
DEFAULT_OUTPUT_ROOT = PATCNET_ROOT / "data" / "preprocessed"

FILTER_L_FREQ = 0.5
FILTER_H_FREQ = 38.0

XW_ORIG_FS = 500
XW_TARGET_FS = 250
XW_SUBJECTS = list(range(1, 51))
XW_CHS = [
    "Fp1",
    "Fp2",
    "Fz",
    "F3",
    "F4",
    "F7",
    "F8",
    "FCz",
    "FC3",
    "FC4",
    "FT7",
    "FT8",
    "Cz",
    "C3",
    "C4",
    "T3",
    "T4",
    "CPz",
    "CP3",
    "CP4",
    "TP7",
    "TP8",
    "Pz",
    "P3",
    "P4",
    "T5",
    "T6",
    "Oz",
    "O1",
    "O2",
    "HEOL",
    "VEOR",
]

TY_BASE_NAME = "exp1"
TY_ORIG_FS = 512
TY_TARGET_FS = 250
TY_N_CHANNELS = 63
TY_TRIALS_PER_CLASS = 40
TY_SUBJECTS = list(range(1, 16))


def trial_zscore(data: np.ndarray) -> np.ndarray:
    mean = data.mean(axis=-1, keepdims=True)
    std = data.std(axis=-1, keepdims=True) + 1e-6
    return (data - mean) / std


def channelwise_trial_normalize(data: np.ndarray) -> np.ndarray:
    mean = data.mean(axis=-1, keepdims=True)
    std = data.std(axis=-1, keepdims=True)
    return (data - mean) / (std + 1e-6)


def fit_time_length(data: np.ndarray, target_len: int) -> np.ndarray:
    current_len = data.shape[-1]
    if current_len == target_len:
        return data
    if current_len > target_len:
        return data[..., :target_len]

    pad_width = [(0, 0)] * data.ndim
    pad_width[-1] = (0, target_len - current_len)
    return np.pad(data, pad_width, mode="constant")


def require_output_dir(path: Path, *, overwrite: bool) -> None:
    if path.exists() and any(path.glob("*.npz")) and not overwrite:
        raise FileExistsError(f"Output already contains npz files: {path}. Use --overwrite to regenerate.")
    path.mkdir(parents=True, exist_ok=True)


def save_metadata(output_dir: Path, payload: dict) -> None:
    metadata_path = output_dir / "preprocess_metadata_0p5_38hz.json"
    metadata_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_xw_mat(mat_path: Path) -> tuple[np.ndarray, np.ndarray]:
    eeg = sio.loadmat(mat_path)["eeg"]
    raw_data = eeg["rawdata"][0, 0][:, :32, 1000:3000]
    labels = eeg["label"][0, 0].squeeze() - 1
    return raw_data, labels.astype(np.int64)


def preprocess_xw_subject_data(data: np.ndarray) -> np.ndarray:
    info = mne.create_info(sfreq=XW_ORIG_FS, ch_names=XW_CHS, ch_types=["eeg"] * 30 + ["eog"] * 2)
    epochs = mne.EpochsArray(data, info, verbose=False)
    epochs.set_channel_types({"HEOL": "eog", "VEOR": "eog"})

    # Same as the original XW pipeline except the band is changed from 8-30 Hz to 0.5-38 Hz.
    epochs.resample(XW_TARGET_FS, npad="auto", verbose=False)
    epochs.filter(l_freq=FILTER_L_FREQ, h_freq=FILTER_H_FREQ, method="iir", verbose=False)
    data_eeg = epochs.get_data(picks="eeg")
    data_eeg = data_eeg - data_eeg.mean(axis=1, keepdims=True)
    return trial_zscore(data_eeg).astype(np.float32)


def preprocess_xw(source_dir: Path, output_dir: Path, subject_ids: list[int], *, overwrite: bool) -> list[dict]:
    require_output_dir(output_dir, overwrite=overwrite)
    rows = []
    for subject_id in subject_ids:
        mat_path = source_dir / f"sub-{subject_id:02d}" / f"sub-{subject_id:02d}_task-motor-imagery_eeg.mat"
        if not mat_path.exists():
            print(f"[XW][SKIP] missing {mat_path}")
            continue

        out_path = output_dir / f"sub-{subject_id:02d}.npz"
        print(f"[XW][PROCESS] subject {subject_id:02d}")
        raw_x, labels = load_xw_mat(mat_path)
        processed_x = preprocess_xw_subject_data(raw_x)
        np.savez(out_path, data=processed_x, label=labels)
        row = {
            "subject_id": subject_id,
            "raw_shape": list(raw_x.shape),
            "processed_shape": list(processed_x.shape),
            "label_shape": list(labels.shape),
            "output": str(out_path),
        }
        rows.append(row)
        print(f"[XW][SAVED] {out_path} | {raw_x.shape} -> {processed_x.shape}")

    save_metadata(
        output_dir,
        {
            "dataset": "XW_30Chs_0p5_38hz",
            "source_dir": str(source_dir),
            "output_dir": str(output_dir),
            "filter_l_freq": FILTER_L_FREQ,
            "filter_h_freq": FILTER_H_FREQ,
            "orig_fs": XW_ORIG_FS,
            "target_fs": XW_TARGET_FS,
            "processing_kept_from_original": [
                "rawdata[:, :32, 1000:3000]",
                "resample to 250 Hz before filtering",
                "pick 30 EEG channels",
                "common-average reference by subtracting channel mean per trial/time point",
                "trial-wise channel z-score over time",
            ],
            "subjects": rows,
        },
    )
    return rows


def load_ty_subject_trials(source_dir: Path, subject_id: int) -> tuple[np.ndarray, np.ndarray]:
    file_name = f"{TY_BASE_NAME}-S{subject_id}"
    file_paths = sorted(Path(path) for path in glob(str(source_dir / f"{file_name}-*.mat")))
    valid_files = [path for path in file_paths if not path.name.startswith("._")]
    if len(valid_files) != 2:
        raise FileNotFoundError(f"Expected 2 mat files for TY subject {subject_id}, found {len(valid_files)}.")

    data_left = sio.loadmat(valid_files[0])
    data_right = sio.loadmat(valid_files[1])
    label_left = np.zeros((TY_TRIALS_PER_CLASS,), dtype=np.int64)
    label_right = np.ones((TY_TRIALS_PER_CLASS,), dtype=np.int64)

    data_left = np.concatenate((data_left["DATA1"], data_left["DATA2"]), axis=1)
    data_right = np.concatenate((data_right["DATA1"], data_right["DATA2"]), axis=1)
    data_left = np.stack(data_left[0]).astype(np.float64)
    data_right = np.stack(data_right[0]).astype(np.float64)

    x = np.concatenate((data_left, data_right), axis=0)
    y = np.concatenate((label_left, label_right), axis=0)
    return x, y


def select_artifact_components(ica: ICA, epochs: mne.EpochsArray, max_exclude: int = 3, z_threshold: float = 3.0) -> list[int]:
    sources = ica.get_sources(epochs).get_data(copy=True)
    flattened = sources.transpose(1, 0, 2).reshape(sources.shape[1], -1)

    comp_kurt = kurtosis(flattened, axis=1, fisher=False, bias=False, nan_policy="omit")
    comp_var = flattened.var(axis=1)
    kurt_z = (comp_kurt - np.mean(comp_kurt)) / (np.std(comp_kurt) + 1e-6)
    var_z = (comp_var - np.mean(comp_var)) / (np.std(comp_var) + 1e-6)
    combined = np.maximum(np.abs(kurt_z), np.abs(var_z))

    candidates = np.where(combined > z_threshold)[0].tolist()
    if not candidates:
        return []
    return sorted(candidates, key=lambda idx: combined[idx], reverse=True)[:max_exclude]


def preprocess_ty_subject_data(data: np.ndarray, subject_id: int, random_state: int = 97) -> tuple[np.ndarray, list[int]]:
    target_len = int(data.shape[-1] * TY_TARGET_FS / TY_ORIG_FS)
    ch_names = [f"EEG{index:02d}" for index in range(1, TY_N_CHANNELS + 1)]
    info = mne.create_info(ch_names=ch_names, sfreq=TY_ORIG_FS, ch_types=["eeg"] * TY_N_CHANNELS)
    epochs = mne.EpochsArray(data, info, verbose=False)

    # Same as the original TY pipeline except the band is changed from 8-30 Hz to 0.5-38 Hz.
    epochs.filter(l_freq=FILTER_L_FREQ, h_freq=FILTER_H_FREQ, method="iir", verbose=False)
    epochs.resample(TY_TARGET_FS, npad="auto", verbose=False)
    epochs.set_eeg_reference(ref_channels="average", projection=False, verbose=False)
    epochs.apply_function(
        lambda trial: trial - trial.mean(axis=-1, keepdims=True),
        picks="eeg",
        channel_wise=False,
        verbose=False,
    )

    n_components = min(30, epochs.info["nchan"] - 1)
    ica = ICA(
        n_components=n_components,
        random_state=random_state + subject_id,
        method="fastica",
        max_iter="auto",
        verbose=False,
    )
    ica.fit(epochs, verbose=False)
    ica.exclude = select_artifact_components(ica, epochs)
    cleaned = ica.apply(epochs.copy(), verbose=False)

    processed = fit_time_length(cleaned.get_data(copy=True), target_len=target_len)
    processed = channelwise_trial_normalize(processed)
    return processed.astype(np.float32), list(ica.exclude)


def preprocess_ty(source_dir: Path, output_dir: Path, subject_ids: list[int], *, overwrite: bool) -> list[dict]:
    require_output_dir(output_dir, overwrite=overwrite)
    rows = []
    for subject_id in subject_ids:
        print(f"[TY][PROCESS] subject {subject_id:02d}")
        out_path = output_dir / f"Sub-{subject_id:02d}.npz"
        raw_x, labels = load_ty_subject_trials(source_dir, subject_id)
        processed_x, excluded_components = preprocess_ty_subject_data(raw_x, subject_id=subject_id)
        np.savez(
            out_path,
            data=processed_x,
            label=labels.astype(np.int64),
            excluded_components=np.asarray(excluded_components, dtype=np.int64),
        )
        row = {
            "subject_id": subject_id,
            "raw_shape": list(raw_x.shape),
            "processed_shape": list(processed_x.shape),
            "label_shape": list(labels.shape),
            "excluded_components": excluded_components,
            "output": str(out_path),
        }
        rows.append(row)
        print(f"[TY][SAVED] {out_path} | {raw_x.shape} -> {processed_x.shape} | ICA exclude={excluded_components}")

    save_metadata(
        output_dir,
        {
            "dataset": "TY_250hz_new_full_0p5_38hz",
            "source_dir": str(source_dir),
            "output_dir": str(output_dir),
            "filter_l_freq": FILTER_L_FREQ,
            "filter_h_freq": FILTER_H_FREQ,
            "orig_fs": TY_ORIG_FS,
            "target_fs": TY_TARGET_FS,
            "processing_kept_from_original": [
                "load exp1-S*-left/right DATA1+DATA2",
                "80 trials per subject with left=0, right=1",
                "filter before resampling",
                "resample to 250 Hz",
                "common average reference via MNE",
                "mean correction over time",
                "ICA fastica with random_state=97+subject_id and automatic outlier rejection",
                "channel-independent trial normalization",
            ],
            "subjects": rows,
        },
    )
    return rows


def parse_subjects(values: list[int] | None, default_subjects: list[int]) -> list[int]:
    return default_subjects if not values else values


def build_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate PATCNet-local 0.5-38 Hz XW/TY preprocessed datasets.")
    parser.add_argument("--dataset", choices=["all", "xw", "ty"], default="all")
    parser.add_argument("--xw-source-dir", type=Path, default=DEFAULT_XW_SOURCE_DIR)
    parser.add_argument("--ty-source-dir", type=Path, default=DEFAULT_TY_SOURCE_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--xw-subject-ids", nargs="*", type=int)
    parser.add_argument("--ty-subject-ids", nargs="*", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = build_args()
    xw_output_dir = args.output_root / "XW_30Chs_0p5_38hz"
    ty_output_dir = args.output_root / "TY_250hz_new_full_0p5_38hz"
    print("[INFO] Filtering band: 0.5-38 Hz")
    print(f"[INFO] Output root: {args.output_root}")
    if args.dataset in {"all", "xw"}:
        preprocess_xw(
            source_dir=args.xw_source_dir,
            output_dir=xw_output_dir,
            subject_ids=parse_subjects(args.xw_subject_ids, XW_SUBJECTS),
            overwrite=args.overwrite,
        )
    if args.dataset in {"all", "ty"}:
        preprocess_ty(
            source_dir=args.ty_source_dir,
            output_dir=ty_output_dir,
            subject_ids=parse_subjects(args.ty_subject_ids, TY_SUBJECTS),
            overwrite=args.overwrite,
        )
    print("[DONE] PATCNet-local 0.5-38 Hz preprocessing finished.")


if __name__ == "__main__":
    main()
